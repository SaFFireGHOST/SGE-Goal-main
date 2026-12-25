"""Stage 2 of plan_final_mask.md §0.6: optimise goal pixels against GR-MG's demo-action loss (oracle upper bound).

Per context (run/action_loss/sets.json):
  x0   = our goal (CALVIN-EVALS/va_val/mfpred, 208 -> 200 bicubic, as the rollout loader does),
  D    = dilate(M_i | M_f, 8 px) at 200 x 200 (our pipeline's masks),
  x    = clamp(x0 + D * delta, 0, 1); Adam on delta, loss = demo_windows.demo_action_loss on a random batch of the
         demo's training windows, each goal copy under behavior_loss.augment (EOT); one window is held out and
         delta is kept at the best held-out loss (no augmentation), checked every --eval-every steps.
Outputs, each a CALVIN-EVALS case folder <episode + 1> with original_image.png, edit_instruction.txt and one goal:
  po_demo_mask/      edited_image.png   (the optimised goal, uint8)
  rand_mask/         edited_image.png   (x0 + smooth random noise inside D, same L2 change as po_demo_mask)
  po_demo_mask_jpg/  edited_image.jpg   (po_demo_mask as JPEG q90)
  po_demo_mask_lr/   edited_image.png   (same optimisation, delta on a --lowres x --lowres grid, bilinear-upsampled:
                                         block-sized colour changes, no fine texture)
and run/action_loss/ub/po_log.jsonl (losses before/after on all windows for x0 / po / rand / jpg, change size).
Resumable; --shard i/n splits the contexts. Run with the gate0 env.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from demo_windows import REPO, RUN, DemoWindows, demo_action_loss, load_robot_obs  # noqa: E402
from behavior_loss import augment, load_grmg  # noqa: E402
from loss_check import find, img200  # noqa: E402

VA = f"{RUN}/CALVIN-EVALS/va_val"
SUB = "calvin_abcd_test_data"
OUT = os.environ.get("AL_UB", f"{HERE}/ub")
GOAL_ROOT = os.environ.get("AL_GOALS", VA)
VARIANTS = {"po": "po_demo_mask", "rand": "rand_mask", "jpg": "po_demo_mask_jpg", "lr": "po_demo_mask_lr"}


def mask200(path):
    m = Image.open(path).convert("L").resize((200, 200), Image.BILINEAR)
    return torch.from_numpy(np.asarray(m, np.float32) / 255.0) > 0.5


def edit_region(d, dilate):
    m = (mask200(find(d, "initial_edit_region_mask")) | mask200(find(d, "final_edit_region_mask"))).float()
    m = F.max_pool2d(m[None, None], 2 * dilate + 1, stride=1, padding=dilate)[0]
    return m  # (1, 200, 200)


def to_u8(x):
    return (x.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()


def from_u8(a):
    return torch.from_numpy(a.astype(np.float32) / 255.0).permute(2, 0, 1)


def smooth_noise(shape_hw, gen, res=25):
    n = torch.randn(1, 3, res, res, generator=gen)
    return F.interpolate(n, size=shape_hw, mode="bilinear", align_corners=False)[0]


def matched_random(x0, D, target_l2, seed):
    """x0 + smooth noise inside D, scaled (with clamping) so that ||x - x0||_2 ~= target_l2."""
    g = torch.Generator().manual_seed(seed)
    n = smooth_noise(x0.shape[1:], g) * D
    s = target_l2 / max(n.norm().item(), 1e-8)
    for _ in range(20):  # clamping shrinks the change; rescale until matched
        x = (x0 + s * n).clamp(0, 1)
        got = (x - x0).norm().item()
        if abs(got - target_l2) < 0.01 * target_l2 or got == 0:
            break
        s *= target_l2 / got
    return x


def full_loss(policy, goal, win, dev, bs=8):
    out = []
    with torch.no_grad():
        for s in range(0, len(win), bs):
            idx = list(range(s, min(s + bs, len(win))))
            l, _, _ = demo_action_loss(policy, goal.unsqueeze(0).expand(len(idx), -1, -1, -1).to(dev), win.select(idx), dev)
            out += l.tolist()
    return out


def save_case(variant, e, src_dir, instr, img_u8, ext):
    d = f"{GOAL_ROOT}/{variant}/{SUB}/{e + 1}"
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(d):
        if f.startswith("edited_image."):
            os.remove(f"{d}/{f}")
    Image.open(find(src_dir, "original_image")).save(f"{d}/original_image.png")
    open(f"{d}/edit_instruction.txt", "w").write(instr + "\n")
    im = Image.fromarray(img_u8)
    if ext == "png":
        im.save(f"{d}/edited_image.png")
    else:
        im.save(f"{d}/edited_image.jpg", quality=90)
    return f"{d}/edited_image.{ext}"


def optimise(policy, x0, D, win, train_idx, val_idx, args, seed, dev, lowres=0):
    gen = torch.Generator(device=dev).manual_seed(seed)
    rng = np.random.default_rng(seed)
    x0d, Dd = x0.to(dev), D.to(dev)
    shape = (3, lowres, lowres) if lowres else tuple(x0d.shape)
    delta = torch.zeros(shape, device=dev, requires_grad=True)
    up = (lambda d: F.interpolate(d[None], size=x0d.shape[1:], mode="bilinear", align_corners=False)[0]) if lowres \
        else (lambda d: d)
    opt = torch.optim.Adam([delta], lr=args.lr)
    val_b = win.select(val_idx)

    def val_loss(x):
        with torch.no_grad():
            l, _, _ = demo_action_loss(policy, x.unsqueeze(0).expand(len(val_idx), -1, -1, -1), val_b, dev)
        return l.mean().item()

    best = (val_loss(x0d), 0, delta.detach().clone())
    trace = []
    for step in range(1, args.steps + 1):
        idx = rng.choice(train_idx, size=args.batch, replace=len(train_idx) < args.batch).tolist()
        b = win.select(idx)
        x = (x0d + Dd * up(delta)).clamp(0, 1)
        xa = augment([x.unsqueeze(0).expand(len(idx), -1, -1, -1)], gen)[0]
        l, _, _ = demo_action_loss(policy, xa, b, dev)
        opt.zero_grad()
        l.mean().backward()
        opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            v = val_loss((x0d + Dd * up(delta)).clamp(0, 1))
            trace.append([step, round(l.mean().item(), 5), round(v, 5)])
            if v < best[0]:
                best = (v, step, delta.detach().clone())
    with torch.no_grad():
        return (x0d + Dd * up(best[2])).clamp(0, 1).cpu(), best[1], best[0], trace


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--dilate", type=int, default=8)
    p.add_argument("--lowres", type=int, default=25, help="grid size of the low-resolution variant")
    p.add_argument("--step", type=int, default=4, help="frames between window ends")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    si, sn = map(int, args.shard.split("/"))

    ctxs = json.load(open(f"{HERE}/sets.json"))["contexts"]
    ctxs = ctxs[si::sn]
    if args.limit:
        ctxs = ctxs[:args.limit]
    os.makedirs(OUT, exist_ok=True)
    log_path = f"{OUT}/po_log_s{si}.jsonl"
    done = {json.loads(l)["episode"] for l in open(log_path)} if os.path.exists(log_path) else set()
    dev = "cuda"
    policy = load_grmg(f"{RUN}/eval_inputs/ckpts/gr_mg/epoch=47-step=83712.ckpt",
                       f"{REPO}/downstream/calvin/gr_mg/policy/config/train.json", dev)
    ro = load_robot_obs([c["episode"] for c in ctxs])
    t0, n_new = time.time(), 0
    for c in ctxs:
        e = c["episode"]
        if e in done:
            continue
        src = f"{VA}/mfpred/{SUB}/{e + 1}"
        instr = open(f"{src}/edit_instruction.txt").read().strip()
        x0 = img200(find(src, "edited_image"))
        D = edit_region(src, args.dilate)
        win = DemoWindows(e, ro[e], instr, step=args.step)
        n = len(win)
        val_idx = [int(np.random.default_rng(e).integers(0, n))]
        train_idx = [i for i in range(n) if i not in val_idx] or val_idx
        x_po, best_step, best_val, trace = optimise(policy, x0, D, win, train_idx, val_idx, args, seed=e, dev=dev)

        x_lr, best_step_lr, best_val_lr, trace_lr = optimise(policy, x0, D, win, train_idx, val_idx, args, seed=e,
                                                             dev=dev, lowres=args.lowres)
        lr_u8 = to_u8(x_lr)
        x_lr_q = from_u8(lr_u8)
        save_case(VARIANTS["lr"], e, src, instr, lr_u8, "png")
        po_u8 = to_u8(x_po)
        x_po_q = from_u8(po_u8)
        l2 = (x_po_q - x0).norm().item()
        x_rand_q = from_u8(to_u8(matched_random(x0, D, l2, seed=10_000 + e)))
        p_po = save_case(VARIANTS["po"], e, src, instr, po_u8, "png")
        save_case(VARIANTS["rand"], e, src, instr, to_u8(x_rand_q), "png")
        p_jpg = save_case(VARIANTS["jpg"], e, src, instr, po_u8, "jpg")
        rt = (img200(p_po) - x_po_q).abs().max().item()  # loader round trip
        x_jpg = img200(p_jpg)

        rec = {"episode": e, "set": c["set"], "task": c["task"], "n_windows": n, "val_idx": val_idx,
               "best_step": best_step, "best_val": best_val, "trace": trace,
               "best_step_lr": best_step_lr, "best_val_lr": best_val_lr, "trace_lr": trace_lr,
               "l2_lr": (x_lr_q - x0).norm().item(), "linf_lr": float((x_lr_q - x0).abs().max()),
               "mask_frac": float(D.mean()), "l2": l2, "l2_rand": (x_rand_q - x0).norm().item(),
               "l2_jpg": (x_jpg - x0).norm().item(),
               "linf": float((x_po_q - x0).abs().max()), "changed_frac": float(((x_po_q - x0).abs().amax(0) > 2 / 255).float().mean()),
               "roundtrip_max": rt}
        for k, x in (("x0", x0), ("po", x_po_q), ("rand", x_rand_q), ("jpg", x_jpg), ("lr", x_lr_q)):
            w = full_loss(policy, x, win, dev)
            rec[f"loss_{k}"] = float(np.mean(w))
            rec[f"loss_{k}_val"] = float(np.mean([w[i] for i in val_idx]))
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        n_new += 1
        print(f"[s{si}] ep {e} {c['set']} n_win={n} best_step={best_step} loss x0 {rec['loss_x0']:.4f} -> po {rec['loss_po']:.4f} "
              f"(val {rec['loss_x0_val']:.4f} -> {rec['loss_po_val']:.4f}) rand {rec['loss_rand']:.4f} jpg {rec['loss_jpg']:.4f} "
              f"lowres {rec['loss_lr']:.4f} (l2 {rec['l2_lr']:.2f}) "
              f"l2 {l2:.2f} changed {rec['changed_frac']:.3f}  {(time.time() - t0) / n_new:.0f} s/ctx", flush=True)


if __name__ == "__main__":
    main()
