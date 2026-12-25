"""Stage B of plan_final_mask.md §0.7: a learned action-cue head on top of our goal image.

The §0.6 oracle fitted a low-resolution change delta to each context's own demo actions. Here a network predicts
delta from test-time inputs only, and is trained on many d_train contexts against the same demo-action loss
through frozen GR-MG:
  input   start static image, our goal x0, edit region D = dilate(M_i | M_f, 8 px) (7 channels, 200 x 200),
          GR-MG's CLIP text embedding of the instruction, start robot state (15-d, standardised)
  output  delta on a 25 x 25 x 3 grid, 0.5 * tanh, bilinear-upsampled; goal = clamp(x0 + D * up(delta), 0, 1)
  loss    demo_windows.demo_action_loss on the goal under behavior_loss.augment (EOT) + lam_l2 * (||D up(delta)|| / 10)^2
--arch img: ResNet-18 (ImageNet init, 7-channel stem) -> FiLM(text, state) -> layer4 + layer2 skip at 25 x 25 -> delta.
--arch text: instruction + state only (no image input) -> MLP -> delta. Diagnostic: is the cue a per-task constant?

Data: train = run/action_loss/stage_b/train_list.json (first --n-train), goals in run/CALVIN-EVALS/al_train/mfpred,
the 2 demo windows per context stored in run/calvin/d_train/frames_*. Validation during training = the 300 va_val
contexts with the same 2 windows (d_train val split; goals run/CALVIN-EVALS/va_val/mfpred).

  train:  python cue_head.py --out stage_b/head_img [--arch img|text] [--n-train 1500]
  eval:   python cue_head.py --out stage_b/head_img --eval [--write cue_head]
          all va_val windows (step 4, rendered frames as §0.6): loss for x0 / head / rand (smooth noise inside D at
          the head's L2, per context); --write saves CALVIN-EVALS/va_val/<name> and <name>_rand case folders.
Run with the gate0 env.
"""
import argparse
import glob
import io
import json
import os
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from demo_windows import D_TRAIN, REPO, RUN, DemoWindows, action_targets, demo_action_loss, load_robot_obs  # noqa: E402
from behavior_loss import SEQ_LEN, augment, load_grmg, rel_states  # noqa: E402
from loss_check import find, img200  # noqa: E402
from po_goal import edit_region, from_u8, matched_random, to_u8  # noqa: E402

SUB = "calvin_abcd_test_data"
TRAIN_GOALS = f"{RUN}/CALVIN-EVALS/al_train/mfpred/{SUB}"
VA = f"{RUN}/CALVIN-EVALS/va_val"
GRID = 25


# ---------------------------------------------------------------- data
def context_inputs(case_dir, dilate=8):
    """start, x0 (3, 200, 200) and D (1, 200, 200) in [0, 1], plus the instruction."""
    return (img200(find(case_dir, "original_image")), img200(find(case_dir, "edited_image")),
            edit_region(case_dir, dilate), open(f"{case_dir}/edit_instruction.txt").read().strip())


def _dec(b, size=None):
    b = b if isinstance(b, bytes) else b["bytes"]
    return torch.from_numpy(np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), np.float32) / 255.0).permute(2, 0, 1)


class StoredWindows(Dataset):
    """One item = (context, one of its stored d_train windows): inputs for the head + a GR-MG demo window."""

    def __init__(self, episodes, goal_root):
        ctx = pq.read_table(sorted(glob.glob(f"{D_TRAIN}/contexts_part*.parquet")),
                            columns=["episode_index", "window_ends", "length", "robot_obs"])
        ctx = ctx.filter(pc.is_in(ctx["episode_index"], value_set=pa.array(sorted(episodes), pa.int64()))).to_pylist()
        self.ro = {c["episode_index"]: np.asarray(c["robot_obs"], np.float64).reshape(c["length"], 15) for c in ctx}
        ends = {c["episode_index"]: c["window_ends"] for c in ctx}
        self.inp = {}
        for e in episodes:
            s, x0, D, instr = context_inputs(f"{goal_root}/{e + 1}")
            self.inp[e] = (to_u8(s), to_u8(x0), (D[0] > 0.5).numpy(), instr)
        need = {(e, f) for e in episodes for t in ends[e] for f in range(t - SEQ_LEN + 1, t + 1)}
        self.frames = {}
        for f in sorted(glob.glob(f"{D_TRAIN}/frames_part*.parquet")):
            t = pq.read_table(f)
            t = t.filter(pc.is_in(t["episode_index"], value_set=pa.array(sorted(episodes), pa.int64())))
            for r in t.to_pylist():
                if (r["episode_index"], r["frame"]) in need:
                    self.frames[(r["episode_index"], r["frame"])] = (r["image"], r["wrist"])
        self.items = [(e, t) for e in episodes for t in ends[e]
                      if all((e, f) in self.frames for f in range(t - SEQ_LEN + 1, t + 1))]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        e, t = self.items[i]
        s, x0, D, instr = self.inp[e]
        fids = list(range(t - SEQ_LEN + 1, t + 1))
        ro = self.ro[e]
        arm_s, grip_s = rel_states(ro[fids])
        arm_t, grip_t, mask = action_targets(ro, t)
        return {"episode": e, "start": from_u8(s), "x0": from_u8(x0), "D": torch.from_numpy(D).float()[None],
                "state0": torch.from_numpy(ro[0]).float(), "instruction": instr,
                "rgb01": torch.stack([_dec(self.frames[(e, f)][0]) for f in fids]),
                "hand01": torch.stack([_dec(self.frames[(e, f)][1]) for f in fids]),
                "arm_state": torch.from_numpy(arm_s).float(), "gripper_state": torch.from_numpy(grip_s),
                "arm_target": arm_t, "grip_target": grip_t, "act_mask": mask}


def collate(items):
    out = {k: torch.stack([it[k] for it in items]) for k in items[0] if k not in ("instruction", "episode")}
    out["instruction"] = [it["instruction"] for it in items]
    out["episode"] = [it["episode"] for it in items]
    return out


# ---------------------------------------------------------------- model
class CueHead(nn.Module):
    def __init__(self, arch="img", state_mean=None, state_std=None, text_dim=512, scale=0.5):
        super().__init__()
        self.arch, self.scale = arch, scale
        self.register_buffer("s_mean", torch.zeros(15) if state_mean is None else torch.as_tensor(state_mean).float())
        self.register_buffer("s_std", torch.ones(15) if state_std is None else torch.as_tensor(state_std).float())
        cond = text_dim + 15
        if arch == "img":
            import torchvision
            r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
            w = r.conv1.weight.data
            r.conv1 = nn.Conv2d(7, 64, 7, 2, 3, bias=False)
            r.conv1.weight.data = torch.cat([0.5 * w, 0.5 * w, torch.zeros_like(w[:, :1])], 1)
            self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2)
            self.deep = nn.Sequential(r.layer3, r.layer4)
            self.film = nn.Sequential(nn.Linear(cond, 512), nn.ReLU(), nn.Linear(512, 2 * 512))
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)
            self.dec = nn.Sequential(nn.Conv2d(512 + 128, 256, 3, padding=1), nn.ReLU(),
                                     nn.Conv2d(256, 128, 3, padding=1), nn.ReLU(), nn.Conv2d(128, 3, 3, padding=1))
        else:
            self.dec = nn.Sequential(nn.Linear(cond, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(),
                                     nn.Linear(512, 3 * GRID * GRID))
        last = self.dec[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        for m in self.modules():  # batch 4: keep the ImageNet BatchNorm statistics, train only the affine part
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, start, x0, D, text_emb, state0):
        c = torch.cat([text_emb.float(), (state0 - self.s_mean) / self.s_std], 1)
        if self.arch == "text":
            return self.scale * torch.tanh(self.dec(c).view(-1, 3, GRID, GRID))
        x = torch.cat([(start - self.im_mean) / self.im_std, (x0 - self.im_mean) / self.im_std, D * 2 - 1], 1)
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        s = self.stem(x)  # (b, 128, 28, 28)
        d = self.deep(s)  # (b, 512, 7, 7)
        g, b = self.film(c).chunk(2, 1)
        d = d * (1 + g[..., None, None]) + b[..., None, None]
        h = torch.cat([F.interpolate(d, size=(GRID, GRID), mode="bilinear", align_corners=False),
                       F.interpolate(s, size=(GRID, GRID), mode="bilinear", align_corners=False)], 1)
        return self.scale * torch.tanh(self.dec(h))


def apply_delta(x0, D, delta):
    up = F.interpolate(delta, size=x0.shape[-2:], mode="bilinear", align_corners=False)
    return (x0 + D * up).clamp(0, 1)


class TextCache:
    def __init__(self, policy):
        self.policy, self.c = policy, {}

    def __call__(self, instrs):
        new = sorted({i for i in instrs if i not in self.c})
        if new:
            with torch.no_grad():
                emb = self.policy.encode_texts(new).float()
            emb = emb.view(len(new), -1, emb.shape[-1])[:, -1] if emb.dim() == 3 else emb  # pooled (n, 512)
            for i, v in zip(new, emb):
                self.c[i] = v
        return torch.stack([self.c[i] for i in instrs])


def head_goal(model, text, batch, dev):
    delta = model(batch["start"].to(dev), batch["x0"].to(dev), batch["D"].to(dev), text(batch["instruction"]),
                  batch["state0"].to(dev))
    x0, D = batch["x0"].to(dev), batch["D"].to(dev)
    x = apply_delta(x0, D, delta)
    return x, ((x - x0) ** 2).flatten(1).sum(1)  # squared L2 change (sqrt has no gradient at the zero start)


# ---------------------------------------------------------------- train
def evaluate_stored(model, policy, text, loader, dev):
    model.eval()
    L, L0, l2 = [], [], []
    with torch.no_grad():
        for b in loader:
            x, sq = head_goal(model, text, b, dev)
            L += demo_action_loss(policy, x, b, dev)[0].tolist()
            L0 += demo_action_loss(policy, b["x0"].to(dev), b, dev)[0].tolist()
            l2 += sq.sqrt().tolist()
    model.train()
    return float(np.mean(L)), float(np.mean(L0)), float(np.mean(l2))


def train(a):
    dev = "cuda"
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(f"{a.out}/args.json", "w"), indent=1)
    policy = load_grmg(f"{RUN}/eval_inputs/ckpts/gr_mg/epoch=47-step=83712.ckpt",
                       f"{REPO}/downstream/calvin/gr_mg/policy/config/train.json", dev)
    text = TextCache(policy)
    tr_eps = json.load(open(f"{HERE}/stage_b/train_list.json"))["episodes"][:a.n_train]
    if a.limit:
        tr_eps = tr_eps[:a.limit]
    tr_eps = [e for e in tr_eps if os.path.exists(f"{TRAIN_GOALS}/{e + 1}/edited_image.jpg")]
    va_eps = json.load(open(f"{RUN}/variant_a/val/contexts.json"))
    if a.limit:
        va_eps = va_eps[:a.limit]
    tr_root = TRAIN_GOALS
    if a.smoke_on_val:  # plumbing test only: train on the validation contexts
        tr_eps, tr_root = va_eps, f"{VA}/mfpred/{SUB}"
    t0 = time.time()
    tr, va = StoredWindows(tr_eps, tr_root), StoredWindows(va_eps, f"{VA}/mfpred/{SUB}")
    print(f"train {len(tr_eps)} contexts / {len(tr)} windows, val {len(va_eps)} / {len(va)}  ({time.time() - t0:.0f} s)",
          flush=True)
    st = np.stack([tr.ro[e][0] for e in tr_eps])
    model = CueHead(a.arch, st.mean(0), st.std(0) + 1e-3, scale=a.scale).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) *
                                              0.5 * (1 + np.cos(np.pi * min(s, a.steps) / a.steps)))
    dl = DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=4, collate_fn=collate, drop_last=True,
                    persistent_workers=True)
    vl = DataLoader(va, batch_size=8, shuffle=False, num_workers=4, collate_fn=collate)
    gen = torch.Generator(device=dev).manual_seed(0)
    log = open(f"{a.out}/log.jsonl", "a")
    v, v0, vl2 = evaluate_stored(model, policy, text, vl, dev)
    best = v
    rec = {"step": 0, "val": v, "val_x0": v0, "val_l2": vl2}
    log.write(json.dumps(rec) + "\n"); log.flush()
    print(rec, flush=True)
    torch.save(model.state_dict(), f"{a.out}/best.pt")
    step, run_l, run_a, t0 = 0, [], [], time.time()
    it = iter(dl)
    while step < a.steps:
        opt.zero_grad()
        for _ in range(a.accum):
            try:
                b = next(it)
            except StopIteration:
                it = iter(dl)
                b = next(it)
            x, sq = head_goal(model, text, b, dev)
            xa = augment([x], gen)[0]
            l = demo_action_loss(policy, xa, b, dev)[0].mean()
            reg = a.lam_l2 * (sq / 100).mean()  # (L2 / 10)^2
            ((l + reg) / a.accum).backward()
            run_l.append(l.item()); run_a.append(sq.detach().sqrt().mean().item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); step += 1
        if step % 50 == 0:
            print(f"step {step} loss {np.mean(run_l):.4f} l2 {np.mean(run_a):.2f}  {(time.time() - t0) / step:.2f} s/step",
                  flush=True)
            run_l, run_a = [], []
        if step % a.eval_every == 0 or step == a.steps:
            v, v0, vl2 = evaluate_stored(model, policy, text, vl, dev)
            rec = {"step": step, "val": v, "val_x0": v0, "val_l2": vl2, "time": time.time() - t0}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(rec, flush=True)
            torch.save(model.state_dict(), f"{a.out}/last.pt")
            if v < best:
                best = v
                torch.save(model.state_dict(), f"{a.out}/best.pt")
    print(f"HEAD_TRAIN_DONE best val {best:.5f}", flush=True)


# ---------------------------------------------------------------- eval on all va_val windows (as §0.6)
def save_case(root, name, e, src, img_u8):
    d = f"{root}/{name}/{SUB}/{e + 1}"
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(d):
        if f.startswith("edited_image."):
            os.remove(f"{d}/{f}")
    Image.open(find(src, "original_image")).save(f"{d}/original_image.png")
    open(f"{d}/edit_instruction.txt", "w").write(open(f"{src}/edit_instruction.txt").read())
    Image.fromarray(img_u8).save(f"{d}/edited_image.png")


def evaluate_full(a):
    dev = "cuda"
    policy = load_grmg(f"{RUN}/eval_inputs/ckpts/gr_mg/epoch=47-step=83712.ckpt",
                       f"{REPO}/downstream/calvin/gr_mg/policy/config/train.json", dev)
    text = TextCache(policy)
    args = json.load(open(f"{a.out}/args.json"))
    model = CueHead(args["arch"], scale=args["scale"]).to(dev)
    model.load_state_dict(torch.load(f"{a.out}/{a.ckpt}.pt", map_location=dev))
    model.eval()
    eps = json.load(open(f"{RUN}/variant_a/val/contexts.json"))
    if a.limit:
        eps = eps[:a.limit]
    sets = {c["episode"]: c["set"] for c in json.load(open(f"{HERE}/sets.json"))["contexts"]}
    ro = load_robot_obs(eps)
    out = []
    for e in eps:
        src = f"{VA}/mfpred/{SUB}/{e + 1}"
        s, x0, D, instr = context_inputs(src)
        b = {"start": s[None], "x0": x0[None], "D": D[None], "instruction": [instr],
             "state0": torch.from_numpy(ro[e][0]).float()[None]}
        with torch.no_grad():
            x, _ = head_goal(model, text, b, dev)
        x_q = from_u8(to_u8(x[0].cpu()))
        l2 = (x_q - x0).norm().item()
        x_r = from_u8(to_u8(matched_random(x0, D, l2, seed=20_000 + e))) if l2 > 0 else x0
        win = DemoWindows(e, ro[e], instr, step=4)
        rec = {"episode": e, "set": sets.get(e), "l2": l2, "l2_rand": (x_r - x0).norm().item()}
        for k, g in (("x0", x0), ("head", x_q), ("rand", x_r)):
            ls = []
            with torch.no_grad():
                for st in range(0, len(win), 8):
                    idx = list(range(st, min(st + 8, len(win))))
                    ls += demo_action_loss(policy, g[None].expand(len(idx), -1, -1, -1).to(dev), win.select(idx), dev)[0].tolist()
            rec[f"loss_{k}"] = float(np.mean(ls))
        out.append(rec)
        if a.write:
            save_case(VA, a.write, e, src, to_u8(x_q))
            save_case(VA, f"{a.write}_rand", e, src, to_u8(x_r))
    tag = f"eval_{a.ckpt}"
    with open(f"{a.out}/{tag}.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    lines = [f"{a.out} ({a.ckpt}): demo-action loss on all va_val windows (step 4)"]
    for name, sel in (("all", lambda r: True), ("F", lambda r: r["set"] == "F"), ("G", lambda r: r["set"] == "G"),
                      ("S", lambda r: r["set"] == "S"), ("not in sets", lambda r: r["set"] is None)):
        R = [r for r in out if sel(r)]
        if R:
            m = lambda k: np.mean([r[k] for r in R])
            lines.append(f"  {name:12s} n={len(R):3d}  x0 {m('loss_x0'):.4f}  head {m('loss_head'):.4f}  "
                         f"rand {m('loss_rand'):.4f}  cut {m('loss_x0') - m('loss_head'):+.4f}  "
                         f"head<x0 {np.mean([r['loss_head'] < r['loss_x0'] for r in R]):.2f}  L2 {m('l2'):.2f}")
    open(f"{a.out}/{tag}.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--arch", default="img", choices=["img", "text"])
    p.add_argument("--n-train", type=int, default=1500)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--scale", type=float, default=0.5)
    p.add_argument("--lam-l2", type=float, default=5e-4)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--limit", type=int, default=0, help="smoke test: first N contexts of train and val")
    p.add_argument("--smoke-on-val", action="store_true", help="plumbing test: train on the va_val contexts")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--ckpt", default="best")
    p.add_argument("--write", default="", help="with --eval: variant name for CALVIN-EVALS/va_val case folders")
    a = p.parse_args()
    if not os.path.isabs(a.out):
        a.out = f"{HERE}/{a.out}"
    evaluate_full(a) if a.eval else train(a)
