"""Policy fine-tuning (plan_final_mask.md §0.8): fine-tune GR-MG on d_train demos with a chosen goal source.

Starts from the public GR-MG checkpoint (epoch 47, trained on CALVIN ABC; our tests run in env D) and trains on the
4,465 d_train (env D) training contexts of run/policy_ft/train_list.json. Same model, losses, augmentation and
action targets as GR-MG's own training (policy/training/trainer.py, policy/data/calvin_dataset.py); only the goal
image changes, per arm:
  orig  GR-MG's own: a frame 0-24 steps after the window (capped at the demo's last frame)
  real  the demo's last frame (what our evaluation gives as the ground-truth goal)
  mix   our generated goal with probability --p-gen, else the demo's last frame
  gen   our generated goal always
Generated goals (learned M_i -> mfpred M_f -> released Step 3, seed 5000) come from CALVIN-EVALS/al_train and
pft_train; like the evaluation loader they are resized to 200 x 200 (bicubic) before GR-MG's 224 preprocessing.
Validation: action loss (arm SmoothL1 + 0.01 x gripper BCE, eval mode) on the 300 va_val contexts, windows every
8 frames, with our generated goal and with the demo's last frame.
--distill L (v2, §0.8 gentler recipe): adds L x [SmoothL1 + 0.01 x BCE] between the policy's eval-mode actions with
the sample's goal and the frozen GR-MG's actions on the same frames with the demo's last frame, so the policy keeps
the frozen policy's behaviour while learning to read our goals. --accum k accumulates k batches per step.
Saves <out>/epoch=<k>-step=<s>.ckpt in the format evaluate/eval_method.py loads ({'epoch', 'state_dict'}).
"""
import argparse
import glob
import json
import math
import os
import random
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.dirname(HERE)
REPO = os.path.dirname(RUN)
sys.path.insert(0, os.path.join(REPO, "sge_goal", "variant_a"))
import behavior_loss  # noqa: E402,F401  (puts GR-MG and its deps on sys.path)
from utils.utils import euler2rotm, rotm2euler  # noqa: E402


SUB = "calvin_abcd_test_data"
GOAL_DIRS = [f"{RUN}/CALVIN-EVALS/al_train/mfpred/{SUB}", f"{RUN}/CALVIN-EVALS/pft_train/mfpred/{SUB}"]
VAL_GOALS = f"{RUN}/CALVIN-EVALS/va_val/mfpred/{SUB}"
VAL_FRAMES = f"{RUN}/action_loss/frames"
CKPT = f"{RUN}/eval_inputs/ckpts/gr_mg/epoch=47-step=83712.ckpt"
CONFIG = f"{REPO}/downstream/calvin/gr_mg/policy/config/train.json"
SEQ, ACT = 10, 5
POS_SCALE, ROT_SCALE = 50.0, 20.0
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def load_meta(episodes):
    t = pq.read_table(sorted(glob.glob(f"{RUN}/calvin/d_train/contexts_part*.parquet")),
                      columns=["episode_index", "length", "robot_obs", "instruction"]).to_pylist()
    s = set(episodes)
    return {r["episode_index"]: (np.asarray(r["robot_obs"], np.float64).reshape(r["length"], 15), r["instruction"])
            for r in t if r["episode_index"] in s}


def frame_paths(dirs):
    out = {}
    for d in dirs:
        for f in glob.glob(f"{d}/**/ep_*.npz", recursive=True):
            out[int(os.path.basename(f)[3:-4])] = f
    return out


def goal_path(e, dirs):
    for d in dirs:
        p = f"{d}/{e + 1}/edited_image.jpg"
        if os.path.exists(p):
            return p
    return None


def window(ro, st):
    """GR-MG targets for the window starting at st (calvin_dataset.py, traj_st = 0, traj_ed = L - 1)."""
    L = len(ro)
    ed, act_ed = st + SEQ, st + SEQ + ACT - 1
    buf = [ro[i] if i <= L - 1 else None for i in range(st, act_ed + 1)]
    acts, valid = [], []
    for k in range(SEQ + ACT - 1):
        if buf[k] is not None and buf[k + 1] is not None:
            r0 = euler2rotm(buf[k][3:6])
            a = np.zeros(7)
            a[:3] = r0.T @ (buf[k + 1][:3] - buf[k][:3]) * POS_SCALE
            a[3:6] = rotm2euler(r0.T @ euler2rotm(buf[k + 1][3:6])) * ROT_SCALE
            a[6] = (buf[k + 1][-1] + 1.0) / 2.0
            acts.append(a)
            valid.append(1)
        else:
            acts.append(np.zeros(7))
            valid.append(0)
    action = torch.from_numpy(np.array([acts[i:i + ACT] for i in range(SEQ)])).float()
    amask = torch.from_numpy(np.array([valid[i:i + ACT] for i in range(SEQ)])).long()
    states = ro[st:ed]
    arm, grip = states[:, :6], (states[:, -1:] + 1.0) / 2.0
    rel = np.zeros((SEQ, 7), np.float32)
    r0 = euler2rotm(arm[0, 3:6])
    rel[0, 6] = grip[0, 0]
    for i in range(1, SEQ):
        rel[i, :3] = r0.T @ (arm[i, :3] - arm[0, :3])
        rel[i, 3:6] = rotm2euler(r0.T @ euler2rotm(arm[i, 3:6]))
        rel[i, 6] = grip[i, 0]
    progress = torch.tensor([(st + i) / (L - 1) for i in range(SEQ)]).float()
    return action, amask, torch.from_numpy(rel), progress


class PFTData(Dataset):
    """Windows of GR-MG training data as uint8 images; augmentation and resizing run on the GPU (gpu_preprocess)."""

    def __init__(self, episodes, frames, meta, goals, mode, p_gen=0.5, stride=1):
        self.frames, self.meta, self.goals, self.mode, self.p_gen = frames, meta, goals, mode, p_gen
        self.with_real = False  # also append the demo's last frame (the teacher's goal) to the static stack
        self.items = [(e, st) for e in episodes for st in range(0, len(meta[e][0]) - SEQ, stride)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        e, st = self.items[i]
        ro, text = self.meta[e]
        L = len(ro)
        z = np.load(self.frames[e])
        zs = z["static"]
        ed = st + SEQ
        mode = self.mode
        if mode == "mix":
            mode = "gen" if random.random() < self.p_gen else "real"
        if mode == "orig":
            g = zs[random.randrange(ed, min(L, ed + 25))]
        elif mode == "real":
            g = zs[L - 1]
        else:
            g = np.asarray(Image.open(self.goals[e]).convert("RGB").resize((200, 200), Image.BICUBIC))
        stack = [zs[st:ed], g[None]] + ([zs[L - 1][None]] if self.with_real else [])
        static = torch.from_numpy(np.concatenate(stack, 0)).permute(0, 3, 1, 2).contiguous()
        hand = torch.from_numpy(z["wrist"][st:ed]).permute(0, 3, 1, 2).contiguous()
        action, amask, rel, progress = window(ro, st)
        return {"static_u8": static, "hand_u8": hand, "rel_state": rel, "action": action, "action_mask": amask,
                "attention_mask": torch.ones(SEQ).long(), "text": [text], "progress": progress,
                "is_gen": torch.tensor(mode == "gen")}


def shift_aug(x, pad):
    """RandomShiftsSingleAug for a batch: x (b, n, 3, h, w); one random shift per sample, shared by its n images."""
    b, n, c, h, w = x.shape
    y = F.pad(x.reshape(b, n * c, h, w), (pad,) * 4, mode="replicate")
    eps = 1.0 / (h + 2 * pad)
    ar = torch.linspace(-1.0 + eps, 1.0 - eps, h + 2 * pad, device=x.device, dtype=x.dtype)[:h]
    ar = ar.unsqueeze(0).repeat(h, 1).unsqueeze(2)
    grid = torch.cat([ar, ar.transpose(1, 0)], dim=2).unsqueeze(0).repeat(b, 1, 1, 1)
    shift = torch.randint(0, 2 * pad + 1, size=(b, 1, 1, 2), device=x.device).to(x.dtype) * (2.0 / (h + 2 * pad))
    out = F.grid_sample(y, grid + shift, padding_mode="zeros", align_corners=False)
    return out.reshape(b, n, c, h, w)


def gpu_preprocess(batch, device, train):
    """uint8 -> [0, 1] -> (train: random shift, pad 10 static / 4 hand) -> 224 bicubic -> ImageNet normalisation,
    as calvin_dataset.py's static / hand preprocessing. The goal is the last image of the static stack, so it gets
    the window's shift, as in GR-MG."""
    mean = torch.tensor(MEAN, device=device).view(1, 1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 1, 3, 1, 1)
    out = {}
    for key, pad in (("static_u8", 10), ("hand_u8", 4)):
        x = batch[key].to(device, non_blocking=True).float() / 255.0
        if train:
            x = shift_aug(x, pad)
        b, n, c, h, w = x.shape
        x = F.interpolate(x.reshape(b * n, c, h, w), size=(224, 224), mode="bicubic", align_corners=False)
        out[key] = ((x.reshape(b, n, c, 224, 224) - mean) / std)
    batch = dict(batch)
    st = out["static_u8"]
    if batch.get("with_real") is not None:  # last image: the teacher's goal, same shift as the window
        batch["goal_real"] = st[:, -1].contiguous()
        st = st[:, :-1]
    batch["goal_rgb"] = st[:, -1].contiguous()
    batch["rgb"] = st[:, :-1].contiguous()
    batch["hand_rgb"] = out["hand_u8"].contiguous()
    return batch


def worker_init(wid):
    s = torch.initial_seed() % 2**31
    random.seed(s)
    np.random.seed(s % 2**31)


def build_model(device):
    import clip
    import policy.model.vision_transformer as vits
    from policy.model.model import GR_MG
    cfg = json.load(open(CONFIG))
    pc, ic, tc = cfg["policy"], cfg["input"], cfg["trainer"]
    mae = vits.__dict__["vit_base"](patch_size=16, num_classes=0)
    mae.requires_grad_(False)
    clip_model, _ = clip.load("ViT-B/32", device="cpu")
    clip_model.requires_grad_(False)
    target = [k for k in ("act_pred", "fwd_pred", "fwd_pred_hand", "progress_pred") if tc[k]]
    model = GR_MG(state_dim=ic["state_dim"], act_dim=ic["act_dim"], act_len=pc["act_len"],
                  act_latent_dim=pc["act_latent_dim"], act_encoder_dim=pc["act_encoder_dim"],
                  act_decoder_dim=pc["act_decoder_dim"], progress_decoder_dim=pc["progress_decoder_dim"],
                  hidden_size=pc["embed_dim"], model_mae=mae, clip_model=clip_model, img_feat_dim=pc["img_feat_dim"],
                  lang_feat_dim=pc["lang_feat_dim"], patch_feat_dim=pc["patch_feat_dim"],
                  resampler_params=pc["resampler_params"], max_length=pc["seq_len"], training_target=target,
                  without_norm_pix_loss=tc["without_norm_pix_loss"], use_hand_rgb=ic["use_hand_rgb"],
                  use_state=ic["use_state"], use_resampler=pc["use_resampler"], n_layer=pc["n_layer"],
                  n_head=pc["n_head"], n_inner=4 * pc["embed_dim"], activation_function=pc["activation_function"],
                  n_positions=1024, resid_pdrop=pc["dropout"], attn_pdrop=pc["dropout"], device=device)
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict({k[6:]: v for k, v in sd.items() if "model." in k}, strict=True)
    return model.to(device), tc


def grmg_loss(model, batch, tc, device, training, teacher=None, distill=0.0):
    """trainer.py training_step / validation_step, unchanged except for the logging (and the optional distill term)."""
    b = gpu_preprocess(batch, device, training)
    b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
    action, amask, att = b["action"], b["action_mask"], b["attention_mask"]
    arm_t, grip_t = action[..., :6], action[..., 6]
    state = b["rel_state"]
    inp = {"goal_rgb": b["goal_rgb"], "rgb": b["rgb"], "hand_rgb": b["hand_rgb"], "arm_action": arm_t,
           "gripper_action": grip_t, "arm_state": state[..., :6],
           "gripper_state": F.one_hot(state[..., 6].long(), num_classes=2).type_as(state),
           "attention_mask": att, "text": b["text"], "progress": b["progress"]}
    p = model(inp, is_training=training)
    act_len = arm_t.size(2)
    mu, logvar = p["action_mu_preds"].float(), p["action_logvar_preds"].float()
    mu, logvar = mu.view(-1, mu.shape[-1]), logvar.view(-1, logvar.shape[-1])
    kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(1).mean()
    m = amask.view(-1, act_len)[att.flatten() > 0].flatten() > 0
    arm_p = p["arm_action_preds"].float().reshape(-1, act_len, 6)[att.flatten() > 0].reshape(-1, 6)[m]
    arm_tt = arm_t.reshape(-1, act_len, 6)[att.flatten() > 0].reshape(-1, 6)[m]
    l_arm = F.smooth_l1_loss(arm_p, arm_tt)
    g_p = p["gripper_action_preds"].float().reshape(-1, act_len)[att.flatten() > 0].flatten()[m]
    g_t = grip_t.reshape(-1, act_len)[att.flatten() > 0].flatten()[m]
    l_grip = F.binary_cross_entropy_with_logits(g_p, g_t)
    out = {"arm": l_arm, "grip": l_grip, "kl": kl}
    loss = l_arm + tc["gripper_loss_ratio"] * l_grip + tc["kl_loss_ratio"] * kl
    n = tc["fwd_pred_next_n"]
    seq = arm_t.size(1)
    om = att[:, n:].float()
    lo = ((p["obs_preds"][:, :seq - n].float() - p["obs_target"][:, n:].float()) ** 2).mean(-1).mean(-1)
    out["obs"] = (lo * om).sum() / om.sum()
    lh = ((p["obs_hand_preds"][:, :seq - n].float() - p["obs_hand_target"][:, n:].float()) ** 2).mean(-1).mean(-1)
    out["hand"] = (lh * om).sum() / om.sum()
    loss = loss + tc["fwd_loss_ratio"] * (out["obs"] + out["hand"])
    diff = (p["progress_preds"].float() - p["progress_targets"].float()) * att
    out["progress"] = (diff ** 2).sum() / att.sum()
    loss = loss + tc["progress_loss_ratio"] * out["progress"]
    if teacher is not None and distill > 0:
        valid = (att.flatten() > 0)
        sp = model(inp, is_training=False)
        with torch.no_grad():
            tp = teacher({**inp, "goal_rgb": b["goal_real"]}, is_training=False)
        sa = sp["arm_action_preds"].float().reshape(-1, act_len, 6)[valid].reshape(-1, 6)[m]
        ta = tp["arm_action_preds"].float().reshape(-1, act_len, 6)[valid].reshape(-1, 6)[m]
        sg = sp["gripper_action_preds"].float().reshape(-1, act_len)[valid].flatten()[m]
        tg = torch.sigmoid(tp["gripper_action_preds"].float().reshape(-1, act_len)[valid].flatten()[m])
        out["dist"] = F.smooth_l1_loss(sa, ta) + tc["gripper_loss_ratio"] * F.binary_cross_entropy_with_logits(sg, tg)
        loss = loss + distill * out["dist"]
    out["loss"] = loss
    out["act"] = l_arm + tc["gripper_loss_ratio"] * l_grip
    return out


@torch.no_grad()
def validate(model, loaders, tc, device, max_batches=None):
    model.eval()
    res = {}
    for name, dl in loaders.items():
        tot, n = {"act": 0.0, "arm": 0.0, "grip": 0.0}, 0
        for k, batch in enumerate(dl):
            if max_batches and k >= max_batches:
                break
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = grmg_loss(model, batch, tc, device, training=False)
            bs = batch["action"].shape[0]
            for key in tot:
                tot[key] += float(o[key]) * bs
            n += bs
        res[name] = {k: v / n for k, v in tot.items()}
    model.train()
    return res


def save(model, out, epoch, step):
    sd = {"model." + k: v.detach().cpu() for k, v in model.state_dict().items()}
    path = f"{out}/epoch={epoch}-step={step}.ckpt"
    torch.save({"epoch": epoch, "global_step": step, "state_dict": sd}, path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["orig", "real", "mix", "gen"])
    ap.add_argument("--p-gen", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--min-lr-scale", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--val-batches", type=int, default=0, help="0 = all va_val windows")
    ap.add_argument("--save-steps", default="", help="Comma-separated steps to save a checkpoint at (plus the last).")
    ap.add_argument("--max-episodes", type=int, default=0, help="Timing / smoke runs: first N rendered contexts.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--distill", type=float, default=0.0, help="Weight of the pull toward the frozen policy.")
    ap.add_argument("--accum", type=int, default=1, help="Batches accumulated per optimizer step.")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda"

    lst = json.load(open(f"{HERE}/train_list.json"))
    frames = frame_paths([f"{HERE}/frames"])
    eps = [e for e in lst["episodes"] if e in frames]
    goals = {e: goal_path(e, GOAL_DIRS) for e in eps}
    if a.mode in ("mix", "gen"):
        missing = [e for e in eps if goals[e] is None]
        if a.max_episodes:
            eps = [e for e in eps if goals[e] is not None]
        else:
            assert not missing, f"{len(missing)} contexts without a generated goal"
    if a.max_episodes:
        eps = eps[:a.max_episodes]
    else:
        assert len(eps) == len(lst["episodes"]), f"only {len(eps)} of {len(lst['episodes'])} contexts rendered"
    val_eps = lst["va_val"]
    meta = load_meta(eps + val_eps)
    vframes = frame_paths([VAL_FRAMES])
    vgoals = {e: goal_path(e, [VAL_GOALS]) for e in val_eps}
    assert all(e in vframes and vgoals[e] for e in val_eps)

    train = PFTData(eps, frames, meta, goals, a.mode, a.p_gen)
    train.with_real = a.distill > 0
    dl = DataLoader(train, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                    worker_init_fn=worker_init, persistent_workers=True, pin_memory=True)
    vl = {g: DataLoader(PFTData(val_eps, vframes, meta, vgoals, g, stride=8), batch_size=a.batch,
                        shuffle=False, num_workers=4) for g in ("gen", "real")}
    print(f"distill {a.distill}, accum {a.accum} (effective batch {a.batch * a.accum})", flush=True)
    print(f"mode {a.mode} (p_gen {a.p_gen}): {len(eps)} contexts, {len(train)} windows, "
          f"{len(train) / a.batch:.0f} steps per pass; {a.steps} steps; va_val {len(val_eps)} contexts", flush=True)

    model, tc = build_model(device)
    model.train()
    teacher = None
    if a.distill > 0:
        teacher, _ = build_model(device)
        teacher.eval().requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable {sum(p.numel() for p in params) / 1e6:.1f} M of "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.999), weight_decay=0.0)

    def lr_at(s):
        if s < a.warmup:
            return s / a.warmup
        r = (s - a.warmup) / max(1, a.steps - a.warmup)
        return a.min_lr_scale + (1 - a.min_lr_scale) * 0.5 * (1 + math.cos(math.pi * r))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    vb = a.val_batches or None
    log = open(f"{a.out}/log.jsonl", "a")
    v0 = validate(model, vl, tc, device, vb)
    print(f"step 0 val {json.dumps(v0)}", flush=True)
    log.write(json.dumps({"step": 0, "val": v0}) + "\n")
    log.flush()
    saves = {int(s) for s in a.save_steps.split(",") if s}
    step, t0, run, micro = 0, time.time(), {}, 0
    torch.cuda.reset_peak_memory_stats()
    opt.zero_grad(set_to_none=True)
    while step < a.steps:
        for batch in dl:
            if a.distill > 0:
                batch["with_real"] = True
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = grmg_loss(model, batch, tc, device, training=True, teacher=teacher, distill=a.distill)
            (o["loss"] / a.accum).backward()
            micro += 1
            if micro % a.accum:
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            for k in ("loss", "act", "arm", "grip", "kl", "obs", "hand", "progress", "dist"):
                if k in o:
                    run[k] = run.get(k, 0.0) + float(o[k])
            run["gen"] = run.get("gen", 0.0) + float(batch["is_gen"].float().mean())
            if step % 50 == 0:
                el = time.time() - t0
                msg = {k: round(v / 50, 5) for k, v in run.items()}
                print(f"step {step} {json.dumps(msg)} lr {sched.get_last_lr()[0]:.2e} {el / step:.2f} s/step "
                      f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
                log.write(json.dumps({"step": step, "train": msg, "s_per_step": el / step}) + "\n")
                log.flush()
                run = {}
            if step % a.val_every == 0 or step == a.steps:
                v = validate(model, vl, tc, device, vb)
                print(f"step {step} val {json.dumps(v)}", flush=True)
                log.write(json.dumps({"step": step, "val": v}) + "\n")
                log.flush()
            if step in saves or step == a.steps:
                print("saved", save(model, a.out, 100 + step // 1000, step), flush=True)
            if step >= a.steps:
                break
    print(f"PFT_TRAIN_DONE {step} steps, {(time.time() - t0) / 3600:.2f} h")


if __name__ == "__main__":
    main()
