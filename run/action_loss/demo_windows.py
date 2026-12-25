"""Demo windows and GR-MG's demo-action loss for the action-loss upper bound (plan_final_mask.md §0.6).

A window ends at frame t of a d_train demo: 10 frames t-9..t (rendered by render_demo_frames.py) plus, per frame,
the 5 next actions. Action targets follow GR-MG's training data (downstream/calvin/gr_mg/policy/data/
calvin_dataset.py): delta between consecutive robot_obs in the earlier frame's end-effector frame, position x50,
rotation x20, gripper = next state's gripper in {0, 1}; actions past the demo's last frame are masked.
The loss is GR-MG's own training loss (trainer.py): SmoothL1 on arm actions + 0.01 x BCE on gripper actions.
"""
import glob
import os
import sys

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.dirname(HERE)
REPO = os.path.dirname(RUN)
sys.path.insert(0, os.path.join(REPO, "sge_goal", "variant_a"))
from behavior_loss import SEQ_LEN, policy_actions, rel_states  # noqa: E402  (also puts GR-MG on sys.path)
from utils.utils import euler2rotm, rotm2euler  # noqa: E402  GR-MG policy utils

ACT_LEN = 5
POS_SCALE, ROT_SCALE = 50.0, 20.0  # calvin_dataset.py ACTION_POS_SCALE / ACTION_ROT_SCALE
GRIPPER_RATIO = 0.01  # train.json trainer.gripper_loss_ratio
D_TRAIN = f"{RUN}/calvin/d_train"
FRAMES = os.environ.get("AL_FRAMES", f"{HERE}/frames")


def load_robot_obs(episodes):
    t = pq.read_table(sorted(glob.glob(f"{D_TRAIN}/contexts_part*.parquet")),
                      columns=["episode_index", "length", "robot_obs"]).to_pylist()
    return {r["episode_index"]: np.asarray(r["robot_obs"], np.float64).reshape(r["length"], 15)
            for r in t if r["episode_index"] in set(episodes)}


def window_ends(length, step=4):
    """Full 10-frame windows with at least one valid next action: t = 9, 13, ... <= length - 2."""
    return list(range(SEQ_LEN - 1, length - 1, step))


def action_targets(ro, t):
    """arm (10, 5, 6), gripper (10, 5), mask (10, 5) for the window ending at t (ro: (L, 15) robot_obs)."""
    L, st = len(ro), t - SEQ_LEN + 1
    buf, valid = [], []
    for k in range(SEQ_LEN + ACT_LEN - 1):
        i0, i1 = st + k, st + k + 1
        if i1 <= L - 1:
            r0 = euler2rotm(ro[i0, 3:6])
            a = np.zeros(7)
            a[:3] = r0.T @ (ro[i1, :3] - ro[i0, :3]) * POS_SCALE
            a[3:6] = rotm2euler(r0.T @ euler2rotm(ro[i1, 3:6])) * ROT_SCALE
            a[6] = (ro[i1, -1] + 1.0) / 2.0
            buf.append(a)
            valid.append(1.0)
        else:
            buf.append(np.zeros(7))
            valid.append(0.0)
    acts = np.stack([buf[i:i + ACT_LEN] for i in range(SEQ_LEN)])  # (10, 5, 7)
    mask = np.stack([valid[i:i + ACT_LEN] for i in range(SEQ_LEN)])
    return (torch.from_numpy(acts[..., :6]).float(), torch.from_numpy(acts[..., 6]).float(),
            torch.from_numpy(mask).float())


class DemoWindows:
    """All windows of one demo, as one batch dict for behavior_loss.policy_actions plus action targets."""

    def __init__(self, episode, ro, instruction, step=4, ends=None):
        z = np.load(f"{FRAMES}/ep_{episode}.npz")
        static = torch.from_numpy(z["static"]).permute(0, 3, 1, 2).float() / 255.0
        wrist = torch.from_numpy(z["wrist"]).permute(0, 3, 1, 2).float() / 255.0
        self.ends = ends if ends is not None else window_ends(len(ro), step)
        items = []
        for t in self.ends:
            fids = list(range(t - SEQ_LEN + 1, t + 1))
            arm_s, grip_s = rel_states(ro[fids])
            arm_t, grip_t, mask = action_targets(ro, t)
            items.append({"rgb01": static[fids], "hand01": wrist[fids], "arm_state": torch.from_numpy(arm_s).float(),
                          "gripper_state": torch.from_numpy(grip_s), "arm_target": arm_t, "grip_target": grip_t,
                          "act_mask": mask})
        self.batch = {k: torch.stack([it[k] for it in items]) for k in items[0]}
        self.batch["instruction"] = [instruction] * len(items)

    def __len__(self):
        return len(self.ends)

    def select(self, idx):
        out = {k: v[idx] for k, v in self.batch.items() if k != "instruction"}
        out["instruction"] = [self.batch["instruction"][i] for i in idx]
        return out


def demo_action_loss(policy, goal01, batch, device):
    """Per-window GR-MG loss (b,) and its arm / gripper parts; goal01 (b, 3, 200, 200) in [0, 1]."""
    arm, grip = policy_actions(policy, goal01, batch, device)  # (b, 10, 5, 6), sigmoid probs (b, 10, 5)
    m = batch["act_mask"].to(device)
    tgt = batch["arm_target"].to(device)
    arm_l = (F.smooth_l1_loss(arm, tgt, reduction="none").mean(-1) * m).sum((1, 2)) / m.sum((1, 2))
    p = grip.clamp(1e-6, 1 - 1e-6)
    grip_l = (F.binary_cross_entropy(p, batch["grip_target"].to(device), reduction="none") * m).sum((1, 2)) / m.sum((1, 2))
    return arm_l + GRIPPER_RATIO * grip_l, arm_l, grip_l
