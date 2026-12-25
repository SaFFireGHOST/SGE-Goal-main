"""Render every frame of selected d_train demos by resetting CALVIN to each frame's stored state (§0.6 stage 0).

d_train keeps images only for the two stored GR-MG windows (e.g. frames 32-51 of 64). The action-loss test needs
windows over the whole demo, so each frame is re-rendered from its robot_obs / scene_obs. The stored frames
are the check: mean |rendered - stored| per frame, static and wrist camera (0-255 scale).

Writes run/action_loss/frames/ep_<episode>.npz (static uint8 (L, 200, 200, 3), wrist uint8 (L, 84, 84, 3)) and
run/action_loss/frames/render_check.json. Skips episodes already rendered.

Run from run/gr_mg_ws with run/eval_env.sh sourced (eval env's CALVIN wrapper), e.g.
    python ../action_loss/render_demo_frames.py --episodes va_val
"""
import argparse
import glob
import io
import json
import os
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from PIL import Image

import eval_method as em  # downstream/calvin/gr_mg/evaluate/eval_method.py

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.dirname(HERE)
D_TRAIN = f"{RUN}/calvin/d_train"
OBS_SPACE = {"rgb_obs": ["rgb_static", "rgb_gripper"], "depth_obs": [], "state_obs": ["robot_obs"],
             "actions": ["rel_actions"], "language": ["language"]}


def episodes_from(arg):
    if arg == "va_val":
        return json.load(open(f"{RUN}/variant_a/val/contexts.json"))
    if arg == "sets":
        return [r["episode"] for r in json.load(open(f"{HERE}/sets.json"))["contexts"]]
    return [int(e) for e in arg.split(",")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", default="va_val", help="va_val | sets | comma-separated episode indices")
    p.add_argument("--out", default=f"{HERE}/frames")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    eps = episodes_from(args.episodes)
    todo = [e for e in eps if not os.path.exists(f"{args.out}/ep_{e}.npz")]
    print(f"{len(eps)} episodes, {len(todo)} to render", flush=True)

    ctx = {r["episode_index"]: r for r in pq.read_table(
        sorted(glob.glob(f"{D_TRAIN}/contexts_part*.parquet")),
        columns=["episode_index", "length", "robot_obs", "scene_obs"]).to_pylist() if r["episode_index"] in set(eps)}
    stored = {}
    for f in sorted(glob.glob(f"{D_TRAIN}/frames_part*.parquet")):
        t = pq.read_table(f)
        t = t.filter(pc.is_in(t["episode_index"], value_set=pa.array(sorted(eps), pa.int64())))
        for r in t.to_pylist():
            stored[(r["episode_index"], r["frame"])] = (r["image"], r["wrist"])

    env = em._make_env(f"{RUN}/eval_inputs/task_D_D", OBS_SPACE, 0)
    check_path = f"{args.out}/render_check.json"
    check = json.load(open(check_path)) if os.path.exists(check_path) else {}
    t0 = time.time()
    for n, e in enumerate(todo):
        c = ctx[e]
        L = c["length"]
        ro = np.asarray(c["robot_obs"], dtype=np.float64).reshape(L, 15)
        so = np.asarray(c["scene_obs"], dtype=np.float64).reshape(L, 24)
        static = np.zeros((L, 200, 200, 3), np.uint8)
        wrist = np.zeros((L, 84, 84, 3), np.uint8)
        for i in range(L):
            env.reset(robot_obs=ro[i], scene_obs=so[i])
            obs = env.get_obs()["rgb_obs"]
            static[i], wrist[i] = obs["rgb_static"], obs["rgb_gripper"]
        d_s, d_w = [], []
        for i in range(L):
            if (e, i) in stored:
                img, wr = stored[(e, i)]
                d_s.append(np.abs(static[i].astype(float) - np.asarray(Image.open(io.BytesIO(img)).convert("RGB"), float)).mean())
                d_w.append(np.abs(wrist[i].astype(float) - np.asarray(Image.open(io.BytesIO(wr)).convert("RGB"), float)).mean())
        np.savez_compressed(f"{args.out}/ep_{e}.npz", static=static, wrist=wrist)
        check[str(e)] = {"length": L, "n_checked": len(d_s), "static_mae": float(np.mean(d_s)),
                         "static_mae_max": float(np.max(d_s)), "wrist_mae": float(np.mean(d_w)),
                         "wrist_mae_max": float(np.max(d_w))}
        if n % 10 == 0 or n == len(todo) - 1:
            json.dump(check, open(check_path, "w"), indent=1)
            print(f"[{n + 1}/{len(todo)}] ep {e} L={L} static MAE {np.mean(d_s):.3f} (max {np.max(d_s):.3f}) "
                  f"wrist {np.mean(d_w):.3f}  {(time.time() - t0) / (n + 1):.1f} s/ep", flush=True)
    json.dump(check, open(check_path, "w"), indent=1)
    v = list(check.values())
    print(f"done: {len(v)} episodes; static MAE mean {np.mean([x['static_mae'] for x in v]):.3f}, "
          f"worst frame {max(x['static_mae_max'] for x in v):.3f}; wrist mean {np.mean([x['wrist_mae'] for x in v]):.3f}, "
          f"worst {max(x['wrist_mae_max'] for x in v):.3f}")


if __name__ == "__main__":
    main()
