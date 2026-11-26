"""CALVIN task-oracle check of every test row under the old and the new (v2) mapping.
For a mapping row (start_frame s, end_frame e, scored task T): reset the CALVIN env to the recorded
state at s and at e, read env.get_info(), and ask the official oracle which tasks the recorded transition
s -> e completes. "label ok" = T is among them, i.e. the demonstrator really did T between s and e.
(Old mapping: s, e are its window's frames; new: the matched frames.)
Run from run/gr_mg_ws with run/eval_env.sh sourced, gate0 python."""
import json, sys, numpy as np, hydra, collections
from pathlib import Path
from omegaconf import OmegaConf
from calvin_env.envs.play_table_env import get_env
R = Path("/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main/run"); D = R / "calvin/d_val"
ids = np.load(D / "frame_ids.npy"); RO = np.load(D / "robot_obs.npy"); SO = np.load(D / "scene_obs.npy")
pos = {int(f): i for i, f in enumerate(ids)}
env = get_env(R / "eval_inputs/task_D_D/validation", show_gui=False, obs_space={"rgb_obs": ["rgb_static"], "depth_obs": [], "state_obs": ["robot_obs"], "actions": ["rel_actions"], "language": ["language"]})
oracle = hydra.utils.instantiate(OmegaConf.load("calvin/calvin_models/conf/callbacks/rollout/tasks/new_playtable_tasks.yaml"))
def info(f):
    k = pos[f]; env.reset(robot_obs=RO[k], scene_obs=SO[k]); return env.get_info()
res = {}
for name, path in [("old", R / "eval_inputs/hf_calvin_mapping.json"), ("v2", R / "eval_inputs/hf_calvin_mapping_v2.json")]:
    M = json.load(open(path))["matches"]; out = []
    for m in M:
        s, e = m["start_frame"], m["end_frame"]
        done = sorted(oracle.get_task_info(info(s), info(e)))
        out.append(dict(hf_row=m["hf_row"], task=m["task"], done=done, ok=m["task"] in done))
    res[name] = out
    ok = sum(o["ok"] for o in out); print(f"{name}: recorded transition completes the scored task in {ok}/{len(out)} rows ({100*ok/len(out):.1f}%)", flush=True)
    print(f"   transitions completing no task at all: {sum(not o['done'] for o in out)}")
v2 = {o["hf_row"]: o for o in res["v2"]}; M2 = {m["hf_row"]: m for m in json.load(open(R / "eval_inputs/hf_calvin_mapping_v2.json"))["matches"]}
bad = [o for o in res["v2"] if not o["ok"]]
print("\nv2 rows where the scored (instruction) task is NOT what the recorded step does:", len(bad))
for k, c in collections.Counter((o["task"], ",".join(o["done"]) or "-") for o in bad).most_common(20): print(f"  {c:3d}  instruction {k[0]:24s} recorded step does: {k[1]}")
json.dump(res, open(R / "calvin/oracle_check_v2.json", "w"))
