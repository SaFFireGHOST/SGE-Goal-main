"""Apply the start-image colour rule to the push_into_drawer test rows (v2 mapping). Inputs: the HF original image
(resized 208 -> 200 bicubic, as the eval does) and the robot_obs of the row's reset state. Writes
run/final_mask/colour_rule/test_choices.json and compares with the oracle colour (for reporting only)."""
import json, glob, io, sys, numpy as np, pyarrow.parquet as pq
from PIL import Image
sys.path.insert(0, "run/final_mask/colour_rule"); import rule
mp = [m for m in json.load(open("run/eval_inputs/hf_calvin_mapping_v2.json"))["matches"] if m["task"] == "push_into_drawer"]
te = pq.read_table(glob.glob("run/calvin/hf_dataset/data/test-*.parquet"), columns=["original_image"]).to_pylist()
orc = {int(k): v[0] for k, v in json.load(open("run/final_mask/pid_v2_oracle_instructions.json")).items()}
out = {}
for m in mp:
    i = m["hf_row"]
    img = np.asarray(Image.open(io.BytesIO(te[i]["original_image"]["bytes"])).convert("RGB").resize((200, 200), Image.BICUBIC))
    ro = np.load(f"run/eval_inputs/task_D_D_v2/validation/episode_{m['start_frame']:07d}.npz")["robot_obs"]
    c, info = rule.choose(img, ro)
    out[i] = dict(colour=c, oracle=orc[i], info=info)
json.dump(out, open("run/final_mask/colour_rule/test_choices.json", "w"), indent=1)
agree = sum(v["colour"] == v["oracle"] for v in out.values()); none = sum(v["colour"] is None for v in out.values())
print(f"rule = oracle colour on {agree}/{len(out)} rows; no pick on {none}")
for i, v in out.items():
    if v["colour"] != v["oracle"]: print(" differs", i, v["colour"], "oracle", v["oracle"], {c: (d["dpx"], d["in_drawer"], d["held"], d["stacked"]) for c, d in v["info"].items()})
