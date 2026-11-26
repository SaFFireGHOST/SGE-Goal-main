"""Count colour-free block instructions (>=2 block colours visible) in train/validation/test.
Train has no CALVIN task label, so the task family comes from the instruction text; the rule is checked against
the test set's task labels. The moved block's colour (what a relabel would name) is read from original vs edited."""
import json, glob, io, re, collections, sys
import numpy as np, pyarrow.parquet as pq
from PIL import Image
R = "run"
COL = re.compile(r"\b(red|blue|pink)\b"); OBJ = re.compile(r"\b(block|blocks|object|objects|cube|one|tower|stack)\b")
NONBLOCK = re.compile(r"\b(light|led|lamp|button|switch|lightbulb|bulb)\b")
def masks(img):
    a = np.asarray(img.convert("RGB")).astype(int); r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return {"red": (r > 150) & (g < 70) & (b < 70), "blue": (b > 120) & (r < 70) & (g < 70), "pink": (r > 150) & (b > 120) & (g < 90)}
def family(ins):
    if re.search(r"unstack|collapse|take off|remove|top (block|one)|from the (stack|tower)|off the (stack|tower)", ins): return "unstack"
    if re.search(r"on top of|\bstack|another block|tower", ins): return "stack"
    if re.search(r"\bslider\b|sliding|cabinet", ins):
        return "lift from slider" if re.search(r"\b(lift|pick|grasp|grab|take|hold)\b.*\b(from|out of|in|inside)\b", ins) else "place in slider"
    if "drawer" in ins:
        if re.search(r"\b(lift|pick|grasp|grab|take|hold)\b.*\b(from|out of|in|inside)\b", ins): return "lift from drawer"
        if re.search(r"\b(push|slide|sweep|shove|falls)\b", ins): return "push into drawer"
        return "place in drawer"
    if re.search(r"\b(rotate|turn)\b", ins): return "rotate"
    if re.search(r"\b(push|slide|sweep|shove)\b", ins): return "push left/right"
    if re.search(r"\b(lift|pick|grasp|grab|take|hold)\b", ins): return "lift from table"
    return "other"
def run(split):
    t = pq.read_table(sorted(glob.glob(f"{R}/calvin/hf_dataset/data/{split}-*.parquet")), columns=["id", "original_image", "edited_image", "edit_instruction"]).to_pylist()
    out = []
    for i, r in enumerate(t):
        ins = r["edit_instruction"].strip().lower()
        if COL.search(ins) or not OBJ.search(ins) or NONBLOCK.search(ins): continue
        mo = masks(Image.open(io.BytesIO(r["original_image"]["bytes"])))
        vis = sorted(c for c, x in mo.items() if x.sum() >= 30)
        if len(vis) < 2: continue
        me = masks(Image.open(io.BytesIO(r["edited_image"]["bytes"])))
        ch = {c: int((mo[c] ^ me[c]).sum()) for c in mo}
        top = sorted(ch, key=ch.get, reverse=True)
        moved = top[0] if ch[top[0]] >= 40 and ch[top[0]] >= 2 * max(ch[top[1]], 1) else None
        out.append(dict(i=i, id=r["id"], ins=ins, fam=family(ins), vis=vis, moved=moved, change=ch))
    return len(t), out
res = {}
for split in ["train", "validation", "test"]:
    n, out = run(split); res[split] = out
    fam = collections.Counter(o["fam"] for o in out)
    print(f"\n== {split}: {len(out)} of {n} rows ({100 * len(out) / n:.1f}%) are colour-free block instructions with >=2 block colours visible")
    print(f"   {'family':18s} {'n':>5}  moved colour readable from the goal image (red/blue/pink/unclear)")
    for f, c in fam.most_common():
        mv = collections.Counter(o["moved"] for o in out if o["fam"] == f)
        print(f"   {f:18s} {c:5d}  {mv['red']:4d} {mv['blue']:4d} {mv['pink']:4d} {mv[None]:4d}")
    if split == "train":
        print("   top phrasings:")
        for s, c in collections.Counter(o["ins"] for o in out).most_common(25): print(f"     {c:4d}  {s}")
# check the text rule on test against the CALVIN task labels
mp = {m["hf_row"]: m["task"] for m in json.load(open(f"{R}/eval_inputs/hf_calvin_mapping.json"))["matches"]}
lab = {r["i"] for r in json.load(open(f"{R}/final_mask/ambiguous_instructions.json")) if r["kind"].startswith("no colour") and len(r["vis"]) >= 2}
txt = {o["i"] for o in res["test"]}
print(f"\ntest check vs task-label rule (171 rows): both {len(lab & txt)}, text-only {len(txt - lab)}, label-only {len(lab - txt)}")
for i in sorted(txt - lab)[:8]: print("   text-only", i, mp.get(i), "|", next(o["ins"] for o in res["test"] if o["i"] == i))
for i in sorted(lab - txt)[:8]: print("   label-only", i, mp.get(i))
json.dump(res, open(f"{R}/final_mask/ambiguous_train.json", "w"))
