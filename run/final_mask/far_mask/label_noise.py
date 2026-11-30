"""Training-label check: how much of each ground-truth M_f covers pixels that do not change between the start and goal
images (|edited - original| < 20 on all channels at 208 px), and how much changing area M_f misses. 3,000 random HF
train rows, by task. Static-but-labelled parts (e.g. handles that never move) teach the predictor that thin parts are
optional. Writes label_noise.json."""
import glob, io, json, random, collections, numpy as np, pyarrow.parquet as pq, yaml
from PIL import Image
from scipy.ndimage import binary_opening
y = yaml.safe_load(open("/home/sgeextn/calvin/calvin_models/conf/annotations/new_playtable.yaml"))
ph = {s.strip().lower(): t for t, L in y.items() if isinstance(L, list) for s in L}
files = sorted(glob.glob("run/calvin/hf_dataset/data/train-*.parquet"))
rows = []
for f in files:
    rows += pq.read_table(f, columns=["original_image", "edited_image", "final_edit_region_mask", "edit_instruction"]).to_pylist()
random.seed(0); rows = random.sample(rows, 3000)
im = lambda b, mode="RGB": np.asarray(Image.open(io.BytesIO(b["bytes"])).convert(mode).resize((208, 208)), np.int16)
by = collections.defaultdict(list)
for r in rows:
    o, e = im(r["original_image"]), im(r["edited_image"]); g = im(r["final_edit_region_mask"], "L") > 127
    ch = (np.abs(o - e).max(-1) >= 20); ch = binary_opening(ch, np.ones((3, 3), bool))
    t = ph.get(r["edit_instruction"].strip().lower(), "?")
    by[t].append((g.mean(), (g & ~ch).sum() / max(g.sum(), 1), (ch & ~g).sum() / max(ch.sum(), 1)))
out = {}
print(f"{'task':26s} {'n':>4} {'M_f area':>8} {'static in M_f':>13} {'change outside M_f':>18}")
allv = [v for vs in by.values() for v in vs]
for t, vs in sorted(by.items(), key=lambda kv: -np.mean([v[1] for v in kv[1]])):
    a = np.array(vs).mean(0); out[t] = dict(n=len(vs), area=a[0], static_frac=a[1], missed_change=a[2])
    print(f"{t:26s} {len(vs):4d} {a[0]:8.3f} {a[1]:13.2f} {a[2]:18.2f}")
a = np.array(allv).mean(0); print(f"{'ALL':26s} {len(allv):4d} {a[0]:8.3f} {a[1]:13.2f} {a[2]:18.2f}")
json.dump(out, open("run/final_mask/far_mask/label_noise.json", "w"), indent=1, default=float)
