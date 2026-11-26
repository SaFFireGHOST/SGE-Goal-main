"""Rebuild the HF-test -> CALVIN-D-validation mapping against EVERY frame (v2).

The 1,087 HF test rows are steps that the SGE-Goal pipeline cut from CALVIN-D validation's 4 recordings
(HF episode_E = recording E of ep_start_end_ids.npy; atomic ids in time order). The old mapping
(build_hf_calvin_mapping.py) only compared against the start/end frames of the 1,011 language windows,
across all recordings, so no row matched exactly (run/final_mask/test_provenance.txt).

Here, per row:
  1. start frame s = the frame of the row's own recording closest to the HF original image, and
     end frame e = the frame in (s, s + MAX_LEN] closest to the HF edited image (score d_s + d_e,
     RMSE on 64x64 area-downsampled images; HF images resized 208 -> 200 bicubic first, as eval does);
  2. final d_start / d_end are recomputed at full 200x200 (same metric as the old mapping);
  3. scored task = the CALVIN task of the instruction's template in new_playtable.yaml (what the policy is
     told and the goal shows); the language windows overlapping [s, e] are recorded as a cross-check.
Outputs run/eval_inputs/hf_calvin_mapping_v2.json (old schema + extra fields) and a summary on stdout.
"""
import glob, io, json, re, sys, collections
import numpy as np, torch, yaml, pyarrow.parquet as pq
from PIL import Image
sys.path.insert(0, "run/pydeps_h5")
import h5py

R = "run"; D = f"{R}/calvin/d_val"; H5 = f"{D}/h5_task_D_D/validation/validation_0000000.h5"
MAX_LEN = 150
dev = "cuda" if torch.cuda.is_available() else "cpu"

F = np.load(f"{D}/frames64.npy"); ids = np.load(f"{D}/frame_ids.npy")
rec = np.load(f"{D}/all_scale_D/scale_100/validation/ep_start_end_ids.npy")
A = np.load(f"{D}/all_scale_D/scale_100/validation/lang_BERT/auto_lang_ann.npy", allow_pickle=True).item()
win = [(int(s), int(e)) for s, e in A["info"]["indx"]]; wtask = list(A["language"]["task"]); wann = list(A["language"]["ann"])
y = yaml.safe_load(open("/home/sgeextn/calvin/calvin_models/conf/annotations/new_playtable.yaml"))
ph = {}
for t, L in y.items():
    if isinstance(L, list):
        for s_ in L: ph.setdefault(s_.strip().lower(), []).append(t)
old = {m["hf_row"]: m for m in json.load(open(f"{R}/eval_inputs/hf_calvin_mapping.json"))["matches"]}

te = pq.read_table(sorted(glob.glob(f"{R}/calvin/hf_dataset/data/test-*.parquet")),
                   columns=["id", "original_image", "edited_image", "edit_instruction"]).to_pylist()
def hf200(b): return Image.open(io.BytesIO(b)).convert("RGB").resize((200, 200), Image.BICUBIC)
def small(img): return np.asarray(img.resize((64, 64), Image.BOX), np.float32)
pos = {int(f): i for i, f in enumerate(ids)}
h5 = h5py.File(H5, "r")
def full(f): return h5[f"episode_{f:07d}"]["rgb_static"][()].astype(np.float32)
def rmse(a, b): return float(np.sqrt(((np.asarray(a, np.float32) - b) ** 2).mean()))

out = []
by_rec = collections.defaultdict(list)
for i, r in enumerate(te):
    E, a = (int(x) for x in re.match(r"episode_(\d+)_atomic_(\d+)", r["id"]).groups())
    by_rec[E].append((i, a))
for E, rows in sorted(by_rec.items()):
    lo, hi = (int(x) for x in rec[E]); sl = slice(pos[lo], pos[hi] + 1); fr = ids[sl]
    X = torch.tensor(F[sl], dtype=torch.float16, device=dev).flatten(1)  # (n,12288)
    x2 = (X.float() ** 2).sum(1)
    for i, a in rows:
        r = te[i]; o200, e200 = hf200(r["original_image"]["bytes"]), hf200(r["edited_image"]["bytes"])
        q = torch.tensor(np.stack([small(o200), small(e200)]), device=dev).flatten(1)
        d = (x2[None] - 2 * (q @ X.float().T) + (q ** 2).sum(1, keepdim=True)).clamp_min(0).div(q.shape[1]).sqrt()  # (2,n)
        ds, de = d[0], d[1]
        # best end within (s, s+MAX_LEN]: sliding min of de shifted
        pad = torch.full((MAX_LEN,), float("inf"), device=dev)
        dep = torch.cat([de[1:], pad])
        win_min = dep.unfold(0, MAX_LEN, 1)[: len(de)]  # (n, MAX_LEN): de[s+1 .. s+MAX_LEN]
        m, k = win_min.min(1)
        score = ds + m
        s_i = int(score.argmin()); e_i = s_i + 1 + int(k[s_i])
        s_f, e_f = int(fr[s_i]), int(fr[e_i])
        s_only = int(fr[int(ds.argmin())])
        ins = r["edit_instruction"].strip().lower(); itask = ph.get(ins, [])
        ov = [j for j, (ws, we) in enumerate(win) if lo <= ws <= hi and min(we, e_f) - max(ws, s_f) > 0]
        ovt = sorted({wtask[j] for j in ov})
        best_w = max(ov, key=lambda j: min(win[j][1], e_f) - max(win[j][0], s_f), default=-1)
        task = itask[0] if itask else (wtask[best_w] if best_w >= 0 else old[i]["task"])
        out.append(dict(hf_row=i, hf_id=r["id"], hf_instruction=r["edit_instruction"], recording=E, atomic=a,
                        calvin_seg_idx=best_w, start_frame=s_f, end_frame=e_f, task=task,
                        calvin_ann=wann[best_w] if best_w >= 0 else "", instruction_task=itask,
                        window_tasks=ovt, task_in_windows=task in ovt, match_method="allframes_nn",
                        d_start=rmse(o200, full(s_f)), d_end=rmse(e200, full(e_f)),
                        d_start64=float(ds[s_i]), d_end64=float(de[e_i]), start_only_frame=s_only,
                        old_start_frame=old[i]["start_frame"], old_task=old[i]["task"],
                        old_d_start=old[i]["d_start"], old_d_end=old[i]["d_end"]))
    print(f"recording {E}: {len(rows)} rows done", flush=True)
out.sort(key=lambda m: m["hf_row"])
json.dump({"split": "validation", "source": "iambestfeed/Calvin-D h5_task_D_D/validation (all frames)",
           "method": __doc__, "num_hf_rows": len(out), "matches": out},
          open(f"{R}/eval_inputs/hf_calvin_mapping_v2.json", "w"), indent=1)

# ---- summary
ds_ = np.array([m["d_start"] for m in out]); de_ = np.array([m["d_end"] for m in out])
ods = np.array([m["old_d_start"] for m in out]); ode = np.array([m["old_d_end"] for m in out])
q = lambda v: f"median {np.median(v):.1f}  p90 {np.quantile(v, .9):.1f}  <3 {np.mean(v < 3) * 100:.0f}%  <5 {np.mean(v < 5) * 100:.0f}%  <10 {np.mean(v < 10) * 100:.0f}%"
print(f"\nd_start new: {q(ds_)}\n        old: {q(ods)}\nd_end   new: {q(de_)}\n        old: {q(ode)}")
L = np.array([m["end_frame"] - m["start_frame"] for m in out]); print(f"step length (frames): median {np.median(L):.0f}  p10 {np.quantile(L, .1):.0f}  p90 {np.quantile(L, .9):.0f}")
for E in sorted(by_rec):
    s = [m["start_frame"] for m in sorted((m for m in out if m["recording"] == E), key=lambda m: m["atomic"])]
    print(f"recording {E}: time order kept for {sum(s[j] <= s[j + 1] for j in range(len(s) - 1))}/{len(s) - 1} consecutive atomics")
print(f"start frame changed vs old: {sum(m['start_frame'] != m['old_start_frame'] for m in out)}/{len(out)}")
print(f"instruction task found in yaml: {sum(bool(m['instruction_task']) for m in out)}/{len(out)}")
print(f"instruction task matches an overlapping CALVIN window: {sum(m['task_in_windows'] for m in out)}/{len(out)}  (old mapping task == instruction task: {sum(m['old_task'] in m['instruction_task'] for m in out)})")
print(f"task changed vs old: {sum(m['task'] != m['old_task'] for m in out)}/{len(out)}")
