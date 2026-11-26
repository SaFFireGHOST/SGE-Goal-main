"""Chain skeletons for the v2 mapping. Same definition as downstream/.../build_chains.py (successor = the
nearest cluster starting 1..200 frames after a cluster ends), except that a cluster only merges steps of
the SAME task (overlap > 50% of the step). v2 steps are dense (median 37 frames apart, 64 long), so the
original task-blind merge fused consecutive different actions (27 mixed-task clusters)."""
import json, sys
from pathlib import Path
sys.path.insert(0, "downstream/calvin/gr_mg/evaluate")
from build_chains import _build_chains, _summarize_cluster
M = json.load(open("run/eval_inputs/hf_calvin_mapping_v2.json"))["matches"]
segs = {}
for m in M:
    s = segs.setdefault(m["calvin_seg_idx"], dict(seg_idx=m["calvin_seg_idx"], start=m["start_frame"], end=m["end_frame"], task=m["task"], hf_rows=[]))
    s["hf_rows"].append(m["hf_row"])
clusters = []
for seg in sorted(segs.values(), key=lambda s: s["start"]):
    for c in clusters:
        if c[0]["task"] != seg["task"]: continue
        ov = min(seg["end"], max(x["end"] for x in c)) - max(seg["start"], min(x["start"] for x in c))
        if ov > (seg["end"] - seg["start"]) * 0.5: c.append(seg); break
    else: clusters.append([seg])
clusters.sort(key=lambda c: min(x["start"] for x in c))
chains = _build_chains(clusters, 200)
out = {"max_gap": 200, "num_clusters": len(clusters), "chain_skeletons": [
    {"chain_id": i, "length": len(ch), "clusters": [_summarize_cluster(k, clusters[k]) for k in ch]} for i, ch in enumerate(chains)]}
json.dump(out, open("run/eval_inputs/chain_skeletons_v2.json", "w"), indent=2)
import collections
print(f"clusters {len(clusters)}, skeletons {len(chains)}, lengths {dict(sorted(collections.Counter(map(len, chains)).items()))}")
print("sub-chains", {n: sum(max(0, len(c) - n + 1) for c in chains) for n in range(2, 6)})
cov = {r for ch in out["chain_skeletons"] for c in ch["clusters"] for r in c["hf_rows"]}; print(f"rows in some chain: {len(cov)}/{len(M)}")
