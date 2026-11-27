"""CL5 gap diagnosis on the v2 mapping: which chain clusters make ground-truth M_f (and ours) fall below ground-truth goals.
CL-n in aggregate_chain_success.py is a size-weighted mean over length-n sliding windows of chain skeletons of the
PRODUCT of per-cluster success counts, i.e. it depends only on per-cluster CL1 rates. Here, per cluster: rates for each
method, how many 5-windows contain it (weight), and the CL5 gain from giving that one cluster the ground-truth-goal rate.
Writes run/eval_v2/cl5_diag/cl5_clusters.json and prints a report.
"""
import json, glob, collections, sys
R = "run"
S = json.load(open(f"{R}/eval_inputs/chain_skeletons_v2.json"))["chain_skeletons"]
mp = {m["hf_row"]: m for m in json.load(open(f"{R}/eval_inputs/hf_calvin_mapping_v2.json"))["matches"]}
amb = set(json.load(open(f"{R}/final_mask/split_clean_ambiguous.json")).get("ambiguous", []))
def load(m):
    d = {}
    for f in glob.glob(f"{R}/eval_v2/{m}/per_sample_*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            if not r.get("skipped"): d[r["hf_row"]] = int(r["success"])
    return d
M = {"gt": "ground_truth", "gtmf": "sge_goal_union_gtmf", "ours": "sge_goal_union_mfpred", "ref": "sge_goal_union_ier"}
res = {k: load(v) for k, v in M.items()}
cl = {}
for sk in S:
    for c in sk["clusters"]: cl[c["cluster_idx"]] = c
def cln(n, rate_override=None, meth="gtmf"):
    num = den = 0
    for sk in S:
        cs = sk["clusters"]
        for i in range(len(cs) - n + 1):
            ps = pt = 1
            for c in cs[i:i + n]:
                rows = c["hf_rows"]; s = sum(res[meth][r] for r in rows)
                if rate_override and c["cluster_idx"] in rate_override: s = rate_override[c["cluster_idx"]]
                ps *= s; pt *= len(rows)
            num += ps; den += pt
    return 100 * num / den
w5 = collections.Counter()
for sk in S:
    cs = sk["clusters"]
    for i in range(len(cs) - 4):
        for c in cs[i:i + 5]: w5[c["cluster_idx"]] += 1
base = {m: cln(5, meth=m) for m in M}
print("CL5:", {m: round(v, 2) for m, v in base.items()})
print(f"chains: {len(S)}, lengths {sorted(sk['length'] for sk in S)}; clusters in chains: {len(cl)}, "
      f"rows in chains: {sum(len(c['hf_rows']) for c in cl.values())}/1087")
out = []
for ci, c in cl.items():
    rows = c["hf_rows"]; n = len(rows)
    rate = {m: sum(res[m][r] for r in rows) / n for m in M}
    gain = {m: cln(5, {ci: sum(res["gt"][r] for r in rows)}, meth=m) - base[m] for m in ["gtmf", "ours"]}
    out.append(dict(cluster=ci, task=c["task"], n=n, w5=w5[ci], rate=rate, cl5_gain_if_gt=gain,
                    amb=sum(r in amb for r in rows), rows=rows,
                    instr=sorted({mp[r]["hf_instruction"] for r in rows})[:3]))
json.dump(out, open(f"{R}/eval_v2/cl5_diag/cl5_clusters.json", "w"), indent=1)
for m in ["gtmf", "ours"]:
    print(f"\n== {m}: clusters where it is below ground-truth goals, by CL5 gain from fixing that cluster alone ==")
    worse = sorted([o for o in out if o["rate"][m] < o["rate"]["gt"]], key=lambda o: -o["cl5_gain_if_gt"][m])
    tot = sum(o["cl5_gain_if_gt"][m] for o in worse)
    print(f"{len(worse)} clusters below GT; sum of single-cluster gains {tot:.2f} (CL5 gap {base['gt'] - base[m]:.2f})")
    print(f"{'cl':>3} {'task':28s} {'n':>3} {'w5':>3} {'GT':>5} {m:>5} {'ours' if m!='ours' else 'gtmf':>5} {'ref':>5} {'gain':>5} amb")
    for o in worse[:20]:
        other = "ours" if m != "ours" else "gtmf"
        print(f"{o['cluster']:3d} {o['task']:28s} {o['n']:3d} {o['w5']:3d} {o['rate']['gt']:5.2f} {o['rate'][m]:5.2f} "
              f"{o['rate'][other]:5.2f} {o['rate']['ref']:5.2f} {o['cl5_gain_if_gt'][m]:5.2f} {o['amb']}")
    bt = collections.defaultdict(lambda: [0, 0.0, 0])
    for o in worse:
        b = bt[o["task"]]; b[0] += 1; b[1] += o["cl5_gain_if_gt"][m]; b[2] += round((o["rate"]["gt"] - o["rate"][m]) * o["n"])
    print("by task (clusters, CL5 gain, rows lost):")
    for t, (k, g, rl) in sorted(bt.items(), key=lambda x: -x[1][1]): print(f"   {t:28s} {k:2d} {g:5.2f} {rl:3d}")

# ---- joint fixes and CL5 noise
import random
def fixed(meth, ids):
    return cln(5, {i: sum(res["gt"][r] for r in cl[i]["hf_rows"]) for i in ids}, meth=meth)
print("\n== joint fixes (give these clusters the ground-truth-goal rate) ==")
for meth, ids in [("gtmf", [21]), ("gtmf", [21, 26]), ("gtmf", [21, 26, 7, 38]), ("ours", [21]), ("ours", [21, 6])]:
    print(f"   {meth} fix {ids}: CL5 {base[meth]:.2f} -> {fixed(meth, ids):.2f}  (GT {base['gt']:.2f})")
print("\n== CL5 noise: bootstrap rows within each cluster (1000 draws), 95% interval ==")
random.seed(0); orig = {k: dict(v) for k, v in res.items()}
for meth in ["gt", "gtmf", "ours"]:
    vals = []
    for _ in range(1000):
        boot = {}
        for c in cl.values():
            rs = c["hf_rows"]
            for r, s in zip(rs, random.choices(rs, k=len(rs))): boot[r] = orig[meth][s]
        res[meth] = boot; vals.append(cln(5, meth=meth))
    res[meth] = orig[meth]; vals.sort()
    print(f"   {meth:5s} CL5 {base[meth]:.2f}  [{vals[25]:.2f}, {vals[974]:.2f}]")
print("\n== how much one row moves CL5: flip one success to failure in cluster 21 ==")
r0 = next(r for r in cl[21]["hf_rows"] if res["gt"][r]); res["gt"][r0] = 0
print(f"   ground-truth goals: CL5 {base['gt']:.2f} -> {cln(5, meth='gt'):.2f}"); res["gt"][r0] = 1

# ---- sensitivity: skeletons share tails, so identical windows are counted several times. CL-n over UNIQUE windows.
def cln_unique(n, meth):
    wins = {tuple(c["cluster_idx"] for c in sk["clusters"][i:i + n]) for sk in S for i in range(len(sk["clusters"]) - n + 1)}
    num = den = 0
    for w in wins:
        ps = pt = 1
        for ci in w:
            rows = cl[ci]["hf_rows"]; ps *= sum(res[meth][r] for r in rows); pt *= len(rows)
        num += ps; den += pt
    return 100 * num / den, len(wins)
print("\n== CL-n, all windows (as reported) vs unique windows ==")
print("   n   " + "  ".join(f"{m:>15s}" for m in M) + "   windows all/unique")
for n in range(2, 6):
    allw = sum(max(0, len(sk["clusters"]) - n + 1) for sk in S)
    u = {m: cln_unique(n, m) for m in M}
    print(f"   {n}   " + "  ".join(f"{cln(n, meth=m):6.2f} / {u[m][0]:6.2f}" for m in M) + f"   {allw}/{u['gt'][1]}")
