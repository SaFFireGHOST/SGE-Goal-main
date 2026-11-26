"""CL1-5 success split into clean and ambiguous test rows.
Ambiguous = block instruction that names no colour while >=2 block colours are visible (171 rows,
run/final_mask/ambiguous_train.json["test"]). A length-n chain instance (one row per cluster, as in
aggregate_chain_success.py) is "clean" if all its rows are clean, else "ambiguous"."""
import json, glob, math
R = "run"
METHODS = [("ground_truth", "Ground-truth goals"), ("sge_goal_union_gtmf", "Ground-truth M_f"),
           ("sge_goal_union_mfpred", "M_f predictor (ours)"), ("sge_goal_union_nnmf2", "Retrieval"),
           ("sge_goal_union_ier", "Ref (learned M_i + FLUX Step 2)"), ("sge_goal", "Released SGE-Goal")]
amb = {o["i"] for o in json.load(open(f"{R}/final_mask/ambiguous_train.json"))["test"]}
sk = json.load(open(f"{R}/eval_inputs/chain_skeletons.json"))["chain_skeletons"]
def load(m):
    d = {}
    for f in glob.glob(f"{R}/eval_{m}/per_sample_*.jsonl"):
        for l in open(f):
            r = json.loads(l); d[r["hf_row"]] = bool(r.get("success")) and not r.get("skipped")
    return d
def table(s):
    out = {}
    rows = range(1087)
    for part, sel in [("all", lambda r: True), ("clean", lambda r: r not in amb), ("ambiguous", lambda r: r in amb)]:
        x = [s.get(r, False) for r in rows if sel(r)]
        out.setdefault(part, {})[1] = (sum(x), len(x))
    for n in range(2, 6):
        A = T = Ac = Tc = 0
        for k in sk:
            c = k["clusters"]
            for i in range(len(c) - n + 1):
                pa = pt = pac = ptc = 1
                for cl in c[i:i + n]:
                    rs = cl["hf_rows"]; cr = [r for r in rs if r not in amb]
                    pa *= sum(s.get(r, False) for r in rs); pt *= len(rs)
                    pac *= sum(s.get(r, False) for r in cr); ptc *= len(cr)
                A += pa; T += pt; Ac += pac; Tc += ptc
        out["all"][n] = (A, T); out["clean"][n] = (Ac, Tc); out["ambiguous"][n] = (A - Ac, T - Tc)
    return out
res = {m: table(load(m)) for m, _ in METHODS}
lines = []
for part in ["all", "clean", "ambiguous"]:
    t0 = res[METHODS[0][0]][part]
    lines.append(f"\n{part.upper()}  (CL1 rows {t0[1][1]}; chain instances " + ", ".join(f"CL{n} {100 * t0[n][1] / res[METHODS[0][0]]['all'][n][1]:.0f}%" for n in range(2, 6)) + " of all)")
    lines.append(f"  {'method':34s}" + "".join(f"{'CL' + str(n):>8}" for n in range(1, 6)))
    for m, name in METHODS:
        lines.append(f"  {name:34s}" + "".join(f"{100 * a / b:8.2f}" for a, b in (res[m][part][n] for n in range(1, 6))))
# exact McNemar at CL1, predictor vs others, per part
def mcnemar(b, c):
    n = b + c; k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
S = {m: load(m) for m, _ in METHODS}
lines.append("\nCL1 paired, predictor vs other (predictor-only wins / other-only wins, exact McNemar p)")
for part, sel in [("clean", lambda r: r not in amb), ("ambiguous", lambda r: r in amb)]:
    for m, name in METHODS:
        if m == "sge_goal_union_mfpred": continue
        b = sum(S["sge_goal_union_mfpred"].get(r, False) and not S[m].get(r, False) for r in range(1087) if sel(r))
        c = sum(S[m].get(r, False) and not S["sge_goal_union_mfpred"].get(r, False) for r in range(1087) if sel(r))
        lines.append(f"  {part:9s} vs {name:34s} {b:4d} / {c:4d}   p={mcnemar(b, c):.2g}")
txt = "\n".join(lines); print(txt)
open(f"{R}/final_mask/split_clean_ambiguous.txt", "w").write(txt + "\n")
json.dump({m: {p: {n: list(v) for n, v in d.items()} for p, d in t.items()} for m, t in res.items()},
          open(f"{R}/final_mask/split_clean_ambiguous.json", "w"), indent=1)
