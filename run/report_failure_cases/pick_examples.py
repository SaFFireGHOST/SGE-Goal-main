"""Step 1: categories, per-task tables, candidate examples (one per action cluster and task, seed 0) and their strips."""
import json, collections, random, sys
sys.path.insert(0, "/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main/run/report_failure_cases")
from data import *
rows, succ, meta = results()
clus = {}
for c in json.load(open(f"{R}/eval_v2/cl5_diag/cl5_clusters.json")):
    for i in c["rows"]: clus[i] = c["cluster"]
amb = {o["i"] for o in json.load(open(f"{R}/final_mask/ambiguous_train.json"))["test"]}
CATS = {
    "A_gtmf_only": lambda i: succ["gtmf"][i] and not succ["ours"][i],
    "B_both_fail": lambda i: not succ["gtmf"][i] and not succ["ours"][i],
    "C_ours_only": lambda i: succ["ours"][i] and not succ["gtmf"][i],
    "D_ours_not_flux": lambda i: succ["ours"][i] and not succ["flux"][i],
    "E_flux_not_ours": lambda i: succ["flux"][i] and not succ["ours"][i],
}
stats = {"n": len(rows), "rate": {k: 100 * sum(v.values()) / len(rows) for k, v in succ.items()}, "cats": {}}
for name, f in CATS.items():
    sel = [i for i in rows if f(i)]
    tasks = collections.Counter(meta[i]["task"] for i in sel)
    stats["cats"][name] = dict(n=len(sel), real_ok=sum(succ["real"][i] for i in sel), amb=sum(i in amb for i in sel),
                               push_rows=sum(i in PUSH for i in sel), tasks=tasks.most_common(),
                               n_actions=len({clus.get(i, f"r{i}") for i in sel}))
    rng = random.Random(0); pool = sel[:]; rng.shuffle(pool)
    seen_t, seen_c, pick = set(), set(), []
    for i in pool:
        t, c = meta[i]["task"], clus.get(i, f"r{i}")
        if t in seen_t or c in seen_c: continue
        seen_t.add(t); seen_c.add(c); pick.append(i)
        if len(pick) == 10: break
    stats["cats"][name]["candidates"] = pick
    print(name, len(sel), "real ok", stats["cats"][name]["real_ok"], "amb", stats["cats"][name]["amb"], "actions", stats["cats"][name]["n_actions"])
    print("   ", tasks.most_common(8))
# per-task success table
pt = collections.defaultdict(lambda: collections.Counter())
for i in rows:
    t = meta[i]["task"]; pt[t]["n"] += 1
    for k in succ: pt[t][k] += succ[k][i]
stats["per_task"] = {t: dict(c) for t, c in pt.items()}
stats["clean_amb"] = {k: {"clean": 100 * sum(succ[k][i] for i in rows if i not in amb) / sum(i not in amb for i in rows),
                          "amb": 100 * sum(succ[k][i] for i in amb) / len(amb)} for k in succ}
os.makedirs(f"{OUT}/strips", exist_ok=True)
header(f"{OUT}/strips/header.png")
info = {}
for name, c in stats["cats"].items():
    for i in c["candidates"]:
        if i not in info: info[i] = strip(i, succ, f"{OUT}/strips/row{i}.png") | meta[i] | {"ours_instr": PUSH[i][2] if i in PUSH else meta[i]["instr"], "amb": i in amb}
stats["examples"] = info
json.dump(stats, open(f"{OUT}/stats.json", "w"), indent=1)
