"""Stage 0: colour-name the colour-free block instructions of HF train / validation (plan_final_mask.md §0.5).
Rows and the moved block's colour come from run/final_mask/ambiguous_train.json (count_ambiguous_train.py: the block
colour whose pixels change most between original and goal image). Rows with no clear moved colour keep their
instruction. Writes named_{train,validation}.json ({id: named instruction}) and relabel.txt."""
import json, collections, sys
sys.path.insert(0, "run/final_mask/colour_retrain"); from named import rewrite
D = "run/final_mask/colour_retrain"
amb = json.load(open("run/final_mask/ambiguous_train.json"))
rep = []
for split in ["train", "validation"]:
    out, how = {}, collections.Counter()
    for o in amb[split]:
        if o["moved"] is None:
            how["unclear, kept"] += 1; continue
        out[o["id"]] = rewrite(o["ins"], o["moved"], o["fam"])
        how[o["fam"]] += 1
    json.dump(out, open(f"{D}/named_{split}.json", "w"), indent=0)
    rep.append(f"== {split}: {len(amb[split])} colour-free rows, {len(out)} named, {how['unclear, kept']} unclear (kept)")
    rep += [f"   {f:18s} {n}" for f, n in how.items() if f != "unclear, kept"]
    ex = collections.Counter((o["ins"], out[o["id"]].replace(o["moved"], "{c}")) for o in amb[split] if o["id"] in out)
    rep += [f"   {n:4d}  {a}  ->  {b}" for (a, b), n in ex.most_common(30 if split == "train" else 0)]
# test: moved colour (image diff) vs the oracle colour (recorded end state) on the 43 push_into_drawer rows,
# and the shared rewrite vs the rewrite used at test time (run_pid_v2_rule.sh)
orc = {int(k): v for k, v in json.load(open("run/final_mask/pid_v2_oracle_colour.json")).items()}
mv = {o["i"]: o["moved"] for o in amb["test"]}
agree = sum(mv.get(i) == c for i, c in orc.items()); unclear = sum(mv.get(i) is None for i in orc)
rep.append(f"\n== test push_into_drawer: image-diff colour = oracle colour on {agree}/{len(orc)}, unclear/absent {unclear}")
rep += [f"   differs row {i}: image {mv.get(i)} oracle {c}" for i, c in orc.items() if mv.get(i) not in (None, c)]
used = json.load(open("run/final_mask/pid_v2_rule_instructions.json"))
same = sum(rewrite(v[1], v[0], "push into drawer") == v[2] for v in used.values() if v[0])
rep.append(f"   shared rewrite reproduces the test-time named instruction on {same}/{sum(1 for v in used.values() if v[0])} rows")
open(f"{D}/relabel.txt", "w").write("\n".join(rep) + "\n"); print("\n".join(rep))
