"""Policy fine-tuning (plan_final_mask.md §0.8): the d_train contexts the policy is fine-tuned on.

Same pool and order as run/action_loss/make_train_list.py (train split, not va_val, no near-duplicates of HF train
images, has a learned M_i in va_dense/cond; task-stratified permutation, seed 0), but all of the pool, so the first
1,500 are the contexts that already have goals (CALVIN-EVALS/al_train/mfpred). The other contexts get case folders
in CALVIN-EVALS/pft_train/mfpred/<episode + 1> (start image, instruction, learned M_i) for M_f + Step 3.
Writes run/policy_ft/train_list.json: {"episodes": [...], "have_goals": first 1500, "new": rest}.
"""
import glob
import json
import os
import random
import shutil
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.dirname(HERE)
SUB = "calvin_abcd_test_data"
SRC = f"{RUN}/CALVIN-EVALS/va_dense/cond/{SUB}"
DST = f"{RUN}/CALVIN-EVALS/pft_train/mfpred/{SUB}"

split = json.load(open(f"{RUN}/calvin/d_train/splits.json"))
va = set(json.load(open(f"{RUN}/variant_a/val/contexts.json")))
nn = np.load(f"{RUN}/action_loss/stage_b/leak_nn.npz")
dup = {int(e) for e, d in zip(nn["episode"], nn["hf_train"]) if d < 1.0}
task = dict(zip(*pq.read_table(sorted(glob.glob(f"{RUN}/calvin/d_train/contexts_part*.parquet")),
                               columns=["episode_index", "task"]).to_pydict().values()))
pool = [e for e in split["train"] if e not in va and e not in dup and os.path.isdir(f"{SRC}/{e + 1}")]
by = defaultdict(list)
for e in pool:
    by[task[e]].append(e)
rng = random.Random(0)
for v in by.values():
    rng.shuffle(v)
keyed = [(i / len(v), rng.random(), e) for v in by.values() for i, e in enumerate(v)]
order = [e for _, _, e in sorted(keyed)]
old = json.load(open(f"{RUN}/action_loss/stage_b/train_list.json"))["episodes"]
assert order[:len(old)] == old, "order differs from the Stage B list"
have = [e for e in old if os.path.exists(f"{RUN}/CALVIN-EVALS/al_train/mfpred/{SUB}/{e + 1}/edited_image.jpg")]
assert len(have) == len(old), (len(have), len(old))
new = order[len(old):]
for e in new:
    d = f"{DST}/{e + 1}"
    os.makedirs(d, exist_ok=True)
    for f in ("original_image.png", "edit_instruction.txt", "initial_edit_region_mask.jpg"):
        if not os.path.exists(f"{d}/{f}"):
            shutil.copy(f"{SRC}/{e + 1}/{f}", f"{d}/{f}")
json.dump({"episodes": order, "have_goals": old, "new": new, "va_val": sorted(va),
           "tasks": {t: len(v) for t, v in sorted(by.items())}}, open(f"{HERE}/train_list.json", "w"), indent=1)
print(f"pool {len(order)}: {len(old)} with goals, {len(new)} new case folders in {DST}; {len(by)} tasks")
