"""Stage B (plan_final_mask.md §0.7): the d_train contexts the cue head trains on.

Task-stratified sample of N contexts from the d_train *train* split (never va_val), dropping contexts whose start
image is a near-duplicate of an HF train image (leak_check.py, nearest 32x32 mean |diff| < 1.0), since our goal
models trained on those. Order is a fixed random permutation (seed 0), so the first 500 are a valid subset for the
learning curve. Sets up CALVIN-EVALS case folders run/CALVIN-EVALS/al_train/mfpred/<episode + 1> with the start
image, instruction and learned M_i copied from run/CALVIN-EVALS/va_dense/cond.
Writes run/action_loss/stage_b/train_list.json.
"""
import argparse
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
DST = f"{RUN}/CALVIN-EVALS/al_train/mfpred/{SUB}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1500)
    p.add_argument("--dup-thresh", type=float, default=1.0)
    a = p.parse_args()
    split = json.load(open(f"{RUN}/calvin/d_train/splits.json"))
    va = set(json.load(open(f"{RUN}/variant_a/val/contexts.json")))
    nn = np.load(f"{HERE}/stage_b/leak_nn.npz")
    dup = {int(e) for e, d in zip(nn["episode"], nn["hf_train"]) if d < a.dup_thresh}
    task = dict(zip(*pq.read_table(sorted(glob.glob(f"{RUN}/calvin/d_train/contexts_part*.parquet")),
                                   columns=["episode_index", "task"]).to_pydict().values()))
    pool = [e for e in split["train"] if e not in va and e not in dup and os.path.isdir(f"{SRC}/{e + 1}")]
    by = defaultdict(list)
    for e in pool:
        by[task[e]].append(e)
    rng = random.Random(0)
    for v in by.values():
        rng.shuffle(v)
    # round-robin over tasks in proportion to their size: interleave each task's list by fractional position
    keyed = [(i / len(v), rng.random(), e) for v in by.values() for i, e in enumerate(v)]
    order = [e for _, _, e in sorted(keyed)][:a.n]
    for e in order:
        d = f"{DST}/{e + 1}"
        os.makedirs(d, exist_ok=True)
        for f in ("original_image.png", "edit_instruction.txt", "initial_edit_region_mask.jpg"):
            if not os.path.exists(f"{d}/{f}"):
                shutil.copy(f"{SRC}/{e + 1}/{f}", f"{d}/{f}")
    json.dump({"episodes": order, "n_pool": len(pool), "n_dup_dropped": len(dup & set(split["train"])),
               "tasks": {t: sum(task[e] == t for e in order) for t in sorted(by)}},
              open(f"{HERE}/stage_b/train_list.json", "w"), indent=1)
    print(f"pool {len(pool)} (dropped {len(dup & set(split['train']))} near-duplicates), chose {len(order)} "
          f"over {len(by)} tasks; first 500 cover {len({task[e] for e in order[:500]})} tasks")


if __name__ == "__main__":
    main()
