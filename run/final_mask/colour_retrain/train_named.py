"""Stage 2 trainer (plan_final_mask.md §0.5): sge_goal/final_mask/train_mf_predictor.py unchanged, except that each
time an ordinary training row with a colour-named version (named_train.json) is drawn, it gets the named instruction
with probability --p-named, else the original. Counterfactual-pair items and validation keep the original
instructions. The coin uses its own per-worker RNG, so the trainer's other random draws are not shifted.
Usage: python train_named.py [--named PATH] [--p-named P] <train_mf_predictor.py arguments>"""
import json, os, random, sys
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "sge_goal", "final_mask"))
import train_mf_predictor as T  # noqa: E402

named_path, p_named, rest = os.path.join(HERE, "named_train.json"), 0.5, []
argv = sys.argv[1:]
while argv:
    a = argv.pop(0)
    if a == "--named": named_path = argv.pop(0)
    elif a == "--p-named": p_named = float(argv.pop(0))
    else: rest.append(a)
sys.argv = [sys.argv[0]] + rest
NAMED = json.load(open(named_path))
_rng = {}
_orig = T.TrainItems.__getitem__


def getitem(self, key):
    items = _orig(self, key)
    if key[0] == "row":
        i = self.d["ids"][key[1]]
        if i in NAMED:
            pid = os.getpid()
            if pid not in _rng: _rng[pid] = random.Random(torch.initial_seed() + 7919)
            if _rng[pid].random() < p_named:
                items[0]["instruction"] = NAMED[i]
                items[0]["named"] = True
    return items


T.TrainItems.__getitem__ = getitem
_collate = T.collate
T.collate = lambda groups: _collate(groups) | {"n_named": sum(it.get("named", False) for g in groups for it in g)}

if __name__ == "__main__":
    args = T.parse_args()
    out = os.path.join(args.out_dir, args.name); os.makedirs(out, exist_ok=True)
    json.dump({"named": named_path, "p_named": p_named, "n_named_ids": len(NAMED)}, open(os.path.join(out, "named_args.json"), "w"))
    print(f"colour naming: {len(NAMED)} ids from {named_path}, p_named {p_named}", flush=True)
    T.main()
