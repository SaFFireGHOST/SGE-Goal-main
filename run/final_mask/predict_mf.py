"""
Final masks from the deterministic predictor (sge_goal/final_mask/train_mf_predictor.py).

  --data-dir DIR      CALVIN-EVALS-style cases (original_image, edit_instruction.txt, initial_edit_region_mask = learned
                      M_i): writes final_edit_region_mask.png (binary, RGB 0/255) next to them, as predict_onestep.py.
  --heldout-out JSON  IoU on the 710 HF validation rows not used to select Step 2 checkpoints (score_step2_ckpts.py's
                      split), learned M_i, paired with the released Step 2's per-row IoU from --ref (bootstrap 95% CI).
                      Note: this predictor's checkpoint was selected on all 966 validation rows, these 710 included.

    PYTHONPATH=run/pydeps:run/third_party/EVF-SAM python run/final_mask/predict_mf.py --data-dir ... [--heldout-out ...]
"""

import argparse
import glob
import io
import json
import os
import random
import sys

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from transformers import AutoTokenizer

RUN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(RUN), "sge_goal", "final_mask"))
from train_mf_predictor import FinalMaskModel, iou, predict  # noqa: E402


def find(case, stem):
    for ext in (".png", ".jpg", ".jpeg"):
        if os.path.exists(os.path.join(case, stem + ext)):
            return os.path.join(case, stem + ext)
    raise FileNotFoundError(f"{case}/{stem}.*")


def rgb(img):
    return torch.from_numpy(np.asarray(img.convert("RGB")).copy()).permute(2, 0, 1)


def binmask(img, size):
    img = img.convert("L")
    if img.size != size:
        img = img.resize(size, Image.NEAREST)
    return torch.from_numpy((np.asarray(img) > 127).astype(np.float32))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=os.path.join(RUN, "final_mask", "training", "mfpred_pilot", "best.pt"))
    p.add_argument("--data-dir", default=None)
    p.add_argument("--heldout-out", default=None)
    p.add_argument("--ref", default=os.path.join(RUN, "final_mask", "ioudpo_val", "heldout_iou.json"),
                   help="JSON with per_row.released from score_step2_ckpts.py (same 710 rows, same order).")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--max-heldout", type=int, default=None, help="Smoke tests: first N held-out rows, no reference.")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu")
    a = ck["args"]
    tokenizer = AutoTokenizer.from_pretrained(a["evf_version"], padding_side="right", use_fast=False)
    model = FinalMaskModel.from_pretrained(a["evf_version"], a["evf_root"], use_mi=not a["no_mi"], mi_scale=a["mi_scale"])
    model.load_trainable_state_dict(ck["trainable"])
    model.configure_trainable()  # same dtypes as in training (bf16 image encoder)
    model.to(args.device).eval()
    print(f"loaded {args.checkpoint} (step {ck['step']}), threshold {args.threshold}", flush=True)

    if args.heldout_out:
        t = pq.read_table(sorted(glob.glob(f"{RUN}/calvin/hf_dataset/data/validation-*.parquet")),
                          columns=["id", "original_image", "final_edit_region_mask", "edit_instruction"]).to_pylist()
        used = set(random.Random(1).sample(range(len(t)), 256))
        rows = [t[i] for i in range(len(t)) if i not in used][:args.max_heldout]
        pred = pq.read_table(f"{RUN}/calvin/hf_dataset/pred_ier/validation.parquet").to_pydict()
        pred = dict(zip(pred["id"], pred["pred_initial_mask"]))
        cases, gts = [], []
        for r in rows:
            img = Image.open(io.BytesIO(r["original_image"]["bytes"]))
            cases.append((rgb(img), binmask(Image.open(io.BytesIO(pred[r["id"]])), img.size), r["edit_instruction"].strip()))
            gts.append(binmask(Image.open(io.BytesIO(r["final_edit_region_mask"]["bytes"])), img.size))
        probs = predict(model, tokenizer, cases, args.device, args.batch)
        ours = [iou(pr.float() > args.threshold, g > 0.5) for pr, g in zip(probs, gts)]
        out = {"n": len(rows), "checkpoint": args.checkpoint, "threshold": args.threshold,
               "iou": {"mfpred": float(np.mean(ours))}, "per_row": {"mfpred": ours}}
        if args.ref and os.path.exists(args.ref) and args.max_heldout is None:
            ref = json.load(open(args.ref))["per_row"]["released"]
            assert len(ref) == len(ours), "reference per-row IoU is for a different row set"
            d = np.array(ours) - np.array(ref)
            rng = np.random.default_rng(0)
            boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
            out["iou"]["released"] = float(np.mean(ref))
            out["mfpred_minus_released"] = {"diff": float(d.mean()),
                                            "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
        with open(args.heldout_out, "w") as f:
            json.dump(out, f)
        print(json.dumps({k: v for k, v in out.items() if k != "per_row"}), flush=True)

    if args.data_dir:
        cases_dirs = sorted(d for d in glob.glob(os.path.join(args.data_dir, "*")) if os.path.isdir(d))
        todo = [d for d in cases_dirs if not (args.skip_existing and os.path.exists(f"{d}/final_edit_region_mask.png"))]
        cases = []
        for d in todo:
            img = Image.open(find(d, "original_image"))
            instr = open(os.path.join(d, "edit_instruction.txt")).read().strip()
            cases.append((rgb(img), binmask(Image.open(find(d, "initial_edit_region_mask")), img.size), instr))
        probs = predict(model, tokenizer, cases, args.device, args.batch)
        area = []
        for d, pr in zip(todo, probs):
            m = pr.float().numpy() > args.threshold
            area.append(m.mean())
            Image.fromarray((m * 255).astype(np.uint8)).convert("RGB").save(f"{d}/final_edit_region_mask.png")
        print(f"wrote {len(todo)} masks in {args.data_dir} (of {len(cases_dirs)} cases), mean area "
              f"{np.mean(area) if area else float('nan'):.3f}", flush=True)


if __name__ == "__main__":
    main()
