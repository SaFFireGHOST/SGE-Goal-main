"""Probability maps of the M_f predictor (mfpred_pilot/best.pt) for the 966 HF validation rows (learned M_i from
pred_ier/validation.parquet) and the 1087 test cases (CALVIN-EVALS/sge_goal_union_mfpred). Saves fp16 maps to
run/final_mask/far_mask/probs_{val,test}.npz (local only, not committed), with GT M_f for validation."""
import glob, io, os, sys
import numpy as np, pyarrow.parquet as pq, torch
from PIL import Image
from transformers import AutoTokenizer
sys.path.insert(0, "run/final_mask"); sys.path.insert(0, "sge_goal/final_mask")
from predict_mf import rgb, binmask, find
from train_mf_predictor import FinalMaskModel, predict
R = "run"; OUT = f"{R}/final_mask/far_mask"
ck = torch.load(f"{R}/final_mask/training/mfpred_pilot/best.pt", map_location="cpu"); a = ck["args"]
tok = AutoTokenizer.from_pretrained(a["evf_version"], padding_side="right", use_fast=False)
model = FinalMaskModel.from_pretrained(a["evf_version"], a["evf_root"], use_mi=not a["no_mi"], mi_scale=a["mi_scale"])
model.load_trainable_state_dict(ck["trainable"]); model.configure_trainable(); model.to("cuda").eval()
t = pq.read_table(sorted(glob.glob(f"{R}/calvin/hf_dataset/data/validation-*.parquet")),
                  columns=["id", "original_image", "final_edit_region_mask", "edit_instruction"]).to_pylist()
pred = pq.read_table(f"{R}/calvin/hf_dataset/pred_ier/validation.parquet").to_pydict(); pred = dict(zip(pred["id"], pred["pred_initial_mask"]))
cases, gts, mis = [], [], []
for r in t:
    img = Image.open(io.BytesIO(r["original_image"]["bytes"]))
    mi = binmask(Image.open(io.BytesIO(pred[r["id"]])), img.size)
    cases.append((rgb(img), mi, r["edit_instruction"].strip())); mis.append(mi.numpy().astype(bool))
    gts.append(binmask(Image.open(io.BytesIO(r["final_edit_region_mask"]["bytes"])), img.size).numpy().astype(bool))
P = torch.stack(predict(model, tok, cases, "cuda", 8)).numpy()
np.savez_compressed(f"{OUT}/probs_val.npz", prob=P, gt=np.stack(gts), mi=np.stack(mis), ids=np.array([r["id"] for r in t]),
                    instr=np.array([c[2] for c in cases]))
print("val", P.shape, flush=True)
D = f"{R}/CALVIN-EVALS/sge_goal_union_mfpred/calvin_abcd_test_data"
cases, mis = [], []
for i in range(1, 1088):
    d = f"{D}/{i}"; img = Image.open(find(d, "original_image")); mi = binmask(Image.open(find(d, "initial_edit_region_mask")), img.size)
    cases.append((rgb(img), mi, open(f"{d}/edit_instruction.txt").read().strip())); mis.append(mi.numpy().astype(bool))
P = torch.stack(predict(model, tok, cases, "cuda", 8)).numpy()
np.savez_compressed(f"{OUT}/probs_test.npz", prob=P, mi=np.stack(mis))
print("test", P.shape, flush=True)
