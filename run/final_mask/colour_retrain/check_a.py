"""Check A of the colour retrain (plan_final_mask.md §0.5): mask IoU only, no Step 3. Pilot vs mfpred_colour, threshold 0.5.
  val_all       966 HF validation rows, learned M_i, original instructions (the trainer's metric)
  val_amb_*     the 122 colour-named validation rows: original vs named instruction
  test_all/clean/amb   1087 CALVIN test rows, learned M_i (sge_goal_union_mfpred folders), original instructions;
                amb = the 171 colour-free rows of ambiguous_train.json["test"]
  test_push_*   the 43 push_into_drawer rows (v2): original vs the rule's named instruction (pid_v2_rule_instructions.json)
Pass if: colour val_all >= 0.52; colour val_amb_named > max(pilot val_amb_orig, pilot val_amb_named);
colour test_push_named > pilot test_push_named. Paired bootstrap 95% CIs on colour - pilot.
Writes check_a.json / check_a.txt and prints CHECK_A_PASS or CHECK_A_FAIL."""
import glob, io, json, os, sys
import numpy as np, pyarrow.parquet as pq, torch
from PIL import Image
from transformers import AutoTokenizer
REPO = "/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main"; R = f"{REPO}/run"; D = f"{R}/final_mask/colour_retrain"
sys.path.insert(0, f"{REPO}/sge_goal/final_mask")
from train_mf_predictor import FinalMaskModel, iou, predict  # noqa: E402
CKPTS = {"pilot": f"{R}/final_mask/training/mfpred_pilot/best.pt", "colour": f"{R}/final_mask/training/mfpred_colour/best.pt"}


def rgb(img): return torch.from_numpy(np.asarray(img.convert("RGB")).copy()).permute(2, 0, 1)


def binmask(img, size):
    img = img.convert("L")
    if img.size != size: img = img.resize(size, Image.NEAREST)
    return torch.from_numpy((np.asarray(img) > 127).astype(np.float32))


# ---- cases: name -> (list of (img, mi, instr), list of gt)
cases = {}
v = pq.read_table(sorted(glob.glob(f"{R}/calvin/hf_dataset/data/validation-*.parquet")),
                  columns=["id", "original_image", "final_edit_region_mask", "edit_instruction"]).to_pylist()
pred = pq.read_table(f"{R}/calvin/hf_dataset/pred_ier/validation.parquet").to_pydict(); pred = dict(zip(pred["id"], pred["pred_initial_mask"]))
named_val = json.load(open(f"{D}/named_validation.json"))
vc, vg, ao, an, ag = [], [], [], [], []
for r in v:
    img = Image.open(io.BytesIO(r["original_image"]["bytes"])); x, mi = rgb(img), binmask(Image.open(io.BytesIO(pred[r["id"]])), img.size)
    g = binmask(Image.open(io.BytesIO(r["final_edit_region_mask"]["bytes"])), img.size)
    vc.append((x, mi, r["edit_instruction"].strip())); vg.append(g)
    if r["id"] in named_val:
        ao.append((x, mi, r["edit_instruction"].strip())); an.append((x, mi, named_val[r["id"]])); ag.append(g)
cases["val_all"], cases["val_amb_orig"], cases["val_amb_named"] = (vc, vg), (ao, ag), (an, ag)

te = pq.read_table(sorted(glob.glob(f"{R}/calvin/hf_dataset/data/test-*.parquet")), columns=["final_edit_region_mask"]).to_pylist()
SRC = f"{R}/CALVIN-EVALS/sge_goal_union_mfpred/calvin_abcd_test_data"
amb = {o["i"] for o in json.load(open(f"{R}/final_mask/ambiguous_train.json"))["test"]}
push = {int(k): v for k, v in json.load(open(f"{R}/final_mask/pid_v2_rule_instructions.json")).items()}
tc, tg, rows = [], [], []
for i in range(len(te)):
    d = f"{SRC}/{i + 1}"
    img = Image.open(f"{d}/original_image.png")
    tc.append((rgb(img), binmask(Image.open(f"{d}/initial_edit_region_mask.jpg"), img.size), open(f"{d}/edit_instruction.txt").read().strip()))
    tg.append(binmask(Image.open(io.BytesIO(te[i]["final_edit_region_mask"]["bytes"])), img.size)); rows.append(i)
cases["test_all"] = (tc, tg)
cases["test_clean"] = ([tc[i] for i in rows if i not in amb], [tg[i] for i in rows if i not in amb])
cases["test_amb"] = ([tc[i] for i in rows if i in amb], [tg[i] for i in rows if i in amb])
P = sorted(push)
assert all(tc[i][2] == push[i][1] for i in P), "test folder instruction != pid_v2_rule original"
cases["test_push_orig"] = ([tc[i] for i in P], [tg[i] for i in P])
cases["test_push_named"] = ([(tc[i][0], tc[i][1], push[i][2]) for i in P], [tg[i] for i in P])

SMOKE = os.environ.get("CHECK_A_SMOKE")
if SMOKE:  # pipeline test: pilot twice, 6 cases per set, outputs to the scratch names
    CKPTS["colour"] = CKPTS["pilot"]; cases = {k: (c[:6], g[:6]) for k, (c, g) in cases.items()}
    D = f"{R}/_smoke_v2"

# ---- predict
per = {}
for name, ck_path in CKPTS.items():
    ck = torch.load(ck_path, map_location="cpu"); a = ck["args"]
    tok = AutoTokenizer.from_pretrained(a["evf_version"], padding_side="right", use_fast=False)
    model = FinalMaskModel.from_pretrained(a["evf_version"], a["evf_root"], use_mi=not a["no_mi"], mi_scale=a["mi_scale"])
    model.load_trainable_state_dict(ck["trainable"]); model.configure_trainable(); model.to("cuda").eval()
    print(f"{name}: {ck_path} step {ck['step']}", flush=True)
    per[name] = {}
    for k, (cs, gs) in cases.items():
        probs = predict(model, tok, cs, "cuda", 4)
        per[name][k] = [iou(p.float() > 0.5, g > 0.5) for p, g in zip(probs, gs)]
        print(f"  {k:16s} n={len(gs):4d} IoU {np.mean(per[name][k]):.4f}", flush=True)
    del model; torch.cuda.empty_cache()

# ---- report
rng = np.random.default_rng(0)
res, lines = {}, ["Check A: mask IoU at threshold 0.5 (pilot vs mfpred_colour), paired bootstrap 95% CI on colour - pilot", ""]
lines.append(f"{'set':16s} {'n':>5} {'pilot':>7} {'colour':>7} {'diff':>7}  95% CI")
for k in cases:
    p_, c_ = np.array(per["pilot"][k]), np.array(per["colour"][k]); d = c_ - p_
    b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
    res[k] = dict(n=len(d), pilot=float(p_.mean()), colour=float(c_.mean()), diff=float(d.mean()),
                  ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])
    lines.append(f"{k:16s} {len(d):5d} {p_.mean():7.4f} {c_.mean():7.4f} {d.mean():+7.4f}  [{res[k]['ci95'][0]:+.4f}, {res[k]['ci95'][1]:+.4f}]")
gates = {
    "val_all >= 0.52": res["val_all"]["colour"] >= 0.52,
    "val_amb_named beats pilot (orig and named)": res["val_amb_named"]["colour"] > max(res["val_amb_orig"]["pilot"], res["val_amb_named"]["pilot"]),
    "test_push_named beats pilot": res["test_push_named"]["colour"] > res["test_push_named"]["pilot"],
}
lines += ["", "gates:"] + [f"  {'PASS' if ok else 'FAIL'}  {g}" for g, ok in gates.items()]
ok = all(gates.values()); lines.append("CHECK_A_PASS" if ok else "CHECK_A_FAIL")
json.dump({"summary": res, "gates": gates, "pass": ok, "per_row": per}, open(f"{D}/check_a.json", "w"))
open(f"{D}/check_a.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
