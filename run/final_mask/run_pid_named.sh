#!/bin/bash
# Does naming the pushed block fix push_into_drawer (41 test rows; mfpred 2% CL1 vs ground-truth M_f 56%)?
# Instructions like "slide the object into the drawer" get the block's colour, read off the ground-truth goal
# image (an oracle: the best case for instruction enrichment). Two variants, both with the released Step 3
# (default seed, as sge_goal_union_mfpred):
#   pid_named     named instruction -> mfpred M_f and Step 3
#   pid_named_s3  mfpred's existing M_f (original instruction), named instruction -> Step 3 only
# Before rollouts edit_instruction.txt is restored to the original, so the policy's language input is unchanged
# (the named text is kept as edit_instruction_named.txt). Rows outside the 41 are skipped by eval_method.py.
# Launch detached: setsid nohup bash run/final_mask/run_pid_named.sh > run/logs/fm_pid_named.log 2>&1 < /dev/null &
set -u
REPO=/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main
R=$REPO/run
GEN_PY=/home/sgeextn/.conda/envs/sgegen/bin/python
EVAL_PY=/home/sgeextn/.conda/envs/gate0/bin/python
CK=$R/ckpts/sge-goal-checkpoints/flux1-kontext-dev/calvin
GOAL_DIR=$REPO/sge_goal/synthesis/inference/flux_kontext_bridge_calvin
CKPT=$R/final_mask/training/mfpred_pilot/best.pt
SRC=$R/CALVIN-EVALS/sge_goal_union_mfpred/calvin_abcd_test_data
IN=$R/eval_inputs
N=41
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false PYTHONWARNINGS=ignore HF_HUB_ENABLE_HF_TRANSFER=0
MF_PATH=$R/pydeps:$R/third_party/EVF-SAM
stage() { echo; echo "===== [$(date '+%F %T')] $1 ====="; }
wait_mem() { while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt $1 ]; do sleep 60; done; }
mkdir -p $R/logs
cd $REPO

stage "1/4 folders with named instructions"
$GEN_PY - <<EOF
import json, os, re, shutil
mp = json.load(open("$IN/hf_calvin_mapping.json"))["matches"]
rows = [m["hf_row"] for m in mp if m["task"] == "push_into_drawer"]
assert len(rows) == $N, len(rows)
def colour(i):  # from the ground-truth goal images (run/final_mask/mask_examples/push_into_drawer/which_block.png)
    if 82 <= i <= 97: return "red"
    if i == 202 or 769 <= i <= 785: return "blue"
    if 787 <= i <= 805: return "pink"
    return None  # 23, 26, 28: no block visibly moves in the ground-truth goal; kept as is
pat = re.compile(r"\b(the|an|a) (object|block)\b")
log = {}
for v in ["pid_named", "pid_named_s3"]:
    for i in rows:
        src, dst = f"$SRC/{i + 1}", f"$R/CALVIN-EVALS/{v}/calvin_abcd_test_data/{i + 1}"
        os.makedirs(dst, exist_ok=True)
        for f in ["original_image.png", "initial_edit_region_mask.jpg", "edit_instruction.txt"]:
            if not os.path.exists(f"{dst}/{f}"): shutil.copy2(f"{src}/{f}", f"{dst}/edit_instruction_orig.txt" if f == "edit_instruction.txt" else dst)
        if v == "pid_named_s3" and not os.path.exists(f"{dst}/final_edit_region_mask.png"):
            shutil.copy2(f"{src}/final_edit_region_mask.png", dst)
        orig = open(f"{dst}/edit_instruction_orig.txt").read().strip()
        c = colour(i)
        named = orig if c is None else (pat.sub(f"the {c} block", orig, count=1) if pat.search(orig) else f"push the {c} block into the drawer")
        open(f"{dst}/edit_instruction_named.txt", "w").write(named)
        if not os.path.exists(f"{dst}/edited_image.jpg"):  # Step 2/3 read edit_instruction.txt
            open(f"{dst}/edit_instruction.txt", "w").write(named)
        log[i] = [orig, named]
json.dump(log, open("$R/final_mask/pid_named_instructions.json", "w"), indent=1)
for i in rows[:3] + rows[3:41:6]: print(i, log[i])
EOF
[ $? -eq 0 ] || { echo PID_FAILED at folders; exit 1; }

stage "2/4 mfpred masks from named instructions (pid_named)"
D1=$R/CALVIN-EVALS/pid_named/calvin_abcd_test_data
for try in $(seq 1 10); do
  [ "$(ls $D1/*/final_edit_region_mask.png 2>/dev/null | wc -l)" -eq $N ] && break
  wait_mem 12000
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$MF_PATH $GEN_PY -u $R/final_mask/predict_mf.py \
    --checkpoint $CKPT --batch 1 --data-dir $D1 --skip-existing > $R/logs/fm_pid_named_masks.log 2>&1
  tail -1 $R/logs/fm_pid_named_masks.log
  [ "$(ls $D1/*/final_edit_region_mask.png 2>/dev/null | wc -l)" -eq $N ] || sleep 300
done
[ "$(ls $D1/*/final_edit_region_mask.png | wc -l)" -eq $N ] || { echo "PID_FAILED at masks"; exit 1; }

stage "3/4 Step 3 (released, default seed) for both variants, then restore the policy's instruction"
for v in pid_named pid_named_s3; do
  D=$R/CALVIN-EVALS/$v/calvin_abcd_test_data
  for try in 1 2 3 4 5; do
    [ "$(ls $D/*/edited_image.jpg 2>/dev/null | wc -l)" -eq $N ] && break
    wait_mem 25000
    (cd $GOAL_DIR && $GEN_PY local_flux_kontext_inference.py --data-dir $D --checkpoint-dir $CK/step3_goal_image \
      --skip-existing --low-vram) > $R/logs/fm_${v}_goal.log 2>&1 || sleep 120
  done
  [ "$(ls $D/*/edited_image.jpg | wc -l)" -eq $N ] || { echo "PID_FAILED at Step 3 $v"; tail -20 $R/logs/fm_${v}_goal.log; exit 1; }
  for d in $D/*/; do cp $d/edit_instruction_orig.txt $d/edit_instruction.txt; done
  echo "$v goals: $N, instructions restored"
done

stage "4/4 rollouts (2 variants x 4 row groups)"
source $R/eval_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd $R/gr_mg_ws
RANGES="23:98 202:203 769:786 787:806"
for try in $(seq 1 10); do
  pids=()
  for v in pid_named pid_named_s3; do
    OUT=$R/eval_$v; mkdir -p $OUT/logs
    for rg in $RANGES; do
      s=${rg%:*}; e=${rg#*:}
      [ -f $OUT/shard_done_${s}_${e}.json ] && continue
      wait_mem 3500
      $EVAL_PY evaluate/eval_method.py --dataset_path $IN/task_D_D --ckpt_dir $IN/ckpts/gr_mg --epoch 47 \
        --config_path policy/config/train.json --mapping_json $IN/hf_calvin_mapping.json \
        --output_dir $OUT --row_start $s --row_end $e --ep_len 360 --method_name $v \
        --conditioning both --method_dir $R/CALVIN-EVALS/$v > $OUT/logs/shard_${s}_${e}_try$try.log 2>&1 &
      pids+=($!)
      sleep 60
    done
  done
  [ ${#pids[@]} -eq 0 ] && break
  for p in "${pids[@]}"; do wait $p; done
  echo "[$(date '+%F %T')] rollout try $try done"
done
cd $REPO
$GEN_PY - <<EOF
import json, glob
def load(m):
    d = {}
    for f in glob.glob(f"$R/eval_{m}/per_sample_*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            if not r.get("skipped"): d[r["hf_row"]] = r["success"]
    return d
rows = sorted(int(k) for k in json.load(open("$R/final_mask/pid_named_instructions.json")))
named = [i for i in rows if not (23 <= i <= 28)]
res = {m: load(m) for m in ["pid_named", "pid_named_s3", "sge_goal_union_mfpred", "sge_goal_union_gtmf", "sge_goal_union_ier"]}
out = {}
for name, sel in [("all_41", rows), ("named_38", named)]:
    out[name] = {m: [sum(d[i] for i in sel if i in d), sum(i in d for i in sel)] for m, d in res.items()}
json.dump(out, open("$R/final_mask/pid_named_summary.json", "w"), indent=1)
print(json.dumps(out, indent=1))
EOF
echo PID_DONE
