#!/bin/bash
# One fixed colour per push_into_drawer test row (v2 mapping), for comparing colour rules: every visible block of
# every row gets a rollout once, so any rule's score is a lookup. Usage (env): V=<method folder> CHOICES=<json {row: colour}>
#   setsid nohup env V=pid_v2_c_blue CHOICES=run/final_mask/colour_rule/choices_blue.json bash run/final_mask/run_pid_v2_colour.sh > run/logs/pid_v2_c_blue.log 2>&1 < /dev/null &
# Named instruction -> mfpred M_f and released Step 3 (default seed); the policy keeps the original instruction.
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
V=${V:?}
CHOICES=$REPO/${CHOICES:?}
D=$R/CALVIN-EVALS/$V/calvin_abcd_test_data
N=$($GEN_PY -c "import json; print(len(json.load(open('$CHOICES'))))")
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false PYTHONWARNINGS=ignore HF_HUB_ENABLE_HF_TRANSFER=0
MF_PATH=$R/pydeps:$R/third_party/EVF-SAM
stage() { echo; echo "===== [$(date '+%F %T')] $1 ====="; }
wait_mem() { while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt $1 ]; do sleep 60; done; }
mkdir -p $R/logs
cd $REPO

stage "1/4 folders with rule-coloured instructions"
$GEN_PY - <<EOF
import json, os, re, shutil, numpy as np
mp = json.load(open("$IN/hf_calvin_mapping_v2.json"))["matches"]
ch = {int(k): v for k, v in json.load(open("$CHOICES")).items()}
rows = [m for m in mp if m["hf_row"] in ch]
assert len(rows) == $N, len(rows)
pat = re.compile(r"\b(the|an|a) (object|block)\b")
log = {}
for m in rows:
    i = m["hf_row"]; c = ch[i]
    src, dst = f"$SRC/{i + 1}", f"$D/{i + 1}"
    os.makedirs(dst, exist_ok=True)
    for f in ["original_image.png", "initial_edit_region_mask.jpg"]:
        if not os.path.exists(f"{dst}/{f}"): shutil.copy2(f"{src}/{f}", dst)
    if not os.path.exists(f"{dst}/edit_instruction_orig.txt"): shutil.copy2(f"{src}/edit_instruction.txt", f"{dst}/edit_instruction_orig.txt")
    orig = open(f"{dst}/edit_instruction_orig.txt").read().strip()
    if c is None:  # rule picked nothing: original instruction, reuse mfpred's mask and goal
        named = orig
        for f in ["final_edit_region_mask.png", "edited_image.jpg"]:
            if not os.path.exists(f"{dst}/{f}"): shutil.copy2(f"{src}/{f}", dst)
    else:
        named = pat.sub(f"the {c} block", orig, count=1) if pat.search(orig) else f"push the {c} block into the drawer"
    open(f"{dst}/edit_instruction_named.txt", "w").write(named)
    if not os.path.exists(f"{dst}/edited_image.jpg"): open(f"{dst}/edit_instruction.txt", "w").write(named)
    log[i] = [c, orig, named]
json.dump(log, open("$R/final_mask/colour_rule/${V}_instructions.json", "w"), indent=1)
for i in list(log)[::6]: print(i, log[i])
EOF
[ $? -eq 0 ] || { echo PID_FAILED at folders; exit 1; }

stage "2/4 mfpred masks from named instructions"
for try in $(seq 1 10); do
  [ "$(ls $D/*/final_edit_region_mask.png 2>/dev/null | wc -l)" -eq $N ] && break
  wait_mem 12000
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$MF_PATH $GEN_PY -u $R/final_mask/predict_mf.py \
    --checkpoint $CKPT --batch 1 --data-dir $D --skip-existing > $R/logs/${V}_masks.log 2>&1
  tail -1 $R/logs/${V}_masks.log
  [ "$(ls $D/*/final_edit_region_mask.png 2>/dev/null | wc -l)" -eq $N ] || sleep 300
done
[ "$(ls $D/*/final_edit_region_mask.png | wc -l)" -eq $N ] || { echo "PID_FAILED at masks"; exit 1; }

stage "3/4 Step 3 (released, default seed), then restore the policy's instruction"
for try in 1 2 3 4 5; do
  [ "$(ls $D/*/edited_image.jpg 2>/dev/null | wc -l)" -eq $N ] && break
  wait_mem 25000
  (cd $GOAL_DIR && $GEN_PY local_flux_kontext_inference.py --data-dir $D --checkpoint-dir $CK/step3_goal_image \
    --skip-existing --low-vram) > $R/logs/${V}_goal.log 2>&1 || sleep 120
done
[ "$(ls $D/*/edited_image.jpg | wc -l)" -eq $N ] || { echo "PID_FAILED at Step 3"; tail -20 $R/logs/${V}_goal.log; exit 1; }
for d in $D/*/; do cp $d/edit_instruction_orig.txt $d/edit_instruction.txt; done
echo "goals: $N, instructions restored"

stage "4/4 rollouts on the v2 mapping"
source $R/eval_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd $R/gr_mg_ws
OUT=$R/eval_v2/$V; mkdir -p $OUT/logs
RANGES="194:195 634:648 648:661 769:787 787:806"
for try in 1 2 3; do
  pids=()
  for rg in $RANGES; do
    s=${rg%:*}; e=${rg#*:}
    [ -f $OUT/shard_done_${s}_${e}.json ] && continue
    wait_mem 4000
    $EVAL_PY evaluate/eval_method.py --dataset_path $IN/task_D_D_v2 --ckpt_dir $IN/ckpts/gr_mg --epoch 47 \
      --config_path policy/config/train.json --mapping_json $IN/hf_calvin_mapping_v2.json \
      --output_dir $OUT --row_start $s --row_end $e --ep_len 360 --method_name $V \
      --conditioning both --method_dir $R/CALVIN-EVALS/$V > $OUT/logs/shard_${s}_${e}_try$try.log 2>&1 &
    pids+=($!)
    sleep 60
  done
  [ ${#pids[@]} -eq 0 ] && break
  for p in "${pids[@]}"; do wait $p; done
  echo "[$(date '+%F %T')] rollout try $try done"
done
echo PID_DONE
