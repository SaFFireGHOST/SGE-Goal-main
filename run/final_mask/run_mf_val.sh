#!/bin/bash
# Deterministic final-mask predictor (training/mfpred_pilot/best.pt) vs the released Step 2:
#   1. IoU on the 710 HF validation tuples score_step2_ckpts.py uses, paired with the released Step 2
#   2. success on the 300 va_val contexts x 2 start states, compared with Ref (64.2)
# Shared with Ref (run/variant_a/run_val_eval.sh): learned M_i, released Step 3, Step 3 seed 5000, start states.
# Only M_f differs. Every stage skips finished work, so rerunning resumes.
# Env overrides: NAME (variant / folder name), CKPT, THRESHOLD.
# Launch detached: setsid nohup bash run/final_mask/run_mf_val.sh > run/logs/fm_mf_val.log 2>&1 < /dev/null &
set -u
REPO=/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main
R=$REPO/run
V=$R/CALVIN-EVALS/va_val
SUB=calvin_abcd_test_data
NAME=${NAME:-mfpred}
CKPT=${CKPT:-$R/final_mask/training/mfpred_pilot/best.pt}
THRESHOLD=${THRESHOLD:-0.5}
DIR=$V/$NAME/$SUB
P=$R/variant_a/val
W=$R/final_mask/${NAME}_val
OUT=$W/rollouts
GEN_PY=/home/sgeextn/.conda/envs/sgegen/bin/python
EVAL_PY=/home/sgeextn/.conda/envs/gate0/bin/python
CK=$R/ckpts/sge-goal-checkpoints/flux1-kontext-dev/calvin
GOAL_DIR=$REPO/sge_goal/synthesis/inference/flux_kontext_bridge_calvin
N_SHARDS=8
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false PYTHONWARNINGS=ignore HF_HUB_ENABLE_HF_TRANSFER=0
MF_PATH=$R/pydeps:$R/third_party/EVF-SAM

stage() { echo; echo "===== [$(date '+%F %T')] $1 ====="; }
wait_mem() { while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt $1 ]; do sleep 60; done; }
run() {
  local name=$1; shift
  "$@" > $R/logs/$name.log 2>&1
  local rc=$?
  echo "$name exit=$rc"
  if [ $rc -ne 0 ]; then echo "MF_VAL_FAILED at $name"; tail -20 $R/logs/$name.log; exit $rc; fi
}
mkdir -p $R/logs $OUT/logs $W
cd $REPO

stage "1/5 held-out validation IoU (710 rows): $NAME vs released Step 2"
JSON=$W/heldout_iou.json
# Batch 1 keeps the SAM ViT-H global-attention peak at ~1 GB; the GPU is shared, so OOM crashes are retried.
for try in $(seq 1 10); do
  [ -f $JSON ] && break
  wait_mem 12000
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$MF_PATH $GEN_PY -u $R/final_mask/predict_mf.py \
    --checkpoint $CKPT --batch 1 --threshold $THRESHOLD --heldout-out $JSON > $R/logs/fm_${NAME}_heldout.log 2>&1
  echo "[$(date '+%F %T')] heldout try $try exit=$?"
  [ -f $JSON ] || sleep 300
done
[ -f $JSON ] || { echo "MF_VAL_FAILED at heldout"; tail -20 $R/logs/fm_${NAME}_heldout.log; exit 1; }
$GEN_PY -c "import json; d=json.load(open('$JSON')); print(d['iou'], d.get('mfpred_minus_released'))"

stage "2/5 $NAME masks for va_val (threshold $THRESHOLD)"
for case in $(ls $V/base/$SUB); do
  mkdir -p $DIR/$case
  for f in original_image.png edit_instruction.txt initial_edit_region_mask.jpg; do
    cp -n $V/base/$SUB/$case/$f $DIR/$case/
  done
done
for try in $(seq 1 10); do
  [ "$(ls $DIR/*/final_edit_region_mask.png 2>/dev/null | wc -l)" -eq 300 ] && break
  wait_mem 12000
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$MF_PATH $GEN_PY -u $R/final_mask/predict_mf.py \
    --checkpoint $CKPT --batch 1 --threshold $THRESHOLD --data-dir $DIR --skip-existing > $R/logs/fm_${NAME}_masks.log 2>&1
  echo "[$(date '+%F %T')] masks try $try exit=$?"
  tail -1 $R/logs/fm_${NAME}_masks.log
  [ "$(ls $DIR/*/final_edit_region_mask.png 2>/dev/null | wc -l)" -eq 300 ] || sleep 300
done
[ "$(ls $DIR/*/final_edit_region_mask.png | wc -l)" -eq 300 ] || { echo "MF_VAL_FAILED at masks"; exit 1; }

stage "3/5 Step 3 (released, seed 5000)"
for try in 1 2 3 4 5; do
  [ "$(ls $DIR/*/edited_image.jpg 2>/dev/null | wc -l)" -eq 300 ] && break
  wait_mem 25000
  (cd $GOAL_DIR && $GEN_PY local_flux_kontext_inference.py --data-dir $DIR --checkpoint-dir $CK/step3_goal_image \
    --seed 5000 --skip-existing --low-vram) > $R/logs/fm_${NAME}_goal.log 2>&1 || sleep 120
done
echo "goals: $(ls $DIR/*/edited_image.jpg | wc -l)"
[ "$(ls $DIR/*/edited_image.jpg | wc -l)" -eq 300 ] || { echo "MF_VAL_FAILED at Step 3"; tail -20 $R/logs/fm_${NAME}_goal.log; exit 1; }

stage "4/5 rollouts (${N_SHARDS} shards)"
source $R/eval_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd $R/gr_mg_ws
# Each shard peaks at ~2.5 GB. Shards start one at a time once 3.5 GB is free (the GPU is shared), and a shard that
# crashes (e.g. OOM at load when another user's job grabs memory) is relaunched; it appends only missing records.
for try in $(seq 1 10); do
  pids=()
  for ((i=0;i<N_SHARDS;i++)); do
    [ -f $OUT/shard_done_s$i.json ] && continue
    wait_mem 3500
    $EVAL_PY $R/variant_a/eval_contexts.py --dataset_path $R/eval_inputs/task_D_D --ckpt_dir $R/eval_inputs/ckpts/gr_mg \
      --epoch 47 --config_path policy/config/train.json --method_dir $V --variants $NAME \
      --episodes_file $P/eps_shard$i.txt --tag s$i --num_perturb 2 --perturb_std 0.02 --output_dir $OUT \
      > $OUT/logs/shard_s${i}_try$try.log 2>&1 &
    pids+=($!)
    sleep 90  # let it finish loading before the next memory check
  done
  [ ${#pids[@]} -eq 0 ] && break
  for p in "${pids[@]}"; do wait $p; done
  echo "[$(date '+%F %T')] rollout try $try: $(ls $OUT/shard_done_s*.json 2>/dev/null | wc -l)/$N_SHARDS shards done"
done
fail=0
[ "$(ls $OUT/shard_done_s*.json 2>/dev/null | wc -l)" -eq $N_SHARDS ] || fail=1
n=$(cat $OUT/per_sample_*.jsonl | wc -l)
echo "rollouts=$n (expected 600) shard_fail=$fail"
if [ $fail -ne 0 ]; then echo "MF_VAL_FAILED at rollouts"; exit 1; fi

stage "5/5 paired comparison with Ref"
cd $REPO
$GEN_PY $R/final_mask/analyze_onestep_val.py --variant $NAME --dir $W
echo MF_VAL_DONE
