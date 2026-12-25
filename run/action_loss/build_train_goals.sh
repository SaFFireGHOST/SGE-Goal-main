#!/bin/bash
# Stage B (plan_final_mask.md §0.7), data: our pipeline's goals for the cue head's training contexts, made exactly
# as for va_val (run/final_mask/run_mf_val.sh): learned M_i (copied by make_train_list.py), mfpred M_f
# (training/mfpred_pilot/best.pt, threshold 0.5), released Step 3 at seed 5000.
# Cases: run/CALVIN-EVALS/al_train/mfpred/calvin_abcd_test_data/<episode + 1>. Resumable (--skip-existing).
# Launch detached: setsid nohup bash run/action_loss/build_train_goals.sh > run/logs/al_train_goals.log 2>&1 < /dev/null &
set -u
REPO=/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main
R=$REPO/run
SUB=calvin_abcd_test_data
DIR=$R/CALVIN-EVALS/al_train/mfpred/$SUB
CKPT=$R/final_mask/training/mfpred_pilot/best.pt
GEN_PY=/home/sgeextn/.conda/envs/sgegen/bin/python
CK=$R/ckpts/sge-goal-checkpoints/flux1-kontext-dev/calvin
GOAL_DIR=$REPO/sge_goal/synthesis/inference/flux_kontext_bridge_calvin
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false PYTHONWARNINGS=ignore HF_HUB_ENABLE_HF_TRANSFER=0
MF_PATH=$R/pydeps:$R/third_party/EVF-SAM
N=$(ls $DIR | wc -l)
stage() { echo; echo "===== [$(date '+%F %T')] $1 ====="; }
wait_mem() { while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt $1 ]; do sleep 60; done; }
mkdir -p $R/logs
cd $REPO

stage "1/2 mfpred masks for $N cases"
for try in $(seq 1 10); do
  [ "$(ls $DIR/*/final_edit_region_mask.png 2>/dev/null | wc -l)" -eq $N ] && break
  wait_mem 7000
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$MF_PATH $GEN_PY -u $R/final_mask/predict_mf.py \
    --checkpoint $CKPT --batch 1 --threshold 0.5 --data-dir $DIR --skip-existing > $R/logs/al_train_masks.log 2>&1
  echo "[$(date '+%F %T')] masks try $try exit=$?"
  [ "$(ls $DIR/*/final_edit_region_mask.png 2>/dev/null | wc -l)" -eq $N ] || sleep 300
done
echo "masks: $(ls $DIR/*/final_edit_region_mask.png | wc -l)/$N"
[ "$(ls $DIR/*/final_edit_region_mask.png | wc -l)" -eq $N ] || { echo "AL_GOALS_FAILED at masks"; exit 1; }

stage "2/2 Step 3 (released, seed 5000)"
for try in $(seq 1 8); do
  [ "$(ls $DIR/*/edited_image.jpg 2>/dev/null | wc -l)" -eq $N ] && break
  wait_mem 25000
  (cd $GOAL_DIR && $GEN_PY local_flux_kontext_inference.py --data-dir $DIR --checkpoint-dir $CK/step3_goal_image \
    --seed 5000 --skip-existing --low-vram) >> $R/logs/al_train_goal_step3.log 2>&1 || sleep 120
  echo "[$(date '+%F %T')] step3 try $try: $(ls $DIR/*/edited_image.jpg 2>/dev/null | wc -l)/$N"
done
[ "$(ls $DIR/*/edited_image.jpg | wc -l)" -eq $N ] || { echo "AL_GOALS_FAILED at Step 3"; tail -20 $R/logs/al_train_goal_step3.log; exit 1; }
echo AL_GOALS_DONE
