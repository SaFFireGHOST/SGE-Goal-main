#!/bin/bash
# Policy fine-tuning (§0.8), Stage 0: our pipeline's goals for the 2,965 training contexts that don't have them yet,
# made as for va_val and Stage B: learned M_i (copied by make_list.py), mfpred M_f (mfpred_pilot/best.pt, threshold
# 0.5, local), released Step 3 at seed 5000 on Modal (run/action_loss/modal_step3_goals.py, H100; Stage B made 1,500
# at 2.7 s each, ~$4.5). Cases: run/CALVIN-EVALS/pft_train/mfpred/calvin_abcd_test_data/<episode + 1>.
# Launch: setsid nohup bash run/policy_ft/build_goals.sh > run/logs/pft_goals.log 2>&1 < /dev/null &
set -u
REPO=/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main
R=$REPO/run
SUB=calvin_abcd_test_data
DIR=$R/CALVIN-EVALS/pft_train/mfpred/$SUB
VDIR=/pft_train/mfpred/$SUB
CKPT=$R/final_mask/training/mfpred_pilot/best.pt
GEN_PY=/home/sgeextn/.conda/envs/sgegen/bin/python
MODAL=/home/sgeextn/.local/bin/modal
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false PYTHONWARNINGS=ignore
MF_PATH=$R/pydeps:$R/third_party/EVF-SAM
N=$(ls $DIR | wc -l)
stage() { echo; echo "===== [$(date '+%F %T')] $1 ====="; }
wait_mem() { while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt $1 ]; do sleep 60; done; }
cd $REPO

stage "1/3 mfpred masks for $N cases (local)"
for try in $(seq 1 10); do
  [ "$(ls $DIR/*/final_edit_region_mask.png 2>/dev/null | wc -l)" -eq $N ] && break
  wait_mem 7000
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$MF_PATH $GEN_PY -u $R/final_mask/predict_mf.py \
    --checkpoint $CKPT --batch 1 --threshold 0.5 --data-dir $DIR --skip-existing > $R/logs/pft_masks.log 2>&1
  echo "[$(date '+%F %T')] masks try $try exit=$?"
  [ "$(ls $DIR/*/final_edit_region_mask.png 2>/dev/null | wc -l)" -eq $N ] || sleep 300
done
[ "$(ls $DIR/*/final_edit_region_mask.png | wc -l)" -eq $N ] || { echo "PFT_GOALS_FAILED at masks"; exit 1; }

stage "2/3 upload to Modal volume, Step 3 on H100"
$MODAL volume put -f sge-variant-a $DIR $VDIR > $R/logs/pft_modal_put.log 2>&1 || { echo "PFT_GOALS_FAILED at upload"; tail $R/logs/pft_modal_put.log; exit 1; }
AL_TIMEOUT_H=4 $MODAL run $R/action_loss/modal_step3_goals.py --cases-dir /vol$VDIR > $R/logs/pft_modal_goals.log 2>&1
echo "[$(date '+%F %T')] modal exit=$?"; tail -3 $R/logs/pft_modal_goals.log

stage "3/3 download goals"
DL=$R/policy_ft/modal_dl
mkdir -p $DL
$MODAL volume get --force sge-variant-a $VDIR $DL > $R/logs/pft_modal_get.log 2>&1
n=0
for d in $DIR/*/; do c=$(basename $d)
  [ -f $DL/$SUB/$c/edited_image.jpg ] && { cp $DL/$SUB/$c/edited_image.jpg $d/; n=$((n + 1)); }
done
echo "goals copied: $n / $N"
[ $n -eq $N ] && echo PFT_GOALS_DONE || echo PFT_GOALS_INCOMPLETE
