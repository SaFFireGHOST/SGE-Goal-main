#!/bin/bash
# Stage 2 of the colour retrain (plan_final_mask.md §0.5): the M_f predictor with the pilot's recipe (2 epochs, seed 0,
# init evf_union/best.pt, eval every 500), except that colour-free block instructions are colour-named with p 0.5
# (train_named.py). Output run/final_mask/training/mfpred_colour/. Retries (shared GPU) resume from last.pt.
# Launch detached: setsid nohup bash run/final_mask/colour_retrain/run_mf_colour.sh > run/logs/fm_mf_colour.log 2>&1 < /dev/null &
set -u
REPO=/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main
R=$REPO/run
PY=/home/sgeextn/.conda/envs/sgegen/bin/python
NAME=${NAME:-mfpred_colour}
P_NAMED=${P_NAMED:-0.5}
OUT=$R/final_mask/training/$NAME
NEED_MIB=26000
export PYTHONPATH=$R/pydeps:$R/third_party/EVF-SAM
export CUDA_VISIBLE_DEVICES=0 HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false PYTHONWARNINGS=ignore \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $REPO
mkdir -p $R/logs $OUT
wait_mem() { while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt $1 ]; do sleep 60; done; }
for try in $(seq 1 10); do
  grep -q '"type": "done"' $OUT/metrics.jsonl 2>/dev/null && break
  wait_mem $NEED_MIB
  echo "[$(date '+%F %T')] try $try"
  $PY -u $R/final_mask/colour_retrain/train_named.py --p-named $P_NAMED --name $NAME --epochs 2 --eval-every 500 \
    --eval-at-start --resume >> $R/logs/fm_mf_train_$NAME.log 2>&1
  echo "[$(date '+%F %T')] exit=$?"
  sleep 120
done
grep -q '"type": "done"' $OUT/metrics.jsonl || { echo "MF_COLOUR_FAILED"; tail -30 $R/logs/fm_mf_train_$NAME.log; exit 1; }
echo "MF_COLOUR_DONE $(date '+%F %T')"
