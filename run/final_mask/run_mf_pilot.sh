#!/bin/bash
# Deterministic final-mask predictor, go/no-go pilot (plan_final_mask.md §5.1): EVF-SAM from the Step 1 checkpoint,
# M_i as SAM's mask prompt, BCE + Dice, counterfactual pairs in ~15% of items, held-out pair episodes left out.
# Validation every EVAL_EVERY updates: IoU on all 966 val rows (learned M_i), language test (96 rows), 115 held-out
# pairs x 2. Continue only if val IoU heads past ~0.45 and opposite-instruction agreement drops clearly below 0.975.
# Retries (shared GPU) resume from last.pt.
# Env overrides: NAME, EPOCHS, EVAL_EVERY, EXTRA (more trainer flags, e.g. "--no-mi"), PY.
# Launch detached: setsid nohup bash run/final_mask/run_mf_pilot.sh > run/logs/fm_mf_pilot.log 2>&1 < /dev/null &
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
R=$REPO/run
PY=${PY:-/home/sgeextn/.conda/envs/sgegen/bin/python}; [ -x "$PY" ] || PY=$(command -v python)
NAME=${NAME:-mfpred_pilot}
EPOCHS=${EPOCHS:-2}
EVAL_EVERY=${EVAL_EVERY:-500}
EXTRA=${EXTRA:-}
OUT=$R/final_mask/training/$NAME
NEED_MIB=26000
export PYTHONPATH=$R/pydeps:$R/third_party/EVF-SAM${PYTHONPATH:+:$PYTHONPATH}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false \
  PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $REPO
mkdir -p $R/logs $OUT

wait_mem() { while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt $1 ]; do sleep 60; done; }

for try in $(seq 1 10); do
  grep -q '"type": "done"' $OUT/metrics.jsonl 2>/dev/null && break
  wait_mem $NEED_MIB
  echo "[$(date '+%F %T')] try $try"
  $PY -u sge_goal/final_mask/train_mf_predictor.py --name $NAME --epochs $EPOCHS --eval-every $EVAL_EVERY \
    --eval-at-start --resume $EXTRA > $R/logs/fm_mf_train_$NAME.log 2>&1
  echo "[$(date '+%F %T')] exit=$?"
  sleep 120
done
grep -q '"type": "done"' $OUT/metrics.jsonl || { echo "MF_FAILED"; tail -30 $R/logs/fm_mf_train_$NAME.log; exit 1; }
echo "MF_DONE $(date '+%F %T')"
