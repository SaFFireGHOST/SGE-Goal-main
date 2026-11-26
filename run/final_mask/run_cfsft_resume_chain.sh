#!/bin/bash
# Resume the two weighted-supervised overfit runs stopped at update 600 on the other server (downloaded from
# SaFFire/sge-goal final-mask-followup/training/), one after the other (each needs ~27 GB; two do not fit on one A6000),
# then sample masks of both (sample_cf_pairs.py). A crash (shared GPU, OOM) is retried with --resume from the last state.
#   cfsft_w100_lr5e4: --sft-cf --diff-weight 100, lr 5e-4, 1000 updates
#   cfsft_w0_s1000:   --sft-cf --diff-weight 0 (unweighted control), lr 2e-4, 1000 updates
# Launch detached: setsid nohup bash run/final_mask/run_cfsft_resume_chain.sh > run/logs/fm_cfsft_resume_chain.log 2>&1 < /dev/null &
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd $REPO
PY=${PY:-/home/sgeextn/.conda/envs/sgegen/bin/python}
OUT=run/final_mask/training
wait_mem() { while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt 30500 ]; do sleep 60; done; }

train() {  # name lr diff_weight
  local n=$1 lr=$2 dw=$3
  for try in 1 2 3 4 5; do
    grep -q '"type": "done"' $OUT/$n/metrics.jsonl 2>/dev/null && return 0
    echo "[$(date '+%F %T')] $n try $try"
    NAME=$n LR=$lr STEPS=1000 CLIP=1 VAL_EVERY=50 PY=$PY EXTRA="--sft-cf --diff-weight $dw --resume" \
      bash run/final_mask/run_cfdpo_overfit.sh
    grep -m1 "resumed at step" run/logs/fm_cfdpo_train_$n.log
    sleep 120
  done
  grep -q '"type": "done"' $OUT/$n/metrics.jsonl
}

train cfsft_w100_lr5e4 5e-4 100 || echo "RESUME_FAILED cfsft_w100_lr5e4"
train cfsft_w0_s1000 2e-4 0 || echo "RESUME_FAILED cfsft_w0_s1000"
mkdir -p run/final_mask/cf_sample
for n in cfsft_w100_lr5e4 cfsft_w0_s1000; do
  grep -q '"type": "done"' $OUT/$n/metrics.jsonl 2>/dev/null || continue
  [ -f run/final_mask/cf_sample/$n.json ] && continue
  wait_mem
  echo "[$(date '+%F %T')] sample $n"
  $PY -u run/final_mask/sample_cf_pairs.py --ckpt $n=$OUT/$n/last --out run/final_mask/cf_sample/$n.json \
    > run/logs/fm_cf_sample_$n.log 2>&1 && grep "^$n " run/logs/fm_cf_sample_$n.log || echo "SAMPLE_FAILED $n"
done
echo CHAIN_DONE
