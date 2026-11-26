#!/bin/bash
# Counterfactual supervised training of Step 2 at scale (plan_final_mask.md §5 item 2): the loss that fit the 16-pair
# overfit (cfsft_w0_s1000, §3.13: unweighted --sft-cf, lr 2e-4, clip 1, 1000 updates) on all 537 train pairs of
# cf_pairs.json, now with the anchor rows on (flow + channel consistency on ordinary train rows, midrop's M_i
# dropout) and pair M_i damage 0.25, as in cfdpo_step2. Starts from midrop_step2/last, which is also the control.
# Stages:
#   1  training: 8 pair items (both instructions each) + 8 anchor rows per update, MAX_STEPS updates; validation every
#      VAL_EVERY (mask IoU on 256 val rows; fixed-noise pair metrics, 1 draw, on held-out + 32 train pairs: a weak
#      proxy, the sampled masks below decide)
#   2  sampled masks under both instructions (sample_cf_pairs.py), all 115 held-out pairs + the 16 overfit pairs,
#      this run and midrop on the same cases
#   3  language test with real M_i (as language_test.json)
#   4  IoU on the 710 held-out validation rows vs released
# Checks: held-out sampled cf hit above midrop's (and text shift >> 0.05); language test opposite agreement below
# ~0.7; held-out IoU not below 0.340. Every stage skips finished work and training resumes, so rerunning continues.
# Overrides via env: NAME, LR, MAX_STEPS, VAL_EVERY, DW (diff weight, 0 = plain), PY.
# Launch detached: setsid nohup bash run/final_mask/run_cfsft_step2.sh > run/logs/fm_cfsft_step2.log 2>&1 < /dev/null &
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
R=$REPO/run
PY=${PY:-/home/sgeextn/.conda/envs/sgegen/bin/python}; [ -x "$PY" ] || PY=$(command -v python)
NAME=${NAME:-cfsft_step2}
LR=${LR:-2e-4}
MAX_STEPS=${MAX_STEPS:-1000}
VAL_EVERY=${VAL_EVERY:-100}
DW=${DW:-0}
OUT=$R/final_mask/training
LORA=$OUT/$NAME/last
W=$R/final_mask/cfdpo_val/$NAME
NEED_MIB=30500
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} TOKENIZERS_PARALLELISM=false PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $REPO
mkdir -p $W $R/logs $R/final_mask/cf_sample

stage() { echo; echo "===== [$(date '+%F %T')] $1 ====="; }
wait_mem() { while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt $1 ]; do sleep 60; done; }
run() {
  local name=$1 rc=1; shift
  # The GPU is shared: another job can take the memory after the check, so a crash is retried.
  for try in $(seq 1 10); do
    wait_mem $NEED_MIB
    "$@" > $R/logs/$name.log 2>&1
    rc=$?
    echo "[$(date '+%F %T')] $name try $try exit=$rc"
    [ $rc -eq 0 ] && return 0
    sleep 300
  done
  echo "CFSFT_FAILED at $name"; tail -20 $R/logs/$name.log; exit $rc
}

stage "1/4 training $NAME (lr $LR, $MAX_STEPS updates, diff weight $DW)"
RESUME=""
[ -f $OUT/$NAME/last_state.pt ] && RESUME="--resume"
for try in $(seq 1 10); do
  grep -q '"type": "done"' $OUT/$NAME/metrics.jsonl 2>/dev/null && break
  wait_mem $NEED_MIB
  echo "[$(date '+%F %T')] try $try $RESUME"
  $PY -u sge_goal/final_mask/train_step2_cfdpo.py --name $NAME --init-lora $OUT/midrop_step2/last --train-gt-mi \
    --sft-cf --diff-weight $DW --lambda-cf 1 --lr $LR --max-grad-norm 1 --warmup-steps 10 --pairs-batch 2 \
    --micro-batch 2 --grad-accum 4 --max-steps $MAX_STEPS --val-every $VAL_EVERY --val-iou-samples 256 \
    --val-loss-samples 64 --pair-noise 1 --n-train-eval 32 --log-every 5 --num-workers 4 $RESUME \
    > $R/logs/fm_cfdpo_train_$NAME.log 2>&1
  grep -m1 "resumed at step" $R/logs/fm_cfdpo_train_$NAME.log
  RESUME="--resume"
  sleep 120
done
grep -q '"type": "done"' $OUT/$NAME/metrics.jsonl || { echo "CFSFT_FAILED at training"; tail -20 $R/logs/fm_cfdpo_train_$NAME.log; exit 1; }
grep '"type": "val"' $OUT/$NAME/metrics.jsonl | cut -c1-400

stage "2/4 sampled masks on the pairs (115 held-out + 16 overfit), $NAME and midrop"
S=$R/final_mask/cf_sample/${NAME}_held115.json
[ -f $S ] || run fm_cf_sample_$NAME $PY -u $R/final_mask/sample_cf_pairs.py --n-held 115 \
  --ckpt midrop=$OUT/midrop_step2/last --ckpt $NAME=$LORA --out $S
grep -E "^(midrop|$NAME) " $R/logs/fm_cf_sample_$NAME.log

stage "3/4 language test, real M_i"
[ -f $W/language_real.json ] || run fm_cfsft_lang_$NAME $PY $R/final_mask/diag_language.py --per-pair 16 \
  --checkpoint-dir $LORA --work $R/CALVIN-EVALS/fm_lang_$NAME --out $W/language_real.json

stage "4/4 held-out IoU vs released"
[ -f $W/heldout_iou.json ] || run fm_cfsft_heldout_$NAME $PY $R/final_mask/score_step2_ckpts.py --out $W/heldout_iou.json \
  --ref released=$R/final_mask/ioudpo_val/heldout_iou.json --ckpt $NAME=$LORA
echo CFSFT_DONE
