#!/bin/bash
# Policy fine-tuning (§0.8) v2, the gentler recipe: mix (p_gen 0.5), LR 1e-5, 2,000 steps, effective batch 32
# (8 x 4 accumulation), plus a pull toward the frozen GR-MG (--distill 1.0: the policy's actions with the sample's
# goal vs the frozen policy's actions with the demo's last frame). Checkpoints at 1,000 and 2,000 steps
# (epoch=101 / 102). Then rollouts with our goals on the first 100 va_val contexts x 2 start states, both checkpoints.
# Output: run/policy_ft/arms/mix_v2/, run/policy_ft/rollouts_v2/e<epoch>/. Log: run/logs/pft_v2.log.
# Launch: setsid nohup bash run/policy_ft/run_v2.sh > run/logs/pft_v2.log 2>&1 < /dev/null &
set -u
R=/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main/run
PY=/home/sgeextn/.conda/envs/gate0/bin/python
ARM=$R/policy_ft/arms/mix_v2
OUT=$R/policy_ft/rollouts_v2
N_CTX=${N_CTX:-100}
export CUDA_VISIBLE_DEVICES=0 PYTHONWARNINGS=ignore
wait_mem() { while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt $1 ]; do sleep 60; done; }
mkdir -p $ARM $OUT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for try in 1 2 3 4 5; do  # the GPU is shared: a crash (e.g. out of memory) restarts training from step 0
  grep -q PFT_TRAIN_DONE $ARM/train.log 2>/dev/null && break
  [ -f $ARM/train.log ] && mv $ARM/train.log $ARM/train_failed_$(date +%s).log
  [ -f $ARM/log.jsonl ] && mv $ARM/log.jsonl $ARM/log_failed_$(date +%s).jsonl
  wait_mem 20000
  echo "[$(date '+%F %T')] training mix_v2, try $try"
  $PY -u $R/policy_ft/pft_train.py --mode mix --out $ARM --steps 2000 --batch 8 --accum 4 --lr 1e-5 --warmup 200 \
    --distill 1.0 --save-steps 1000 --val-every 500 > $ARM/train.log 2>&1
  echo "[$(date '+%F %T')] train exit=$?: $(tail -n 1 $ARM/train.log | cut -c1-200)"
  sleep 120
done
grep -q PFT_TRAIN_DONE $ARM/train.log || { echo PFT_V2_FAILED at training; exit 1; }
unset PYTORCH_CUDA_ALLOC_CONF
$PY -c "
import json
eps = json.load(open('$R/variant_a/val/contexts.json'))[:$N_CTX]
for i in range(3):
    open('$OUT/eps_s%d.txt' % i, 'w').write(','.join(map(str, eps[len(eps)*i//3:len(eps)*(i+1)//3])))
"
source $R/eval_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd $R/gr_mg_ws
for try in 1 2 3; do
  n=0
  for ep in 102 101; do
    mkdir -p $OUT/e$ep/logs
    for i in 0 1 2; do
      [ -f $OUT/e$ep/shard_done_s$i.json ] && continue
      wait_mem 4000
      $PY $R/variant_a/eval_contexts.py --dataset_path $R/eval_inputs/task_D_D --ckpt_dir $ARM --epoch $ep \
        --config_path policy/config/train.json --method_dir $R/CALVIN-EVALS/va_val --variants mfpred \
        --episodes_file $OUT/eps_s$i.txt --tag s$i --num_perturb 2 --perturb_std 0.02 --output_dir $OUT/e$ep \
        > $OUT/e$ep/logs/s${i}_try$try.log 2>&1 &
      n=$((n + 1)); sleep 90
    done
  done
  [ $n -eq 0 ] && break
  wait
  echo "[$(date '+%F %T')] rollout try $try: $(ls $OUT/e*/shard_done_*.json 2>/dev/null | wc -l)/6 shards"
done
[ "$(ls $OUT/e*/shard_done_*.json 2>/dev/null | wc -l)" -eq 6 ] && echo PFT_V2_DONE || echo PFT_V2_INCOMPLETE
