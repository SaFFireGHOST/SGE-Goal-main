#!/bin/bash
# Policy fine-tuning (§0.8), Stage 3: va_val rollouts of the fine-tuned arms (step 8000, epoch=108 in the name).
# 300 va_val contexts x 2 start states (demo start + arm-joint noise, same as every earlier va_val run).
#   phase 1: all four arms with our goals   (variant mfpred)  2,400 rollouts
#   phase 2: real and mix with the demo's last frame (gt)     1,200 rollouts
# Each (arm, variant) is split into N_SHARDS shards; up to MAX_JOBS workers run at once on the shared GPU.
# Output: run/policy_ft/rollouts/<arm>/per_sample_<variant>_s<i>.jsonl (+ shard_done_*, logs/).
# Reruns skip finished shards, and eval_contexts.py skips rollouts already in a shard's jsonl.
# Launch detached: setsid nohup bash run/policy_ft/run_rollouts.sh > run/logs/pft_rollouts.log 2>&1 < /dev/null &
set -u
R=/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main/run
PY=/home/sgeextn/.conda/envs/gate0/bin/python
OUT=$R/policy_ft/rollouts
N_SHARDS=${N_SHARDS:-3}
MAX_JOBS=${MAX_JOBS:-6}
EPOCH=${EPOCH:-108}
JOBS=${JOBS:-"orig:mfpred real:mfpred mix:mfpred gen:mfpred real:gt mix:gt"}
wait_mem() { while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt $1 ]; do sleep 60; done; }
mkdir -p $OUT
$PY -c "
import json
eps = json.load(open('$R/variant_a/val/contexts.json')); n = $N_SHARDS
for i in range(n):
    open('$OUT/eps_s%d.txt' % i, 'w').write(','.join(map(str, eps[len(eps)*i//n:len(eps)*(i+1)//n])))
print(len(eps), 'contexts,', n, 'shards')
"
source $R/eval_env.sh
export CUDA_VISIBLE_DEVICES=0 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd $R/gr_mg_ws
for try in 1 2 3 4; do
  launched=0
  for job in $JOBS; do
    arm=${job%:*}; var=${job#*:}
    mkdir -p $OUT/$arm/logs
    for ((i=0;i<N_SHARDS;i++)); do
      tag=${var}_s$i
      [ -f $OUT/$arm/shard_done_$tag.json ] && continue
      while [ $(jobs -rp | wc -l) -ge $MAX_JOBS ]; do sleep 30; done
      wait_mem 4000
      echo "[$(date '+%F %T')] try $try: $arm $tag"
      $PY $R/variant_a/eval_contexts.py --dataset_path $R/eval_inputs/task_D_D --ckpt_dir $R/policy_ft/arms/$arm \
        --epoch $EPOCH --config_path policy/config/train.json --method_dir $R/CALVIN-EVALS/va_val --variants $var \
        --episodes_file $OUT/eps_s$i.txt --tag $tag --num_perturb 2 --perturb_std 0.02 --output_dir $OUT/$arm \
        > $OUT/$arm/logs/${tag}_try$try.log 2>&1 &
      launched=$((launched + 1))
      sleep 90
    done
  done
  [ $launched -eq 0 ] && break
  wait
  echo "[$(date '+%F %T')] try $try finished: $(ls $OUT/*/shard_done_*.json 2>/dev/null | wc -l) shards done"
done
n=$(cat $OUT/*/per_sample_*.jsonl 2>/dev/null | wc -l)
echo "rollouts=$n"
[ "$(ls $OUT/*/shard_done_*.json 2>/dev/null | wc -l)" -eq $(( $(echo $JOBS | wc -w) * N_SHARDS )) ] \
  && echo PFT_ROLLOUTS_DONE || echo PFT_ROLLOUTS_INCOMPLETE
