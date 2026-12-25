#!/bin/bash
# Best-of-N on va_val with fresh start states (plan_final_mask.md §0.9).
# Existing rollouts: candidates on start states 0-1, ground truth on 0. This adds
#   candidates (ours = mfpred, ioudpo, onestep, ref, cue_txt) on start states 2-3   (300 x 5 x 2 = 3,000)
#   ground truth on start states 1-3                                                (300 x 3     =   900)
# so every candidate and ground truth has 4 start states per context. Then analyze_bon.py.
# Jobs run N_PAR at a time; each job resumes (eval_contexts.py skips finished rollouts).
# Launch detached: setsid nohup bash run/action_loss/bon/run_bon.sh > run/logs/al_bon.log 2>&1 < /dev/null &
set -u
REPO=/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main
R=$REPO/run
B=$R/action_loss/bon
V=$R/CALVIN-EVALS/va_val
PY=/home/sgeextn/.conda/envs/gate0/bin/python
N_SH=${N_SH:-8}      # episode shards per job kind
N_PAR=${N_PAR:-8}    # rollout processes at once
OUT=$B/rollouts
CANDS=mfpred,ioudpo,onestep,ref,cue_txt
stage() { echo; echo "===== [$(date '+%F %T')] $1 ====="; }
wait_mem() { while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt $1 ]; do sleep 60; done; }
mkdir -p $OUT/logs

$PY -c "
import json
eps = json.load(open('$R/variant_a/val/contexts.json'))
n = $N_SH
for i in range(n):
    open('$OUT/eps_%d.txt' % i, 'w').write(','.join(map(str, eps[len(eps)*i//n:len(eps)*(i+1)//n])))
"
# job = tag variants offset n_perturb
JOBS=()
for ((i=0;i<N_SH;i++)); do JOBS+=("c$i $CANDS 2 2"); done
for ((i=0;i<N_SH;i++)); do JOBS+=("g$i gt 1 3"); done

source $R/eval_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd $R/gr_mg_ws
stage "rollouts: ${#JOBS[@]} jobs, $N_PAR at a time"
for try in 1 2 3 4; do
  running=0
  for job in "${JOBS[@]}"; do
    read tag vars off n <<< "$job"
    [ -f $OUT/shard_done_$tag.json ] && continue
    while [ $(jobs -rp | wc -l) -ge $N_PAR ]; do sleep 30; done
    wait_mem 3500
    i=${tag:1}
    $PY $R/variant_a/eval_contexts.py --dataset_path $R/eval_inputs/task_D_D --ckpt_dir $R/eval_inputs/ckpts/gr_mg \
      --epoch 47 --config_path policy/config/train.json --method_dir $V --variants $vars \
      --episodes_file $OUT/eps_$i.txt --tag $tag --num_perturb $n --perturb_offset $off --perturb_std 0.02 \
      --output_dir $OUT > $OUT/logs/${tag}_try$try.log 2>&1 &
    running=$((running+1))
    sleep 60
  done
  wait
  nd=$(ls $OUT/shard_done_*.json 2>/dev/null | wc -l)
  echo "[$(date '+%F %T')] try $try: $nd/${#JOBS[@]} jobs done, $(cat $OUT/per_sample_*.jsonl | wc -l) rollouts"
  [ $nd -eq ${#JOBS[@]} ] && break
done
[ "$(ls $OUT/shard_done_*.json 2>/dev/null | wc -l)" -eq ${#JOBS[@]} ] || { echo "BON_FAILED at rollouts"; exit 1; }

stage "analysis"
cd $REPO
$PY $B/analyze_bon.py || { echo "BON_FAILED at analysis"; exit 1; }
echo BON_DONE
