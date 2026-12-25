#!/bin/bash
# Stage B (plan_final_mask.md §0.7): train the cue head, offline gate, va_val rollouts, analysis.
# Needs build_train_goals.sh done (AL_GOALS_DONE). Every stage skips finished work, so rerunning resumes.
#   1  train head_img (1,500 contexts)                          -> stage_b/head_img/{best,last}.pt, log.jsonl
#   2  offline eval on all va_val windows; writes CALVIN-EVALS/va_val/{cue_head, cue_head_rand}
#      gate: loss cut (x0 - head) >= 0.0018 on va_val, and the matched random change cuts < half of that
#   3  rollouts: cue_head, cue_head_rand on 300 va_val contexts x 2 start states (N_SHARDS parallel)
#      diagnostics in parallel with the rollouts: head_txt (instruction + state only), head_img_n500 (500 contexts)
#   4  analyze_stage_b.py -> stage_b/summary.{txt,json}
# Launch detached: setsid nohup bash run/action_loss/run_stage_b.sh > run/logs/al_stage_b.log 2>&1 < /dev/null &
set -u
REPO=/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main
R=$REPO/run
A=$R/action_loss
SB=$A/stage_b
V=$R/CALVIN-EVALS/va_val
PY=/home/sgeextn/.conda/envs/gate0/bin/python
N_SHARDS=${N_SHARDS:-6}
STEPS=${STEPS:-3000}
OUT=$SB/rollouts
stage() { echo; echo "===== [$(date '+%F %T')] $1 ====="; }
wait_mem() { while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt $1 ]; do sleep 60; done; }
mkdir -p $SB/logs $OUT/logs $R/logs
cd $A

train() {  # name, extra args
  local name=$1; shift
  if grep -q HEAD_TRAIN_DONE $SB/logs/train_$name.log 2>/dev/null; then echo "$name already trained"; return 0; fi
  for try in 1 2 3; do
    wait_mem 6000
    $PY cue_head.py --out stage_b/$name --steps $STEPS "$@" > $SB/logs/train_$name.log 2>&1
    grep -q HEAD_TRAIN_DONE $SB/logs/train_$name.log && return 0
    echo "[$(date '+%F %T')] train $name try $try failed:"; tail -3 $SB/logs/train_$name.log; rm -rf $SB/$name; sleep 300
  done
  return 1
}

stage "1/4 train head_img"
train head_img --arch img || { echo "STAGE_B_FAILED at training"; exit 1; }

stage "2/4 offline eval + gate"
if [ ! -f $SB/head_img/eval_best.txt ] || [ "$(ls $V/cue_head_rand/calvin_abcd_test_data 2>/dev/null | wc -l)" -ne 300 ]; then
  wait_mem 4000
  $PY cue_head.py --out stage_b/head_img --eval --write cue_head > $SB/logs/eval_head_img.log 2>&1 \
    || { echo "STAGE_B_FAILED at eval"; tail -5 $SB/logs/eval_head_img.log; exit 1; }
fi
cat $SB/head_img/eval_best.txt
GATE=$($PY -c "
import json, numpy as np
R = [json.loads(l) for l in open('$SB/head_img/eval_best.jsonl')]
m = lambda k: np.mean([r[k] for r in R])
cut, rcut = m('loss_x0') - m('loss_head'), m('loss_x0') - m('loss_rand')
print('PASS' if cut >= 0.0018 and rcut < 0.5 * cut else 'FAIL', f'cut {cut:.4f} rand cut {rcut:.4f}')")
echo "offline gate: $GATE"
if [[ $GATE != PASS* ]]; then
  echo "STAGE_B_GATE_FAILED (no rollouts); training the diagnostics anyway"
  train head_txt --arch text; train head_img_n500 --arch img --n-train 500
  for n in head_txt head_img_n500; do [ -f $SB/$n/best.pt ] && $PY cue_head.py --out stage_b/$n --eval > $SB/logs/eval_$n.log 2>&1; done
  exit 2
fi

stage "3/4 rollouts ($N_SHARDS shards) + diagnostics"
( train head_txt --arch text && $PY cue_head.py --out stage_b/head_txt --eval > $SB/logs/eval_head_txt.log 2>&1
  train head_img_n500 --arch img --n-train 500 && $PY cue_head.py --out stage_b/head_img_n500 --eval > $SB/logs/eval_head_img_n500.log 2>&1
) > $SB/logs/diagnostics.log 2>&1 &
diag=$!
$PY -c "
import json
eps = json.load(open('$R/variant_a/val/contexts.json'))
n = $N_SHARDS
for i in range(n):
    open('$SB/eps_s%d.txt' % i, 'w').write(','.join(map(str, eps[len(eps)*i//n:len(eps)*(i+1)//n])))
"
source $R/eval_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd $R/gr_mg_ws
for try in $(seq 1 6); do
  pids=()
  for ((i=0;i<N_SHARDS;i++)); do
    [ -f $OUT/shard_done_s$i.json ] && continue
    wait_mem 3500
    $PY $R/variant_a/eval_contexts.py --dataset_path $R/eval_inputs/task_D_D --ckpt_dir $R/eval_inputs/ckpts/gr_mg \
      --epoch 47 --config_path policy/config/train.json --method_dir $V --variants cue_head,cue_head_rand \
      --episodes_file $SB/eps_s$i.txt --tag s$i --num_perturb 2 --perturb_std 0.02 --output_dir $OUT \
      > $OUT/logs/shard_s${i}_try$try.log 2>&1 &
    pids+=($!)
    sleep 90
  done
  [ ${#pids[@]} -eq 0 ] && break
  for p in "${pids[@]}"; do wait $p; done
  echo "[$(date '+%F %T')] rollout try $try: $(ls $OUT/shard_done_s*.json 2>/dev/null | wc -l)/$N_SHARDS shards done"
done
n=$(cat $OUT/per_sample_*.jsonl | wc -l)
echo "rollouts=$n (expected 1200)"
[ "$(ls $OUT/shard_done_s*.json 2>/dev/null | wc -l)" -eq $N_SHARDS ] || { echo "STAGE_B_FAILED at rollouts"; exit 1; }

stage "4/4 analysis"
cd $REPO
$PY $A/analyze_stage_b.py || { echo "STAGE_B_FAILED at analysis"; exit 1; }
wait $diag
for n in head_txt head_img_n500; do [ -f $SB/$n/eval_best.txt ] && cat $SB/$n/eval_best.txt; done
echo STAGE_B_DONE
