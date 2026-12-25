#!/bin/bash
# Stage B follow-up (plan_final_mask.md §0.7): does the instruction-only head's cue move success?
# The image head failed the offline gate; head_txt (instruction + state) cut the loss by 0.0015 / 0.0017 on F / G.
# Rollouts of cue_txt and its matched random change cue_txt_rand x 2 start states.
#   PART=fg (default): the §0.6 F and G contexts (87), shard tags s<i>, analysis summary_txt (F,G only)
#   PART=rest: the other 213 va_val contexts, shard tags r<i>, then analysis over all 300 (summary_txt_all)
# Needs: cue_head.py --out stage_b/head_txt --eval --write cue_txt (CALVIN-EVALS/va_val/cue_txt{,_rand}).
# Launch detached: setsid nohup bash run/action_loss/run_txt_rollouts.sh > run/logs/al_txt_rollouts.log 2>&1 < /dev/null &
set -u
REPO=/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main
R=$REPO/run
A=$R/action_loss
SB=$A/stage_b
V=$R/CALVIN-EVALS/va_val
PY=/home/sgeextn/.conda/envs/gate0/bin/python
N_SHARDS=${N_SHARDS:-6}
PART=${PART:-fg}
T=$([ $PART = fg ] && echo s || echo r)
OUT=$SB/rollouts_txt
stage() { echo; echo "===== [$(date '+%F %T')] $1 ====="; }
wait_mem() { while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt $1 ]; do sleep 60; done; }
mkdir -p $OUT/logs

stage "wait for the cue_txt goals"
while pgrep -f "write cue_txt" > /dev/null; do sleep 60; done
for v in cue_txt cue_txt_rand; do
  n=$(ls $V/$v/calvin_abcd_test_data/*/edited_image.* 2>/dev/null | wc -l)
  echo "$v: $n goals"; [ $n -eq 300 ] || { echo "TXT_ROLLOUTS_FAILED: $v has $n goals"; exit 1; }
done
cat $SB/head_txt/eval_best.txt

stage "rollouts, part $PART ($N_SHARDS shards)"
$PY -c "
import json
sets = {c['episode']: c['set'] for c in json.load(open('$A/sets.json'))['contexts']}
fg = [e for e in json.load(open('$R/variant_a/val/contexts.json')) if sets.get(e) in ('F', 'G')]
eps = fg if '$PART' == 'fg' else [e for e in json.load(open('$R/variant_a/val/contexts.json')) if e not in fg]
print(len(eps), 'contexts')
n = $N_SHARDS
for i in range(n):
    open('$OUT/eps_$T%d.txt' % i, 'w').write(','.join(map(str, eps[len(eps)*i//n:len(eps)*(i+1)//n])))
"
source $R/eval_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd $R/gr_mg_ws
for try in $(seq 1 6); do
  pids=()
  for ((i=0;i<N_SHARDS;i++)); do
    [ -f $OUT/shard_done_$T$i.json ] && continue
    wait_mem 3500
    $PY $R/variant_a/eval_contexts.py --dataset_path $R/eval_inputs/task_D_D --ckpt_dir $R/eval_inputs/ckpts/gr_mg \
      --epoch 47 --config_path policy/config/train.json --method_dir $V --variants cue_txt,cue_txt_rand \
      --episodes_file $OUT/eps_$T$i.txt --tag $T$i --num_perturb 2 --perturb_std 0.02 --output_dir $OUT \
      > $OUT/logs/shard_$T${i}_try$try.log 2>&1 &
    pids+=($!)
    sleep 90
  done
  [ ${#pids[@]} -eq 0 ] && break
  for p in "${pids[@]}"; do wait $p; done
  echo "[$(date '+%F %T')] rollout try $try: $(ls $OUT/shard_done_$T*.json 2>/dev/null | wc -l)/$N_SHARDS shards done"
done
echo "rollouts=$(cat $OUT/per_sample_$T*.jsonl | wc -l) (expected $([ $PART = fg ] && echo 348 || echo 852))"
[ "$(ls $OUT/shard_done_$T*.json 2>/dev/null | wc -l)" -eq $N_SHARDS ] || { echo "TXT_ROLLOUTS_FAILED at rollouts"; exit 1; }

stage "analysis"
cd $REPO
ARGS="--sets F,G --tag summary_txt"; [ $PART = fg ] || ARGS="--tag summary_txt_all"
$PY $A/analyze_stage_b.py --head cue_txt --head-dir head_txt --rollouts rollouts_txt $ARGS \
  || { echo "TXT_ROLLOUTS_FAILED at analysis"; exit 1; }
echo TXT_ROLLOUTS_DONE
