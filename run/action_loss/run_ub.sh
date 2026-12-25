#!/bin/bash
# Action-loss upper bound, stages 2-4 (plan_final_mask.md §0.6). Every stage skips finished work, so rerunning resumes.
#   2  po_goal.py in N_OPT parallel shards -> CALVIN-EVALS/va_val/{po_demo_mask, po_demo_mask_lr, rand_mask, po_demo_mask_jpg}
#   3  rollouts with frozen GR-MG (eval_contexts.py), 2 start states per context, N_SHARDS parallel shards:
#        all 107 contexts: po_demo_mask, po_demo_mask_lr, rand_mask, gt (both start states; old gt run had start 0 only)
#        set F (44):       po_demo_mask_jpg
#   4  analyze_ub.py -> run/action_loss/ub/summary.{txt,json}
# Launch detached: setsid nohup bash run/action_loss/run_ub.sh > run/logs/al_ub.log 2>&1 < /dev/null &
set -u
REPO=/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main
R=$REPO/run
A=$R/action_loss
UB=$A/ub
V=$R/CALVIN-EVALS/va_val
EVAL_PY=/home/sgeextn/.conda/envs/gate0/bin/python
N_OPT=${N_OPT:-4}
N_SHARDS=${N_SHARDS:-8}
OUT=$UB/rollouts
stage() { echo; echo "===== [$(date '+%F %T')] $1 ====="; }
mkdir -p $UB/logs $OUT/logs $R/logs

stage "2/4 optimise goals ($N_OPT shards)"
pids=()
for ((i=0;i<N_OPT;i++)); do
  $EVAL_PY $A/po_goal.py --shard $i/$N_OPT > $UB/logs/po_s$i.log 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
n=$(cat $UB/po_log_s*.jsonl 2>/dev/null | wc -l)
echo "optimised contexts: $n (expected 107) fail=$fail"
if [ $fail -ne 0 ] || [ "$n" -ne 107 ]; then echo "UB_FAILED at optimisation"; tail -5 $UB/logs/po_s*.log; exit 1; fi

stage "3/4 rollouts ($N_SHARDS shards)"
$EVAL_PY -c "
import json
C = json.load(open('$A/sets.json'))['contexts']
all_eps = [c['episode'] for c in C]
f_eps = [c['episode'] for c in C if c['set'] == 'F']
n = $N_SHARDS
for name, eps in (('all', all_eps), ('F', f_eps)):
    for i in range(n):
        open(f'$UB/eps_{name}_s{i}.txt', 'w').write(','.join(map(str, eps[len(eps)*i//n:len(eps)*(i+1)//n])))
"
source $R/eval_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd $R/gr_mg_ws
pids=()
for ((i=0;i<N_SHARDS;i++)); do
  if [ -f $OUT/shard_done_a$i.json ] && [ -f $OUT/shard_done_f$i.json ]; then echo "shard $i already done"; continue; fi
  ( $EVAL_PY $R/variant_a/eval_contexts.py --dataset_path $R/eval_inputs/task_D_D --ckpt_dir $R/eval_inputs/ckpts/gr_mg \
      --epoch 47 --config_path policy/config/train.json --method_dir $V \
      --variants po_demo_mask,po_demo_mask_lr,rand_mask,gt \
      --episodes_file $UB/eps_all_s$i.txt --tag a$i --num_perturb 2 --perturb_std 0.02 --output_dir $OUT \
    && $EVAL_PY $R/variant_a/eval_contexts.py --dataset_path $R/eval_inputs/task_D_D --ckpt_dir $R/eval_inputs/ckpts/gr_mg \
      --epoch 47 --config_path policy/config/train.json --method_dir $V \
      --variants po_demo_mask_jpg \
      --episodes_file $UB/eps_F_s$i.txt --tag f$i --num_perturb 2 --perturb_std 0.02 --output_dir $OUT \
  ) > $OUT/logs/shard_s$i.log 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
n=$(cat $OUT/per_sample_*.jsonl | wc -l)
echo "rollouts=$n (expected $((107*4*2 + 44*2))) shard_fail=$fail"
if [ $fail -ne 0 ]; then echo "UB_FAILED at rollouts"; tail -5 $OUT/logs/shard_s*.log; exit 1; fi

stage "4/4 analysis"
cd $REPO
$EVAL_PY $A/analyze_ub.py || { echo "UB_FAILED at analysis"; exit 1; }
echo UB_DONE
