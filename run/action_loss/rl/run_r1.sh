#!/bin/bash
# RL round 1 on the M_f predictor (plan_final_mask.md §0.10): data collection and gate.
# Needs make_candidates.py first (folders run/CALVIN-EVALS/rl_r1/{t50,t35,t65,n1,n2,s2,gt}, r1/contexts.json).
#   1. Step 2 (released, seed 1000) draws the s2 masks.
#   2. Step 3 (released, seed 5000) draws a goal for t50, t35, t65, n1, n2, s2 (same 400 cases in every folder,
#      so the same per-case seed).
#   3. Rollouts, 5 start states each: gt starts during 1-2 (4 processes, it needs no Step 3), the 6 candidates after
#      (8 processes). 400 x 7 x 5 = 14,000.
#   4. analyze_r1.py (gate + training pairs).
# Every step resumes. Launch detached: setsid nohup bash run/action_loss/rl/run_r1.sh > run/logs/rl_r1.log 2>&1 < /dev/null &
set -u
REPO=/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main
R=$REPO/run
H=$R/action_loss/rl
D=$R/CALVIN-EVALS/rl_r1
OUT=$H/r1/rollouts
PY=/home/sgeextn/.conda/envs/gate0/bin/python
GEN_PY=/home/sgeextn/.conda/envs/sgegen/bin/python
CK=$R/ckpts/sge-goal-checkpoints/flux1-kontext-dev/calvin
SUB=calvin_abcd_test_data
N_SH=8
CANDS=t50,t35,t65,n1,n2,s2
GEN_DONE=$H/r1/gen_done
stage() { echo; echo "===== [$(date '+%F %T')] $1 ====="; }
wait_mem() { while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt $1 ]; do sleep 60; done; }
count() { ls $D/$1/$SUB/*/$2 2>/dev/null | wc -l; }
mkdir -p $OUT/logs $R/logs
N=$(ls $D/t50/$SUB | wc -l)

gen() {
  export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false PYTHONWARNINGS=ignore HF_HUB_ENABLE_HF_TRANSFER=0
  stage "1/2 Step 2 masks for s2 ($N cases)"
  for try in 1 2 3 4 5; do
    [ $(count s2 final_edit_region_mask.jpg) -eq $N ] && break
    wait_mem 25000
    (cd $REPO/sge_goal/mask_predictor/inference/flux_kontext_bridge_calvin && $GEN_PY local_fer_mask_inference.py \
      --data-dir $D/s2/$SUB --checkpoint-dir $CK/step2_final_mask --seed 1000 --skip-existing --low-vram) \
      >> $R/logs/rl_r1_step2.log 2>&1 || sleep 120
    echo "[$(date '+%F %T')] step2 try $try: $(count s2 final_edit_region_mask.jpg)/$N"
  done
  [ $(count s2 final_edit_region_mask.jpg) -eq $N ] || { echo "RL_R1_FAILED at Step 2"; return 1; }
  stage "2/2 Step 3 goals"
  for c in ${CANDS//,/ }; do
    for try in 1 2 3 4 5; do
      [ $(count $c edited_image.jpg) -eq $N ] && break
      wait_mem 25000
      (cd $REPO/sge_goal/synthesis/inference/flux_kontext_bridge_calvin && $GEN_PY local_flux_kontext_inference.py \
        --data-dir $D/$c/$SUB --checkpoint-dir $CK/step3_goal_image --seed 5000 --skip-existing --low-vram) \
        >> $R/logs/rl_r1_step3.log 2>&1 || sleep 120
      echo "[$(date '+%F %T')] step3 $c try $try: $(count $c edited_image.jpg)/$N"
    done
    [ $(count $c edited_image.jpg) -eq $N ] || { echo "RL_R1_FAILED at Step 3 ($c)"; return 1; }
  done
  touch $GEN_DONE
}

$PY -c "
import json
eps = json.load(open('$H/r1/contexts.json'))
for i in range($N_SH):
    open('$OUT/eps_%d.txt' % i, 'w').write(','.join(map(str, eps[len(eps)*i//$N_SH:len(eps)*(i+1)//$N_SH])))
"
if [ ! -f $GEN_DONE ]; then gen & GEN_PID=$!; else GEN_PID=; fi

JOBS=()
for ((i=0;i<N_SH;i++)); do JOBS+=("g$i gt"); done
for ((i=0;i<N_SH;i++)); do JOBS+=("c$i $CANDS"); done
source $R/eval_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd $R/gr_mg_ws
npar() { [ -f $GEN_DONE ] && echo 8 || echo 4; }
nroll() { jobs -rp | grep -vx "${GEN_PID:-x}" | wc -l; }
stage "rollouts: ${#JOBS[@]} jobs"
for try in 1 2 3 4; do
  for job in "${JOBS[@]}"; do
    read tag vars <<< "$job"
    [ -f $OUT/shard_done_$tag.json ] && continue
    if [ "${tag:0:1}" = c ]; then
      while [ ! -f $GEN_DONE ]; do
        [ -n "$GEN_PID" ] && ! kill -0 $GEN_PID 2>/dev/null && [ ! -f $GEN_DONE ] && { echo "RL_R1_FAILED: generation"; exit 1; }
        sleep 60
      done
    fi
    while [ $(nroll) -ge $(npar) ]; do sleep 30; done
    wait_mem 3500
    $PY $R/variant_a/eval_contexts.py --dataset_path $R/eval_inputs/task_D_D --ckpt_dir $R/eval_inputs/ckpts/gr_mg \
      --epoch 47 --config_path policy/config/train.json --method_dir $D --variants $vars \
      --episodes_file $OUT/eps_${tag:1}.txt --tag $tag --num_perturb 5 --perturb_offset 0 --perturb_std 0.02 \
      --output_dir $OUT > $OUT/logs/${tag}_try$try.log 2>&1 &
    sleep 60
  done
  while [ $(nroll) -gt 0 ]; do sleep 30; done
  nd=$(ls $OUT/shard_done_*.json 2>/dev/null | wc -l)
  echo "[$(date '+%F %T')] try $try: $nd/${#JOBS[@]} jobs done, $(cat $OUT/per_sample_*.jsonl | wc -l) rollouts"
  [ $nd -eq ${#JOBS[@]} ] && break
done
[ "$(ls $OUT/shard_done_*.json 2>/dev/null | wc -l)" -eq ${#JOBS[@]} ] || { echo "RL_R1_FAILED at rollouts"; exit 1; }

stage "gate"
cd $REPO
$PY $H/analyze_r1.py || { echo "RL_R1_FAILED at analysis"; exit 1; }
echo RL_R1_DONE
