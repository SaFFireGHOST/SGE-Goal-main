#!/bin/bash
# Policy fine-tuning (§0.8), Stage 2: the four arms, one after another on the local GPU, same steps / LR / seed.
#   orig  GR-MG's own goals (a frame 0-24 steps ahead)    -> run/policy_ft/arms/orig
#   real  the demo's last frame                             -> arms/real
#   mix   our generated goal with p 0.5, else last frame    -> arms/mix
#   gen   our generated goal always                         -> arms/gen
# Waits for the rendering (PFT_RENDER_DONE) and, for mix / gen, the goals (PFT_GOALS_DONE).
# ARMS / STEPS / LR override the defaults. Checkpoints at half and full steps (epoch=100+step/1000 in the name).
# Launch: setsid nohup bash run/policy_ft/run_arms.sh > run/logs/pft_arms.log 2>&1 < /dev/null &
set -u
R=/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main/run
PY=/home/sgeextn/.conda/envs/gate0/bin/python
ARMS=${ARMS:-"orig real mix gen"}
STEPS=${STEPS:-8000}
LR=${LR:-5e-5}
export CUDA_VISIBLE_DEVICES=0 PYTHONWARNINGS=ignore
wait_mem() { while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt $1 ]; do sleep 60; done; }
cd $R
until grep -q "PFT_RENDER_DONE\|PFT_RENDER_INCOMPLETE" logs/pft_render.log 2>/dev/null; do sleep 60; done
grep -q PFT_RENDER_DONE logs/pft_render.log || { echo "PFT_ARMS_FAILED: rendering incomplete"; exit 1; }
for arm in $ARMS; do
  if [ $arm = mix ] || [ $arm = gen ]; then
    until grep -q "PFT_GOALS_DONE\|PFT_GOALS_INCOMPLETE\|PFT_GOALS_FAILED" logs/pft_goals.log 2>/dev/null; do sleep 60; done
    grep -q PFT_GOALS_DONE logs/pft_goals.log || { echo "PFT_ARMS_FAILED: goals incomplete"; exit 1; }
  fi
  OUT=$R/policy_ft/arms/$arm
  grep -q PFT_TRAIN_DONE $OUT/train.log 2>/dev/null && { echo "$arm already done"; continue; }
  wait_mem 30000
  echo "[$(date '+%F %T')] training $arm"
  mkdir -p $OUT
  $PY -u $R/policy_ft/pft_train.py --mode $arm --out $OUT --steps $STEPS --lr $LR --save-steps $((STEPS / 2)) \
    > $OUT/train.log 2>&1
  echo "[$(date '+%F %T')] $arm exit=$?: $(tail -n 1 $OUT/train.log)"
done
echo PFT_ARMS_DONE
