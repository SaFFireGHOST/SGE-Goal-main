#!/bin/bash
# Waits for the colour retrain (run_mf_colour.sh) to finish, then Check A (check_a.py) and, if it passes, Check B
# (run_check_b.sh). plan_final_mask.md §0.5.
# Launch detached: setsid nohup bash run/final_mask/colour_retrain/run_after_training.sh > run/logs/colour_checks.log 2>&1 < /dev/null &
set -u
REPO=/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main; R=$REPO/run; C=$R/final_mask/colour_retrain
cd $REPO
until grep -q "MF_COLOUR_DONE\|MF_COLOUR_FAILED" $R/logs/fm_mf_colour.log; do sleep 120; done
grep -q MF_COLOUR_DONE $R/logs/fm_mf_colour.log || { echo "training failed, no checks"; exit 1; }
echo "[$(date '+%F %T')] Check A"
wait_mem() { while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt $1 ]; do sleep 60; done; }
for try in 1 2 3; do
  wait_mem 16000
  PYTHONPATH=$R/pydeps:$R/third_party/EVF-SAM CUDA_VISIBLE_DEVICES=0 PYTHONWARNINGS=ignore TOKENIZERS_PARALLELISM=false \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /home/sgeextn/.conda/envs/sgegen/bin/python $C/check_a.py > $R/logs/colour_check_a.log 2>&1
  grep -q "CHECK_A_PASS\|CHECK_A_FAIL" $R/logs/colour_check_a.log && break
  sleep 300
done
cat $C/check_a.txt 2>/dev/null
grep -q CHECK_A_PASS $R/logs/colour_check_a.log || { echo "[$(date '+%F %T')] Check A did not pass: stopping before Check B"; exit 0; }
echo "[$(date '+%F %T')] Check B"
bash $C/run_check_b.sh > $R/logs/pidc_v2_rule.log 2>&1
tail -4 $R/logs/pidc_v2_rule.log
echo "[$(date '+%F %T')] COLOUR_CHECKS_DONE"
