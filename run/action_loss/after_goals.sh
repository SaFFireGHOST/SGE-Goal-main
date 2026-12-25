#!/bin/bash
# Waits for build_train_goals.sh (AL_GOALS_DONE / AL_GOALS_FAILED in run/logs/al_train_goals.log), then runs
# run_stage_b.sh. Launch detached: setsid nohup bash run/action_loss/after_goals.sh > run/logs/al_stage_b.log 2>&1 < /dev/null &
L=/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main/run/logs/al_train_goals.log
until grep -q "AL_GOALS_DONE\|AL_GOALS_FAILED" $L; do sleep 120; done
grep -q AL_GOALS_FAILED $L && { echo "STAGE_B_FAILED: goals failed"; exit 1; }
echo "[$(date '+%F %T')] goals done, starting Stage B"
exec bash /home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main/run/action_loss/run_stage_b.sh
