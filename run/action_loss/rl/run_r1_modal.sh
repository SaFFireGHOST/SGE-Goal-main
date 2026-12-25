#!/bin/bash
# RL round 1 (plan_final_mask.md §0.10): Step 2 / Step 3 for the candidate folders on Modal (the local HF cache no
# longer has FLUX.1-Kontext-dev). Volume sge-variant-a, app run/action_loss/modal_step3_goals.py (H100).
#   1. upload rl_r1/{t50,t35,t65,n1,n2,s2} (start image, instruction, M_i, M_f; s2 without M_f)
#   2. Step 3 for t50..n2 (5 containers) and, in parallel, Step 2 for s2 then Step 3 for s2
#   3. download edited_image.jpg (+ s2's final_edit_region_mask.jpg) into run/CALVIN-EVALS/rl_r1, check counts,
#      touch r1/gen_done so run_r1.sh starts the candidate rollouts.
# Launch detached: setsid nohup bash run/action_loss/rl/run_r1_modal.sh > run/logs/rl_r1_modal.log 2>&1 < /dev/null &
set -u
REPO=/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main
D=$REPO/run/CALVIN-EVALS/rl_r1
H=$REPO/run/action_loss/rl
APP=$REPO/run/action_loss/modal_step3_goals.py
SUB=calvin_abcd_test_data
DL=$H/r1/modal_dl
stage() { echo; echo "===== [$(date '+%F %T')] $1 ====="; }
cd $REPO
mkdir -p $H/r1/logs $DL

stage "upload"
for c in t50 t35 t65 n1 n2 s2; do
  modal volume put -f sge-variant-a $D/$c/$SUB /rl_r1/$c/$SUB > $H/r1/logs/put_$c.log 2>&1 || { echo "upload $c failed"; exit 1; }
  echo "uploaded $c"
done

stage "Step 3 (t50..n2) and Step 2 -> Step 3 (s2)"
for c in t50 t35 t65 n1 n2; do
  modal run $APP --cases-dir /vol/rl_r1/$c/$SUB > $H/r1/logs/step3_$c.log 2>&1 &
  sleep 20
done
( modal run $APP --step 2 --cases-dir /vol/rl_r1/s2/$SUB > $H/r1/logs/step2_s2.log 2>&1 &&
  modal run $APP --cases-dir /vol/rl_r1/s2/$SUB > $H/r1/logs/step3_s2.log 2>&1 ) &
wait
for c in t50 t35 t65 n1 n2 s2; do echo "$c: $(grep -h 'on the volume' $H/r1/logs/step*_$c.log | tr '\n' ' ')"; done

stage "download"
ok=1
for c in t50 t35 t65 n1 n2 s2; do
  rm -rf $DL/$c; mkdir -p $DL/$c
  modal volume get sge-variant-a /rl_r1/$c/$SUB $DL/$c/ > $H/r1/logs/get_$c.log 2>&1
  src=$(find $DL/$c -type d -name $SUB | head -1)
  for d in $src/*/; do
    e=$(basename $d)
    [ -f $d/edited_image.jpg ] && cp $d/edited_image.jpg $D/$c/$SUB/$e/
    [ $c = s2 ] && [ -f $d/final_edit_region_mask.jpg ] && cp $d/final_edit_region_mask.jpg $D/$c/$SUB/$e/
  done
  n=$(ls $D/$c/$SUB/*/edited_image.jpg 2>/dev/null | wc -l)
  echo "$c: $n/400 goals"
  [ $n -eq 400 ] || ok=0
done
[ $ok -eq 1 ] || { echo "RL_R1_MODAL_FAILED"; exit 1; }
touch $H/r1/gen_done
echo RL_R1_MODAL_DONE
