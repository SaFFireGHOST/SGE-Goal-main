#!/bin/bash
# Run every not-yet-run (row, visible colour) combo of the 43 push_into_drawer test rows, one colour at a time.
cd /home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main
for c in red pink blue; do
  echo "##### $c $(date '+%F %T')"
  V=pid_v2_c_$c CHOICES=run/final_mask/colour_rule/choices_$c.json bash run/final_mask/run_pid_v2_colour.sh > run/logs/pid_v2_c_$c.log 2>&1
  tail -1 run/logs/pid_v2_c_$c.log
done
echo ALL_COLOURS_DONE
