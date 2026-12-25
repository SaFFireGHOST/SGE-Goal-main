#!/bin/bash
R=/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main/run
source $R/eval_env.sh
export CUDA_VISIBLE_DEVICES=0 PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
cd $R/gr_mg_ws
/home/sgeextn/.conda/envs/gate0/bin/python -u ../policy_ft/replay_check.py --n ${N:-20} --models ${MODELS:-frozen,real,mix} \
  --out ../policy_ft/replay_check.json 2>&1 | grep --line-buffered -v "^ven\|Vendor\|Renderer\|loading\|training target\|_Incompat"
echo REPLAY_DONE
