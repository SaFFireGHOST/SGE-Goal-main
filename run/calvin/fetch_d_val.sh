#!/bin/bash
# CALVIN-D validation, all frames (42.5 GB h5), from the public HF mirror iambestfeed/Calvin-D; 16 connections.
# (lang annotations + ep_start_end_ids were fetched first into run/calvin/d_val/all_scale_D/...)
cd /home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main/run/calvin/d_val/h5_task_D_D/validation
aria2c -x 16 -s 16 -k 64M --continue=true --file-allocation=none --summary-interval=60 --console-log-level=warn \
  -o validation_0000000.h5 "https://huggingface.co/datasets/iambestfeed/Calvin-D/resolve/main/h5_task_D_D/validation/validation_0000000.h5"
echo "FETCH_EXIT=$?"
