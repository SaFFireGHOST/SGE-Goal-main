#!/bin/bash
# Policy fine-tuning (§0.8), Stage 0: render every frame (static 200x200, wrist 84x84) of the 4,465 training
# contexts by resetting CALVIN to each frame's stored state (run/action_loss/render_demo_frames.py, which also
# checks against the stored d_train frames). 4 shards in parallel, resumable. Output run/policy_ft/frames/ep_<e>.npz.
# Launch: setsid nohup bash run/policy_ft/run_render.sh > run/logs/pft_render.log 2>&1 < /dev/null &
set -u
R=/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main/run
PY=/home/sgeextn/.conda/envs/gate0/bin/python
NS=${NS:-4}
source $R/eval_env.sh
cd $R/gr_mg_ws
mkdir -p $R/policy_ft/frames $R/policy_ft/logs
pids=()
for s in $(seq 0 $((NS - 1))); do
  EPS=$($PY -c "import json; e=json.load(open('$R/policy_ft/train_list.json'))['episodes']; print(','.join(map(str, e[$s::$NS])))")
  $PY -u $R/action_loss/render_demo_frames.py --episodes "$EPS" --out $R/policy_ft/frames/s$s \
    > $R/policy_ft/logs/render_s$s.log 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
n=$(ls $R/policy_ft/frames/s*/ep_*.npz | wc -l)
echo "[$(date '+%F %T')] rendered $n / 4465"
[ $n -eq 4465 ] && echo PFT_RENDER_DONE || echo PFT_RENDER_INCOMPLETE
