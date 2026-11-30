#!/bin/bash
# Oracle diagnosis of our M_f on the clusters where ours fails and ground-truth M_f succeeds (CL5 diagnosis, plan §0.3):
# 6 close_drawer, 21 move_slider_left, 73 push_blue_block_right (45 rows). Two variants of our M_f (uses GT, diagnosis only):
#   mfo_recall: ours | (GT M_f minus ours dilated by 3 px)   -> adds the GT parts ours missed
#   mfo_prec:   ours & (GT M_f dilated by 8 px)              -> removes ours' parts far from GT
# Then released Step 3 (default seed, original instruction) and rollouts on the v2 mapping.
# Launch: setsid nohup bash run/final_mask/far_mask/run_mask_oracle.sh > run/logs/mask_oracle.log 2>&1 < /dev/null &
set -u
REPO=/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main; R=$REPO/run
GEN_PY=/home/sgeextn/.conda/envs/sgegen/bin/python; EVAL_PY=/home/sgeextn/.conda/envs/gate0/bin/python
CK=$R/ckpts/sge-goal-checkpoints/flux1-kontext-dev/calvin
GOAL_DIR=$REPO/sge_goal/synthesis/inference/flux_kontext_bridge_calvin
IN=$R/eval_inputs; N=45
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false PYTHONWARNINGS=ignore HF_HUB_ENABLE_HF_TRANSFER=0
stage() { echo; echo "===== [$(date '+%F %T')] $1 ====="; }
wait_mem() { while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt $1 ]; do sleep 60; done; }
cd $REPO
stage "1/3 folders"
$GEN_PY - <<PY
import json, os, shutil, numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
E = "$R/CALVIN-EVALS"
c = {o["cluster"]: o for o in json.load(open("$R/eval_v2/cl5_diag/cl5_clusters.json"))}
rows = sorted(r for k in [6, 21, 73] for r in c[k]["rows"]); assert len(rows) == $N
def m(p, size):
    for e in (".png", ".jpg"):
        if os.path.exists(p + e): return np.asarray(Image.open(p + e).convert("L").resize(size, Image.NEAREST)) > 127
dil = lambda x, r: binary_dilation(x, np.ones((2 * r + 1, 2 * r + 1), bool))
for i in rows:
    src = f"{E}/sge_goal_union_mfpred/calvin_abcd_test_data/{i + 1}"
    size = Image.open(f"{src}/original_image.png").size
    ours = m(f"{src}/final_edit_region_mask", size)
    gt = m(f"{E}/sge_goal_union_gtmf/calvin_abcd_test_data/{i + 1}/final_edit_region_mask", size)
    for v, mask in [("mfo_recall", ours | (gt & ~dil(ours, 3))), ("mfo_prec", ours & dil(gt, 8))]:
        dst = f"{E}/{v}/calvin_abcd_test_data/{i + 1}"; os.makedirs(dst, exist_ok=True)
        for f in ["original_image.png", "initial_edit_region_mask.jpg", "edit_instruction.txt"]: shutil.copy2(f"{src}/{f}", dst)
        Image.fromarray((mask * 255).astype(np.uint8)).convert("RGB").save(f"{dst}/final_edit_region_mask.png")
print("rows", len(rows))
PY
stage "2/3 Step 3"
for v in mfo_recall mfo_prec; do
  D=$R/CALVIN-EVALS/$v/calvin_abcd_test_data
  for try in 1 2 3 4 5; do
    [ "$(ls $D/*/edited_image.jpg 2>/dev/null | wc -l)" -eq $N ] && break
    wait_mem 25000
    (cd $GOAL_DIR && $GEN_PY local_flux_kontext_inference.py --data-dir $D --checkpoint-dir $CK/step3_goal_image \
      --skip-existing --low-vram) > $R/logs/${v}_goal.log 2>&1 || sleep 120
  done
  [ "$(ls $D/*/edited_image.jpg | wc -l)" -eq $N ] || { echo "FAILED Step 3 $v"; exit 1; }
done
stage "3/3 rollouts"
source $R/eval_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd $R/gr_mg_ws
for try in 1 2 3; do
  pids=()
  for v in mfo_recall mfo_prec; do
    OUT=$R/eval_v2/$v; mkdir -p $OUT/logs
    for rg in 87:106 287:322 876:900; do
      s=${rg%:*}; e=${rg#*:}
      [ -f $OUT/shard_done_${s}_${e}.json ] && continue
      wait_mem 4000
      $EVAL_PY evaluate/eval_method.py --dataset_path $IN/task_D_D_v2 --ckpt_dir $IN/ckpts/gr_mg --epoch 47 \
        --config_path policy/config/train.json --mapping_json $IN/hf_calvin_mapping_v2.json \
        --output_dir $OUT --row_start $s --row_end $e --ep_len 360 --method_name $v \
        --conditioning both --method_dir $R/CALVIN-EVALS/$v > $OUT/logs/shard_${s}_${e}_try$try.log 2>&1 &
      pids+=($!); sleep 60
    done
  done
  [ ${#pids[@]} -eq 0 ] && break
  for p in "${pids[@]}"; do wait $p; done
  echo "[$(date '+%F %T')] rollout try $try done"
done
echo ORACLE_DONE
