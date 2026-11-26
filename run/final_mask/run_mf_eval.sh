#!/bin/bash
# Deterministic final-mask predictor (predict_mf.py, training/mfpred_pilot/best.pt) on the CALVIN test set:
# learned M_i -> mfpred M_f -> released Step 3 (default seed, as sge_goal_union_ier) -> GR-MG on all 1087 rows
# -> CL1-5 table. Only M_f differs from sge_goal_union_ier (62.74), sge_goal_union_nnmf2 (retrieval, 71.21) and
# sge_goal_union_gtmf (ground-truth M_f, 72.86).
# The GPU is shared: every GPU stage waits for free memory and retries crashed work. Resumable.
# Env overrides: METHOD, CKPT, THRESHOLD.
# Launch detached: setsid nohup bash run/final_mask/run_mf_eval.sh > run/logs/fm_mf_eval.log 2>&1 < /dev/null &
set -u
REPO=/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main
R=$REPO/run
GEN_PY=/home/sgeextn/.conda/envs/sgegen/bin/python
EVAL_PY=/home/sgeextn/.conda/envs/gate0/bin/python
AGG=$REPO/downstream/calvin/gr_mg/evaluate/aggregate_chain_success.py
CK=$R/ckpts/sge-goal-checkpoints/flux1-kontext-dev/calvin
GOAL_DIR=$REPO/sge_goal/synthesis/inference/flux_kontext_bridge_calvin
METHOD=${METHOD:-sge_goal_union_mfpred}
CKPT=${CKPT:-$R/final_mask/training/mfpred_pilot/best.pt}
THRESHOLD=${THRESHOLD:-0.5}
UNION=$R/CALVIN-EVALS/sge_goal_union_ier/calvin_abcd_test_data
DIR=$R/CALVIN-EVALS/$METHOD/calvin_abcd_test_data
EVAL_OUT=$R/eval_$METHOD
IN=$R/eval_inputs
N=1087
N_SHARDS=8
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false PYTHONWARNINGS=ignore HF_HUB_ENABLE_HF_TRANSFER=0
MF_PATH=$R/pydeps:$R/third_party/EVF-SAM

stage() { echo; echo "===== [$(date '+%F %T')] $1 ====="; }
wait_mem() { while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt $1 ]; do sleep 60; done; }
count() { ls $DIR/*/$1 2>/dev/null | wc -l; }
mkdir -p $R/logs $EVAL_OUT/logs
cd $REPO

stage "1/4 $METHOD final masks (threshold $THRESHOLD)"
for i in $(seq 1 $N); do
  mkdir -p $DIR/$i
  for f in original_image.png edit_instruction.txt initial_edit_region_mask.jpg; do cp -n $UNION/$i/$f $DIR/$i/; done
done
for try in $(seq 1 10); do
  [ "$(count final_edit_region_mask.png)" -eq $N ] && break
  wait_mem 12000
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$MF_PATH $GEN_PY -u $R/final_mask/predict_mf.py \
    --checkpoint $CKPT --batch 1 --threshold $THRESHOLD --data-dir $DIR --skip-existing > $R/logs/fm_${METHOD}_masks.log 2>&1
  echo "[$(date '+%F %T')] masks try $try exit=$?"; tail -1 $R/logs/fm_${METHOD}_masks.log
  [ "$(count final_edit_region_mask.png)" -eq $N ] || sleep 300
done
[ "$(count final_edit_region_mask.png)" -eq $N ] || { echo "MF_EVAL_FAILED at masks"; exit 1; }

# Test-set M_f IoU (folder i <-> test parquet row i-1, as tune_retrieval.py), next to Step 2 and retrieval masks.
$GEN_PY - <<EOF | tee $EVAL_OUT/test_mask_iou.json
import glob, io, json
import numpy as np, pyarrow.parquet as pq
from PIL import Image
t = pq.read_table(sorted(glob.glob("$R/calvin/hf_dataset/data/test-*.parquet")), columns=["final_edit_region_mask"]).to_pylist()
assert len(t) == $N, len(t)
def m(x, size=None):
    im = Image.open(x).convert("L")
    if size and im.size != size: im = im.resize(size, Image.NEAREST)
    return np.asarray(im) > 127
def iou(a, b): u = (a | b).sum(); return float((a & b).sum() / u) if u else 1.0
out = {}
for name, d in [("mfpred", "$DIR"), ("step2_ref", "$UNION"), ("retrieval_nnmf2", "$R/CALVIN-EVALS/sge_goal_union_nnmf2/calvin_abcd_test_data")]:
    s = []
    for i, r in enumerate(t):
        gt = m(io.BytesIO(r["final_edit_region_mask"]["bytes"]))
        f = sorted(glob.glob(f"{d}/{i + 1}/final_edit_region_mask.*"))[0]
        s.append(iou(m(f, gt.shape[::-1]), gt))
    out[name] = float(np.mean(s))
print(json.dumps(out))
EOF

stage "2/4 Step 3 (released, default seed)"
for try in 1 2 3 4 5; do
  [ "$(count edited_image.jpg)" -eq $N ] && break
  wait_mem 25000
  (cd $GOAL_DIR && $GEN_PY local_flux_kontext_inference.py --data-dir $DIR --checkpoint-dir $CK/step3_goal_image \
    --skip-existing --low-vram) > $R/logs/fm_${METHOD}_goal.log 2>&1 || sleep 120
done
echo "goals: $(count edited_image.jpg)"
[ "$(count edited_image.jpg)" -eq $N ] || { echo "MF_EVAL_FAILED at Step 3"; tail -20 $R/logs/fm_${METHOD}_goal.log; exit 1; }

stage "3/4 rollouts ($N_SHARDS shards, same rows as run_eval_full.sh)"
source $R/eval_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd $R/gr_mg_ws
# Shards start one at a time once 3.5 GB is free; a crashed shard (e.g. OOM at load) is rerun from its first row.
for try in $(seq 1 10); do
  pids=()
  for ((i=0;i<N_SHARDS;i++)); do
    s=$((N*i/N_SHARDS)); e=$((N*(i+1)/N_SHARDS))
    [ -f $EVAL_OUT/shard_done_${s}_${e}.json ] && continue
    wait_mem 3500
    $EVAL_PY evaluate/eval_method.py --dataset_path $IN/task_D_D --ckpt_dir $IN/ckpts/gr_mg --epoch 47 \
      --config_path policy/config/train.json --mapping_json $IN/hf_calvin_mapping.json \
      --output_dir $EVAL_OUT --row_start $s --row_end $e --ep_len 360 --method_name $METHOD \
      --conditioning both --method_dir $R/CALVIN-EVALS/$METHOD > $EVAL_OUT/logs/shard_${s}_${e}_try$try.log 2>&1 &
    pids+=($!)
    sleep 90
  done
  [ ${#pids[@]} -eq 0 ] && break
  for p in "${pids[@]}"; do wait $p; done
  echo "[$(date '+%F %T')] rollout try $try: $(ls $EVAL_OUT/shard_done_*.json 2>/dev/null | wc -l)/$N_SHARDS shards done"
done
n=$(cat $EVAL_OUT/per_sample_*.jsonl 2>/dev/null | wc -l)
echo "$METHOD rows=$n"
[ "$n" -eq $N ] || { echo "MF_EVAL_FAILED: $n/$N rows"; exit 1; }

stage "4/4 CL1-5 table"
ln -sfn ../eval_$METHOD $R/eval_results/$METHOD
$EVAL_PY -I $AGG --chain_skeletons $IN/chain_skeletons.json --results_dir $R/eval_results \
  --methods $METHOD --out_csv $EVAL_OUT/table.csv --out_json $EVAL_OUT/table.json | tail -6
for d in eval_ground_truth eval_sge_goal_union_gtmf eval_$METHOD eval_sge_goal_union_nnmf2 eval_sge_goal_union_ier; do
  tail -n 1 $R/$d/table.csv
done
echo MF_EVAL_DONE
