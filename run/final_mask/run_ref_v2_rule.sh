#!/bin/bash
# Ref (sge_goal_union_ier: learned EVF-SAM M_i -> released FLUX Step 2 M_f -> released Step 3) with test-time colour
# naming, on the v2 mapping. The 43 push_into_drawer rows get the colour chosen by the start-image rule
# (colour_rule/rule.py; start image + robot_obs only) and the NAMED instruction goes to all three generators:
# EVF-SAM M_i, Step 2 M_f and Step 3 goal. The policy keeps the original instruction. Rows where the rule picks
# nothing keep Ref's existing masks and goal. Rows outside the 43 are skipped by eval_method.py.
# After the goal images exist, it also starts the full v2 re-eval of Ref (run/calvin/run_eval_v2.sh, detached).
# Launch detached: setsid nohup bash run/final_mask/run_ref_v2_rule.sh > run/logs/ref_v2_rule.log 2>&1 < /dev/null &
set -u
REPO=/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main
R=$REPO/run
GEN_PY=/home/sgeextn/.conda/envs/sgegen/bin/python
EVAL_PY=/home/sgeextn/.conda/envs/gate0/bin/python
CK=$R/ckpts/sge-goal-checkpoints/flux1-kontext-dev/calvin
FER_DIR=$REPO/sge_goal/mask_predictor/inference/flux_kontext_bridge_calvin
GOAL_DIR=$REPO/sge_goal/synthesis/inference/flux_kontext_bridge_calvin
IER_CKPT=$R/ier_training/evf_union/best.pt
SRC=$R/CALVIN-EVALS/sge_goal_union_ier/calvin_abcd_test_data
IN=$R/eval_inputs
V=ref_v2_rule
DIN=$R/CALVIN-EVALS/${V}_in/calvin_abcd_test_data   # original image + named instruction (input to EVF-SAM)
D=$R/CALVIN-EVALS/$V/calvin_abcd_test_data
N=43
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false PYTHONWARNINGS=ignore HF_HUB_ENABLE_HF_TRANSFER=0
stage() { echo; echo "===== [$(date '+%F %T')] $1 ====="; }
wait_mem() { while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt $1 ]; do sleep 60; done; }
mkdir -p $R/logs
cd $REPO

stage "1/5 input folders with rule-coloured instructions"
$GEN_PY - <<EOF
import json, os, re, shutil
mp = json.load(open("$IN/hf_calvin_mapping_v2.json"))["matches"]
rows = [m for m in mp if m["task"] == "push_into_drawer"]
assert len(rows) == $N, len(rows)
ch = {int(k): v["colour"] for k, v in json.load(open("$R/final_mask/colour_rule/test_choices.json")).items()}
pat = re.compile(r"\b(the|an|a) (object|block)\b")
log = {}
for m in rows:
    i = m["hf_row"]; c = ch[i]
    src, din, dst = f"$SRC/{i + 1}", f"$DIN/{i + 1}", f"$D/{i + 1}"
    orig = open(f"{src}/edit_instruction.txt").read().strip()
    os.makedirs(dst, exist_ok=True)
    if c is None:  # rule picked nothing: keep Ref's masks and goal
        named = orig
        for f in os.listdir(src):
            if not os.path.exists(f"{dst}/{f}"): shutil.copy2(f"{src}/{f}", dst)
    else:
        named = pat.sub(f"the {c} block", orig, count=1) if pat.search(orig) else f"push the {c} block into the drawer"
        os.makedirs(din, exist_ok=True)
        shutil.copy2(f"{src}/original_image.png", din)
        open(f"{din}/edit_instruction.txt", "w").write(named)
    open(f"{dst}/edit_instruction_orig.txt", "w").write(orig)
    open(f"{dst}/edit_instruction_named.txt", "w").write(named)
    log[i] = [c, orig, named]
json.dump(log, open("$R/final_mask/${V}_instructions.json", "w"), indent=1)
for i in list(log)[::6]: print(i, log[i])
EOF
[ $? -eq 0 ] || { echo PID_FAILED at folders; exit 1; }

stage "2/5 EVF-SAM M_i from named instructions"
wait_mem 12000
bash $R/predict_ier.sh --checkpoint $IER_CKPT --data-dir $DIN --out-dir $D --skip-existing > $R/logs/${V}_mi.log 2>&1
tail -3 $R/logs/${V}_mi.log
[ "$(ls $D/*/initial_edit_region_mask.jpg | wc -l)" -eq $N ] || { echo "PID_FAILED at M_i"; exit 1; }

stage "3/5 released Step 2 (FLUX) M_f from named instructions"
for try in 1 2 3 4 5; do
  [ "$(ls $D/*/final_edit_region_mask.jpg 2>/dev/null | wc -l)" -eq $N ] && break
  wait_mem 25000
  (cd $FER_DIR && $GEN_PY local_fer_mask_inference.py --data-dir $D --checkpoint-dir $CK/step2_final_mask \
    --skip-existing --low-vram) > $R/logs/${V}_mf.log 2>&1 || sleep 120
done
[ "$(ls $D/*/final_edit_region_mask.jpg | wc -l)" -eq $N ] || { echo "PID_FAILED at Step 2"; tail -20 $R/logs/${V}_mf.log; exit 1; }

stage "4/5 released Step 3 from named instructions, then restore the policy's instruction"
for try in 1 2 3 4 5; do
  [ "$(ls $D/*/edited_image.jpg 2>/dev/null | wc -l)" -eq $N ] && break
  wait_mem 25000
  (cd $GOAL_DIR && $GEN_PY local_flux_kontext_inference.py --data-dir $D --checkpoint-dir $CK/step3_goal_image \
    --skip-existing --low-vram) > $R/logs/${V}_goal.log 2>&1 || sleep 120
done
[ "$(ls $D/*/edited_image.jpg | wc -l)" -eq $N ] || { echo "PID_FAILED at Step 3"; tail -20 $R/logs/${V}_goal.log; exit 1; }
for d in $D/*/; do cp $d/edit_instruction_orig.txt $d/edit_instruction.txt; done
echo "goals: $N, instructions restored"

stage "5/5 rollouts on the v2 mapping (+ full Ref re-eval in the background)"
METHODS=sge_goal_union_ier AGG_METHODS="ground_truth sge_goal_union_gtmf sge_goal_union_mfpred sge_goal_union_ier" \
  MAX_JOBS=8 setsid nohup bash $R/calvin/run_eval_v2.sh > $R/logs/eval_v2_ref.log 2>&1 < /dev/null &
sleep 120
source $R/eval_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd $R/gr_mg_ws
OUT=$R/eval_v2/$V; mkdir -p $OUT/logs
RANGES="194:195 634:648 648:661 769:787 787:806"
for try in 1 2 3; do
  pids=()
  for rg in $RANGES; do
    s=${rg%:*}; e=${rg#*:}
    [ -f $OUT/shard_done_${s}_${e}.json ] && continue
    wait_mem 4000
    $EVAL_PY evaluate/eval_method.py --dataset_path $IN/task_D_D_v2 --ckpt_dir $IN/ckpts/gr_mg --epoch 47 \
      --config_path policy/config/train.json --mapping_json $IN/hf_calvin_mapping_v2.json \
      --output_dir $OUT --row_start $s --row_end $e --ep_len 360 --method_name $V \
      --conditioning both --method_dir $R/CALVIN-EVALS/$V > $OUT/logs/shard_${s}_${e}_try$try.log 2>&1 &
    pids+=($!)
    sleep 60
  done
  [ ${#pids[@]} -eq 0 ] && break
  for p in "${pids[@]}"; do wait $p; done
  echo "[$(date '+%F %T')] rollout try $try done"
done
echo "$V: $(cat $OUT/per_sample_*.jsonl | grep -vc skipped) rows rolled out"
echo PID_DONE
