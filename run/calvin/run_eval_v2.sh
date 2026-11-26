#!/bin/bash
# Re-evaluate on the rebuilt mapping (hf_calvin_mapping_v2.json, reset states task_D_D_v2, chains v2).
# Methods (env METHODS): default ground-truth goals, ground-truth M_f, ours (mfpred). Existing goal images; rollouts only.
# 8 shards per method (1087*i/8 split), a rolling queue of at most MAX_JOBS shards, each launched only when the
# shared GPU has MEM_MIN MiB free. Missing shards are retried. Results: run/eval_v2/<method>/, then chain table.
# Launch detached: setsid nohup bash run/calvin/run_eval_v2.sh > run/logs/eval_v2.log 2>&1 < /dev/null &
set -u
REPO=/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main
R=$REPO/run
IN=$R/eval_inputs
PY=/home/sgeextn/.conda/envs/gate0/bin/python
PARQUET=$(ls $R/calvin/hf_dataset/data/test-*.parquet | head -1)
OUTR=$R/eval_v2
METHODS=${METHODS:-"ground_truth sge_goal_union_gtmf sge_goal_union_mfpred"}
AGG_METHODS=${AGG_METHODS:-$METHODS}  # methods in the final chain table (all finished ones)
N=8; MAX_JOBS=${MAX_JOBS:-12}; MEM_MIN=${MEM_MIN:-5000}
source $R/eval_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
free_mem() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
cd $R/gr_mg_ws
for try in 1 2 3; do
  launched=0
  for m in $METHODS; do
    OUT=$OUTR/$m; mkdir -p $OUT/logs
    if [ $m = ground_truth ]; then GOAL="--hf_parquet_goal $PARQUET"; else GOAL="--method_dir $R/CALVIN-EVALS/$m"; fi
    for ((i=0;i<N;i++)); do
      s=$((1087*i/N)); e=$((1087*(i+1)/N))
      [ -f $OUT/shard_done_${s}_${e}.json ] && continue
      while [ $(jobs -rp | wc -l) -ge $MAX_JOBS ] || [ $(free_mem) -lt $MEM_MIN ]; do sleep 30; done
      echo "[$(date '+%F %T')] try $try launch $m $s-$e (free $(free_mem) MiB)"
      $PY evaluate/eval_method.py --dataset_path $IN/task_D_D_v2 --ckpt_dir $IN/ckpts/gr_mg --epoch 47 \
        --config_path policy/config/train.json --mapping_json $IN/hf_calvin_mapping_v2.json \
        --output_dir $OUT --row_start $s --row_end $e --ep_len 360 --method_name $m \
        --conditioning both $GOAL > $OUT/logs/shard_${s}_${e}_try$try.log 2>&1 &
      launched=$((launched+1))
      sleep 60  # let the shard load its models before measuring free memory again
    done
  done
  [ $launched -eq 0 ] && break
  wait
  echo "[$(date '+%F %T')] try $try finished ($launched shards)"
done
for m in $METHODS; do echo "$m: $(ls $OUTR/$m/shard_done_*.json 2>/dev/null | wc -l)/$N shards done"; done
cd $REPO
$PY downstream/calvin/gr_mg/evaluate/aggregate_chain_success.py --chain_skeletons $IN/chain_skeletons_v2.json \
  --results_dir $OUTR --methods $AGG_METHODS --out_csv $OUTR/chain_success_v2.csv --out_json $OUTR/chain_success_v2.json
echo EVAL_V2_DONE
