#!/bin/bash
# Download the FLUX.1-Kontext-dev diffusers components (skips the 24 GB single-file checkpoint) into the default
# HF cache, then resume the oracle-colour test (masks already exist; it continues at Step 3).
cd /home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main
/home/sgeextn/.conda/envs/sgegen/bin/python - <<'PY'
import time, huggingface_hub as h
t = time.time()
p = h.snapshot_download("black-forest-labs/FLUX.1-Kontext-dev", max_workers=8,
    allow_patterns=["model_index.json", "scheduler/*", "text_encoder/*", "text_encoder_2/*", "tokenizer/*",
                    "tokenizer_2/*", "transformer/*", "vae/*"])
print(f"FLUX_FETCHED {p} in {(time.time() - t) / 60:.1f} min", flush=True)
PY
[ $? -eq 0 ] || { echo FLUX_FETCH_FAILED; exit 1; }
bash run/final_mask/run_pid_v2_oracle.sh
