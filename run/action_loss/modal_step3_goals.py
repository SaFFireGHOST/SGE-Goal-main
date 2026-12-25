"""
Stage B (plan_final_mask.md §0.7): released Step 3 goals for the cue head's training contexts, on Modal.

Same script, settings and package versions as the local run that made the va_val goals
(local_flux_kontext_inference.py, seed 5000, 10 steps; diffusers 0.36.0 / transformers 4.46.3 / torch 2.8.0 as in
run/final_mask/env_sgegen_pip_freeze.txt), but without --low-vram on an H100.
Uses volume ``sge-variant-a`` (FLUX.1-Kontext-dev in /vol/hf, released LoRA in /vol/released/step3_goal_image).
Upload the cases (start image, learned M_i, mfpred M_f, instruction) once, from the repo root:
    modal volume put sge-variant-a run/CALVIN-EVALS/al_train/mfpred/calvin_abcd_test_data /al_train/mfpred/calvin_abcd_test_data

Per-case seed = 5000 + index in the sorted case list, so --limit N (the first N cases, linked into a temp folder)
makes exactly the images the full run would, and the full run skips them (--skip-existing).
Usage:
    modal run run/action_loss/modal_step3_goals.py --limit 12     # timing
    modal run run/action_loss/modal_step3_goals.py --limit 3 --cases-dir /vol/al_check/calvin_abcd_test_data
        # parity: va_val mfpred cases without their goals, compared with the local goals
    modal run run/action_loss/modal_step3_goals.py                # all
GPU / timeout via env: AL_GPU (default H100), AL_TIMEOUT_H (default 4).
Fetch: modal volume get sge-variant-a /al_train/mfpred/calvin_abcd_test_data run/action_loss/stage_b/modal_dl/
"""

import os
import subprocess

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
GPU = os.environ.get("AL_GPU", "H100")
TIMEOUT_H = float(os.environ.get("AL_TIMEOUT_H", "4"))
VOL = "/vol"
R = "/repo"
CASES = f"{VOL}/al_train/mfpred/calvin_abcd_test_data"
GOAL_DIR = "sge_goal/synthesis/inference/flux_kontext_bridge_calvin"
FER_DIR = "sge_goal/mask_predictor/inference/flux_kontext_bridge_calvin"

app = modal.App("sge-action-loss")
vol = modal.Volume.from_name("sge-variant-a")
secret = modal.Secret.from_name("huggingface-secret")  # HF_TOKEN (FLUX.1-Kontext-dev is gated; weights are cached)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.8.0", "torchvision==0.23.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("diffusers==0.36.0", "peft==0.18.1", "transformers==4.46.3", "accelerate==1.15.0", "safetensors",
                 "sentencepiece", "protobuf", "pillow", "numpy", "scikit-image", "tqdm")
    .env({"HF_HOME": f"{VOL}/hf", "TOKENIZERS_PARALLELISM": "false", "PYTHONWARNINGS": "ignore"})
    .add_local_dir(os.path.join(REPO, GOAL_DIR), f"{R}/{GOAL_DIR}", ignore=["__pycache__"])
    .add_local_dir(os.path.join(REPO, FER_DIR), f"{R}/{FER_DIR}", ignore=["__pycache__"])
)


# The pipeline is loaded into CPU RAM first (~34 GB bf16: transformer + T5), hence 48 GiB.
@app.function(image=image, gpu=GPU, volumes={VOL: vol}, secrets=[secret], timeout=int(TIMEOUT_H * 3600), cpu=4,
              memory=49152)
def goals(limit: int = 0, cases_dir: str = CASES):
    CASES = cases_dir  # noqa: N806
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False)
    cases = sorted((d for d in os.listdir(CASES) if d.isdigit()), key=int)
    data_dir = CASES
    if limit:
        data_dir = "/tmp/subset"
        os.makedirs(data_dir, exist_ok=True)
        for c in cases[:limit]:
            os.symlink(f"{CASES}/{c}", f"{data_dir}/{c}")
    print(f"{len(cases)} cases on the volume, running {limit or len(cases)}", flush=True)
    cmd = ["python", "-u", "local_flux_kontext_inference.py", "--data-dir", data_dir,
           "--checkpoint-dir", f"{VOL}/released/step3_goal_image", "--seed", "5000", "--skip-existing"]
    try:
        subprocess.run(cmd, check=True, cwd=f"{R}/{GOAL_DIR}")
    finally:
        vol.commit()
        n = sum(os.path.exists(f"{CASES}/{c}/edited_image.jpg") for c in cases)
        print(f"goals on the volume: {n}/{len(cases)}", flush=True)


@app.function(image=image, gpu=GPU, volumes={VOL: vol}, secrets=[secret], timeout=int(TIMEOUT_H * 3600), cpu=4,
              memory=49152)
def masks(cases_dir: str, seed: int = 1000):
    """Released Step 2 final masks (final_edit_region_mask.jpg), as run/variant_a/run_pilot.sh does locally."""
    cases = sorted((d for d in os.listdir(cases_dir) if d.isdigit()), key=int)
    cmd = ["python", "-u", "local_fer_mask_inference.py", "--data-dir", cases_dir,
           "--checkpoint-dir", f"{VOL}/released/step2_final_mask", "--seed", str(seed), "--skip-existing"]
    try:
        subprocess.run(cmd, check=True, cwd=f"{R}/{FER_DIR}")
    finally:
        vol.commit()
        n = sum(os.path.exists(f"{cases_dir}/{c}/final_edit_region_mask.jpg") for c in cases)
        print(f"masks on the volume: {n}/{len(cases)}", flush=True)


@app.local_entrypoint()
def main(limit: int = 0, cases_dir: str = CASES, step: int = 3):
    """--step 3: goals (default); --step 2: released Step 2 masks for --cases-dir (RL round 1, plan §0.10)."""
    if step == 2:
        masks.remote(cases_dir)
    else:
        goals.remote(limit, cases_dir)
