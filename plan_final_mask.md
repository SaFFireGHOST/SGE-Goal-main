# Plan, part 2: the final mask (Step 2) for SGE-Goal on CALVIN

Continues [`plan.md`](plan.md), whose §1–5 (learned `M_i`, Gate 0, Variant A contexts) still hold;
its §6–8 are superseded here. Last updated 2026-11-26.

**Summary.**
- **Corrected test mapping (§0, 2026-11-26).** The old HF-test → CALVIN mapping was wrong for most rows, so §1–§4's CL numbers
  are superseded. On the rebuilt mapping (CALVIN's task oracle confirms 95.8% of rows), CL1 / CL5:
  - ground-truth goals 89.33 / 67.24;
  - ground-truth `M_f` 87.86 / 55.42;
  - ours (`mfpred`) 85.65 / 54.58, or **86.66** CL1 with test-time colour naming of `push_into_drawer`.

  - Ref (EVF-SAM `M_i` + FLUX Step 2) 71.76 / 14.13, or 72.13 CL1 with colour naming.
  - Ours vs Ref at the action level: 46 better, 8 worse (p = 1e-7).

  Ours ties ground-truth `M_f` on clean rows, and the gap is in colour-free instructions.
- **The CL5 gap from ground-truth `M_f` to ground-truth goals (55 → 67) is mostly noise (§0.3).** CL-n multiplies
  CL1 rates over chain windows that are counted several times. Two clusters (6 rows) explain all of it, and
  intervals are about ±10. Ours' bad clusters (`close_drawer`, `push_blue_block_right`) are not explained by missed
  thin or far parts, loose masks or copying `M_i` (§0.4). At the action level ours ties ground-truth `M_f`.
- **Action-loss upper bound (§0.6, done 2026-12-03):** goal pixels optimised per context against GR-MG's loss on
  the demo actions raise success on our failing contexts (set F) from 0.40 (random change, same size) to 0.78
  (+0.39 [+0.26, +0.52]), close to the real end frame. On contexts where the real end frame fails (set G) they
  beat it: 0.55 vs 0.15. A 25 × 25 low-resolution δ does as well and JPEG keeps most of it. The changes are colour
  and texture washes over the arm, not moved objects, and the oracle uses the demo's own actions.
- **Learned cue (§0.7, done 2026-12-04):** a head trained on the demo-action loss without the demo. The image
  version learns nothing that transfers. The instruction-only version gives +0.032 [+0.005, +0.060] over ours on
  va_val, but only +0.028 [+0.000, +0.055] over a matched random change: a per-task cue, borderline.
- **Goal (set 2026-12-11):** predicted goal images with *higher* downstream success than ground-truth goals (same
  frozen policy, no demo at test time). Five routes compared; chosen: best-of-N upper bound first (§0.9). From existing
  rollouts, the best of 8 pipelines picked on one start state reaches ground truth (+0.013 [−0.030, +0.057]);
  a 4-start-state run is going.
- **Pipeline:** Step 1 learned `M_i` (EVF-SAM, test IoU 0.715) → Step 2 `M_f` (released FLUX-Kontext
  LoRA) → Step 3 goal image → frozen GR-MG.
- **The bottleneck is `M_f`:**
  - Step 2's `M_f` gives **62.74** CL1; ground-truth `M_f` gives **72.86**, close to the ground-truth-goal
    ceiling (73.51).
  - Step 2's masks are barely better than copying `M_i`.
- **What didn't work:**
  - Variant A (training the generators on policy success): no gain.
  - Fine-tuning Step 2: supervised and success-DPO gave no gain.
  - IoU-DPO: held-out IoU 0.340 → 0.369, but `va_val` success 64.0 vs Ref 64.2 (§3.2).
  - One-step masks: IoU 0.417, but `va_val` success 63.8 (§3.4).
  - `M_i` dropout alone: held-out IoU 0.340 → 0.354, but masks still ignore the instruction (§3.7).
  - Counterfactual Flow-DPO on 537 same-place pairs: pair accuracy stayed at chance, even on train pairs, and
    the language test didn't move (0.966) (§3.10). It can't fit even 16 pairs (§3.11).
- **midrop has no usable mapping from instruction to mask (§3.12).** Swapping the instruction moves
  sampled masks by 0.036 (1 − IoU) vs 0.54 for another seed. Stronger guidance (true CFG 4) triples that
  movement, but not toward the right mask.
- **Supervised counterfactual training can learn it, given enough updates (§3.13).** On 16 pairs, plain
  `--sft-cf` for 1000 updates: text shift 0.036 → 0.47, sampled cf hit 0.27 → 0.70 on the trained pairs and
  0.39 → 0.61 on 32 held-out pairs it never saw. Weighting the loss on the differing region didn't help.
- **Retrieval:** copying `M_f` from similar training tuples (tuned: **71.21** CL1) beats Step 2 and is not
  significantly below ground-truth `M_f` at CL1, though long chains stay well below it. It is CALVIN-only
  memorisation, a diagnostic, not a method.
- **Diagnosis:** Step 2 barely uses the instruction (§3.5). Opposite instructions give masks with IoU 0.975
  with the original, while real masks for opposite tasks differ a lot. The image and `M_i` drive the output,
  and the seed changes it far more than the text does. Sampling variance (§3.1) is a separate weakness.
- **At scale it failed (§3.14).** The same loss on all 537 pairs, 1000 updates: the instruction now moves the mask
  (text shift 0.05 → 0.30), but held-out cf hit is 0.47 (below chance), held-out IoU fell 0.340 → 0.306 and
  opposite-instruction agreement is 0.80 (bar < 0.7).
- **The deterministic `M_f` predictor works (§4, 2026-11-14).** Pilot checkpoint, no tuning on test: test `M_f`
  IoU 0.525 (retrieval 0.494, Step 2 0.341); `va_val` 80.8 vs Ref 64.2 (+16.7, CI +11.5, +21.8); CALVIN CL1
  **70.93** vs Ref 62.74 (p = 1e-8), tied with retrieval (71.21, p = 0.86), CL5 18.83 vs 13.64 retrieval and
  2.55 Ref. Unlike retrieval it is a learned, language-conditioned model, not memorisation.
- **Next (plan of 2026-11-11, §5):** stop fine-tuning FLUX Step 2. Replace it with a small language-grounded,
  non-generative `M_f` predictor (EVF-SAM based, BCE + Dice, single output, counterfactual pairs oversampled),
  after a label audit and a one-day go/no-go pilot; then adapt the policy to
  generated goals and try a success critic that picks among goal candidates. A perfect `M_f` beats retrieval by
  only 1.66 CL1, so the predictor must also show it handles wordings and combinations retrieval can't.

---

## 0. Corrected test mapping (v2) and re-evaluation (2026-11-24 → 26)

**Every CL number in §1–§4 uses the old HF-test → CALVIN mapping, which was wrong for most rows.** The numbers
below replace them for the methods re-run so far. Old numbers stay in §1–§4 for the record.

**Why it was rebuilt.** Ground-truth goals failed on rows where they shouldn't. The cause was the mapping, not the policy
(`run/final_mask/test_provenance.txt`, `gt_fail_debug.txt`, `gt_fail_rows.json`). The old mapping
(`build_hf_calvin_mapping.py`) compared each HF row only with the start and end frames of CALVIN's 1,011 language
windows, across all four recordings, so no row matched exactly.

**Mapping v2** (`run/calvin/build_mapping_v2.py` → `run/eval_inputs/hf_calvin_mapping_v2.json`; resets
`run/eval_inputs/task_D_D_v2/`; chains `run/calvin/build_chains_v2.py` → `chain_skeletons_v2.json`; checks
`run/calvin/mapping_v2_checks.txt`, `oracle_check_v2.{py,txt,json}`):
- **Source:** every frame of CALVIN-D validation (`iambestfeed/Calvin-D`, h5 `task_D_D/validation`, 42.5 GB,
  `run/calvin/fetch_d_val.sh`, `extract_d_val.py` → `run/calvin/d_val/`, gitignored). Each HF row
  (`episode_E_atomic_A`) is searched only in its own recording E.
- **Matching:** start = nearest frame to the HF original image; end = nearest frame to the HF edited image within the
  next 150 frames. RMSE on 64×64, final distances at 200×200.
- **Distances:** d_start median 7.6 (p90 8.2) vs old 22.2 (37.6). The resize and compression noise floor is 5.0–6.6.
- **What changed:** time order is kept for all 1083 consecutive atomics. 997 of 1087 start frames changed, and 277
  scored tasks.
- **Scored task:** the task of the instruction's CALVIN template. On the recorded start → end transition, CALVIN's
  task oracle confirms it for **1041 / 1087 (95.8%)** rows (old mapping: 986, 90.7%). The other 46 rows complete no
  task, because the step ends early. None completes a different task.
- **Structure:** rows are 64-frame windows shifted by one frame along the same action, about 15 per action. So
  there are about 99 real actions behind the 1,087 rows, and row-level p-values are optimistic.
- **Instructions are CALVIN's own templates** (`new_playtable.yaml`), not VLM output: exact matches for train
  21,998 / 22,000, validation 966 / 966, test 1087 / 1087. The paper generates instructions only for datasets
  without text (§3.1 step 5).

**Re-evaluation** (`run/calvin/run_eval_v2.sh`, env `METHODS`; existing goal images, rollouts only; GR-MG epoch 47,
`--conditioning both`; results `run/eval_v2/<method>/`, `chain_success_v2.{csv,json}`; log `run/logs/eval_v2.log`):

| Goal images | `M_i` | `M_f` | CL1 | CL2 | CL3 | CL4 | CL5 |
|---|---|---|---|---|---|---|---|
| Ground-truth goals | – | – | 89.33 | 84.65 | 76.52 | 71.08 | 67.24 |
| `sge_goal_union_gtmf` | learned | ground truth | 87.86 | 78.53 | 68.12 | 60.94 | 55.42 |
| `sge_goal_union_mfpred` (ours) | learned | predictor | 85.65 | 79.76 | 70.87 | 62.08 | 54.58 |
| ours + colour rule (§0.1) | learned | predictor | **86.66** | 79.76 | 70.87 | 62.08 | 54.58 |
| ours + colour rule, also into `M_i` (§0.2) | learned | predictor | 86.48 | 79.76 | 70.87 | 62.08 | 54.58 |
| `sge_goal_union_ier` (Ref) | learned (EVF-SAM) | released Step 2 (FLUX) | 71.76 | 47.53 | 31.36 | 21.58 | 14.13 |
| Ref + colour rule (§0.2) | learned (EVF-SAM) | released Step 2 (FLUX) | 72.13 | 47.17 | 30.88 | 20.97 | 13.60 |

- **Colour rows in chains.** 11 of the 43 `push_into_drawer` rows sit in chain clusters: row 194 in chains 0–2, and
  rows 634–651 in chain 9. For ours none of them changed, so CL2–5 stayed the same. For Ref, rows 194 and 637
  flipped, so its CL2–5 move by up to 0.6. (`run/eval_v2/chain_success_v2_colourrule.csv` has both colour variants.)
- **Ours vs Ref** (`run/final_mask/ref_v2_rule_summary.json`):
  - CL1 85.65 vs 71.76: rows 215 vs 64 (p = 3e-20); actions 46 better, 8 worse, 24 tied (sign test p = 1e-7).
  - CL5 54.58 vs 14.13.
  - Ground-truth `M_f` vs Ref: actions 46 / 10 (p = 1e-6).
- **`sge_goal_union_gtmf` is the paper's setup.** The authors confirmed that the paper's 73.1 uses ground-truth
  `M_i` and `M_f`, with only the goal image generated.
- **Clean vs ambiguous** (`run/eval_v2/cl1_breakdown_v2.txt`). Ambiguous = the instruction names no colour while two
  or more blocks are visible (`split_clean_ambiguous.{py,json,txt}`).

  | CL1 | All (1087) | Clean (916) | Ambiguous (171) |
  |---|---|---|---|
  | Ground-truth goals | 89.33 | 92.36 | 73.10 |
  | Ground-truth `M_f` | 87.86 | 91.16 | 70.18 |
  | Ours | 85.65 | 91.27 | 55.56 |

  - **Clean rows:** ours ties ground-truth `M_f` (56 vs 55 wins, p = 1).
  - **Ambiguous rows:** the whole gap is here (11 vs 36, p = 0.0003), and 22 of the 26 missing rows are
    `push_into_drawer`.
  - **Action level** (78 actions, 881 rows, mean per action, sign test): ours vs ground-truth `M_f` is better on 18,
    worse on 11, p = 0.27. Ours vs ground-truth goals: 12 / 13, p = 1.
- **Remaining gap is at long chains, and every method has it.** Ground-truth `M_f` → ground-truth goals at CL5 is
  55.4 → 67.2, and ours is already at ground-truth `M_f`. So the next lever is Step 3 or `M_i`, not `M_f`.
  Not diagnosed yet.
- **Step 3 is not fully deterministic.** 4 of 41 rows flipped between two runs with identical instructions, which
  is about ±4 rows of noise on 43.

### 0.1 Test-time colour naming for `push_into_drawer`

- **Why naming any block is enough.** CALVIN's `push_into_drawer` check (`calvin_env/envs/tasks.py:201`) is given
  `[block_red, block_blue, block_pink]` and succeeds if **any** of them:
  - starts touching only the table top,
  - ends touching `drawer_link`,
  - and the robot touches it neither at the start nor at the end.

  The colour-free instruction is the problem: the mask and goal hedge between blocks. Naming one block lets them
  commit to it.
- **Rewrite.** `\b(the|an|a) (object|block)\b` → `the {c} block`; otherwise `push the {c} block into the drawer`.
  - The named instruction goes to the generators only; the policy keeps the original.
  - No retraining: the predictor is unchanged.
- **The rule** (`run/final_mask/colour_rule/rule.py`; start image + `robot_obs` only, no future information).
  - **How it sees blocks:** colour segmentation of the 200×200 static image. Block centroids are back-projected
    with CALVIN's static camera (fov 10; projection error on blocks has median 1.2 px).
  - **It drops:**
    - blocks under 30 px;
    - blocks already in the drawer (table y < −0.20);
    - blocks held by the gripper (width < 0.06 and centroid within 12 px of the projected TCP);
    - the upper block of a stack.
  - **It picks:** the remaining block nearest to the gripper, or nothing.
- **Calibration** (`colour_rule/calib.py` → `calib_rows.json`): 1,225 non-test frames from the h5, at least 300
  frames from any test window.
  - 1,047 valid picks, 31 invalid, 147 none.
  - On the test rows (`apply_test.py` → `test_choices.json`) it matches the oracle colour on 41 / 43. Row 782 picks
    pink (oracle blue); row 792 picks nothing (pink under 30 px).
- **Results on the 43 rows** (`run/final_mask/run_pid_v2_{oracle,rule}.sh`, `run_pid_v2_colour.sh`,
  `colour_rule/run_all_colours.sh`; `pid_v2_*_summary.json`; `colour_rule/rules_compare.txt`; figure
  `mask_examples/pid_rule/push_scenes.png`):
  - original instruction 16;
  - oracle colour (the block that actually moved, from the recorded end state; future information) 29;
  - **rule 27**.
  - Ours with the rule swapped in: CL1 85.65 → **86.66** (`run/eval_v2/sge_goal_union_mfpred_colourrule/`,
    `chain_success_v2_colourrule.csv`).
- **Comparing rules.** All three colours were run on every row, and each rule is scored from those runs:

  | Rule | Success / 43 | Valid pick, non-test |
  |---|---|---|
  | Original instruction | 16.0 | |
  | Random visible block (expected) | 25.5 | 63.5% |
  | Largest visible block | 24.0 | 53.2% |
  | Nearest gripper | 27.0 | 61.7% |
  | + not in drawer | 27.0 | 75.4% |
  | + not held | 28.0 | 89.4% |
  | **+ not stacked (chosen)** | **28.0** | **96.8%** |
  | Nearest drawer, same exclusions | 28.0 | 98.2% |
  | True colour (future information) | 28.0 | |
  | Best colour per row (upper bound) | 34.0 | |
  | Ground-truth `M_f` | 39.0 | |
  | Ground-truth goals | 43.0 | |

  - Committing to any block gives most of the gain.
  - The 43 rows can't separate the sensible rules: about 4 rows of the difference are Step 3 noise. The chosen rule
    is kept for its non-test validity.
  - The remaining 34 → 39 gap is in where the predictor places `M_f`, not in the colour.
- **Not done:** colour-naming the ambiguous *training* instructions and retraining the predictor. The other ambiguous
  tasks (`place_in_drawer`, `stack_block`, `unstack_block`, `place_in_slider`) gain less, because ours already
  roughly matches ground-truth `M_f` there:

  | Task (ambiguous test rows, successes) | Ours | Ground-truth `M_f` |
  |---|---|---|
  | `push_into_drawer` (of 42) | 16 | 38 |
  | `place_in_drawer` | 13 | 17 |
  | `stack_block` | 16 | 17 |
  | `place_in_slider` | 16 | 14 |
  | `unstack_block` | 34 | 34 |

### 0.2 Ref with colour naming (done, 2026-11-26)

`run/final_mask/run_ref_v2_rule.sh`, log `run/logs/ref_v2_rule.log`.
- **Pipeline:** the same rule colours. The named instruction goes to **all three generators**:
  - learned EVF-SAM `M_i` (`run/ier_training/evf_union/best.pt`, via `run/predict_ier.sh`);
  - released FLUX Step 2 `M_f`;
  - released Step 3.

  The policy keeps the original instruction, and row 792 (no pick) keeps Ref's goal. Outputs
  `run/CALVIN-EVALS/ref_v2_rule/`, `run/eval_v2/ref_v2_rule/`, `run/final_mask/ref_v2_rule_instructions.json`.
- **Same run:** the full v2 re-eval of Ref (`METHODS=sge_goal_union_ier`, log `run/logs/eval_v2_ref.log`).
  - Timing: generation for the 43 rows took 10:56 → 11:09 (`M_i` 1 min, Step 2 7 min, Step 3 5 min).
  - The 43-row rollouts finished at 12:04, and the full Ref re-eval at 15:22 (about 4 h, 8 shards).
- **Results on the 43 rows:**

  | Method | Red (12) | Blue (15) | Pink (15) | No pick (1) | Total / 43 |
  |---|---|---|---|---|---|
  | Ref, original instruction | 11 | 8 | 8 | 1 | 28 |
  | **Ref + colour (all three generators)** | 12 | 8 | 11 | 1 | **32** |
  | Ours, original instruction | 12 | 3 | 1 | 0 | 16 |
  | Ours + colour (`M_f` and Step 3 only) | 12 | 4 | 11 | 0 | 27 |
  | Ours + colour (all three generators, as Ref) | 12 | 2 | 11 | 0 | 25 |
  | Ground-truth `M_f` | 12 | 11 | 15 | 1 | 39 |
  | Ground-truth goals | 12 | 15 | 15 | 1 | 43 |

  - Ref + colour vs Ref: 11 wins, 7 losses (p = 0.48), so not significant on 43 rows with about ±4 rows of Step 3
    noise. Ref + colour CL1 is 71.76 → 72.13.
  - **Without colour, Ref beats ours on these rows (28 vs 16).** FLUX Step 2 hedges less on colour-free
    `push_into_drawer` instructions than our predictor does. With colour the gap narrows (32 vs 27), and the two
    runs differ in whether `M_i` got the colour too.
  - **Ours with the colour also in `M_i`** (`run/final_mask/run_pid_v2_rule_mi.sh`, 2026-11-28; it waited about 11 h
    for GPU memory):
    - 25 / 43, vs 27 with `M_f` and Step 3 only: 2 wins, 4 losses (p = 0.69), so no difference.
    - Vs Ref + colour: 4 wins, 11 losses (p = 0.12).
    - CL1 86.48. CL2–5 are unchanged, because none of the chain rows changed.
    - **Colouring `M_i` doesn't matter for ours.** The whole difference from Ref + colour is the blue scene (2 vs 8 of
      15).
  - **Blue rows** (scene 769–785: pink held, blue pushed) are hard for every generated `M_f`: 8 / 15 at best vs 11
    for ground-truth `M_f`.
  - Over all 1087 rows, ours stays far ahead of Ref (85.65 vs 71.76 CL1).
- **Difference from §0.1:** ours kept `M_i` from the original instruction and named only `M_f` and Step 3. The matched
  run (colour also into `M_i`) is below; it changes nothing.
- **Not re-run on v2:** retrieval (`nnmf2`, by choice: CALVIN-only memorisation) and the training-free
  `sge_goal`.
- **FLUX cache:** `~/.cache` was recreated around 2026-11-24, which wiped the FLUX.1-Kontext-dev cache and the HF
  login. The model was downloaded again (42 min; `run/final_mask/fetch_flux_then_pid.sh`) after logging in.

### 0.3 CL5 gap diagnosis: a few clusters, double-counted windows, and noise (2026-11-27)

`run/eval_v2/cl5_diag/cl5_diag.py` → `cl5_diag.txt`, `cl5_clusters.json`; image sheets `sheet.py` →
`cl5_cluster_{21,26,6,73}.png`. Uses the existing v2 results only.

- **CL-n is not a multi-step rollout.** `aggregate_chain_success.py` takes a size-weighted mean, over length-n sliding
  windows of chain skeletons, of the product of per-cluster success counts. So it depends only on single-step (CL1)
  rates. Error does not build up along a chain; a weak cluster is just multiplied in many times.
- **Skeletons share tails, so windows repeat.** The chain definition is the original `build_chains` one.
  - Clusters 21–28 sit in 5–6 of the 22 skeletons, and identical windows (e.g. 21→22→23→25→26) are counted up to
    5 times. That's 68 five-step windows, of which 37 are unique.
  - Cluster 21 (`move_slider_left`) is in 22 of them.
- **The gap is a few clusters.** Giving one cluster the ground-truth-goal rate:
  - Ground-truth `M_f`: fixing cluster 21 (3 rows) gives 55.42 → 62.60. Adding cluster 26 (`push_red_block_right`,
    3 more rows) gives **69.07, above ground-truth goals (67.24)**.
  - Ours: cluster 21 (5 rows) gives 54.58 → 66.35. Adding cluster 6 (`close_drawer`, 11 rows) gives 69.96.
  - One row of cluster 21 moves ground-truth goals' CL5 by 2.3 points.
- **CL5 is noisy.** Bootstrapping rows within clusters (1000 draws, 95% intervals), and before counting Step 3 noise:

  | Method | CL5 | 95% interval |
  |---|---|---|
  | Ground-truth goals | 67.24 | 58.7 – 75.1 |
  | Ground-truth `M_f` | 55.42 | 44.0 – 66.4 |
  | Ours | 54.58 | 45.3 – 63.7 |

- **Unique windows** (sensitivity; report it next to the original definition):

  | Unique windows (all / unique) | Ground-truth goals | Ground-truth `M_f` | Ours | Ref |
  |---|---|---|---|---|
  | CL2 (114 / 64) | 79.24 | 74.51 | 74.01 | 46.73 |
  | CL3 (92 / 49) | 67.51 | 61.98 | 62.01 | 28.38 |
  | CL4 (78 / 42) | 59.19 | 52.58 | 50.11 | 17.24 |
  | CL5 (68 / 37) | 53.59 | 46.26 | 40.69 | 11.42 |

  The ranking is unchanged and Ref stays far behind, but ours falls 5.6 below ground-truth `M_f` at CL5. The reason
  is that cluster 21's weight shifts.
- **What the images show:**
  - **Ours, `close_drawer` (cluster 6, 3 of 15 vs 14 of 15 for ground-truth `M_f`).** Our `M_f` covers the arm but
    not the drawer front, so Step 3 leaves the drawer open. Ref fails the same way (2 of 15).
  - **Ours, `push_blue_block_right` (cluster 73, 1 of 15 vs 12 of 15; CL1 only, in no 5-window).** Our `M_f`
    covers the arm but not where the block ends up, so Step 3 erases the block.
  - **Shared pattern for ours (first impression):** an arm-shaped blob that misses a moved part away from the arm
    (drawer front, slider door, a pushed block). **§0.4 tested this, and it is not the cause.**
  - **Ground-truth `M_f`, `push_red_block_right` (cluster 26, 11 of 15; ours 15 of 15).** The ground-truth masks
    here are fragmented, and on row 380 they cover nearly the whole image. So ground-truth `M_f` is a noisy label,
    not a clean ceiling.
  - **`move_slider_left` (cluster 21; ground-truth goals and Ref 15 of 15, ground-truth `M_f` 12, ours 10).** Step
    3 paints a spurious coloured block at the gripper, even with ground-truth `M_f`. Ours also misses the slider
    door strip that the ground-truth and Ref masks include.
- **Conclusion.**
  - The CL5 gap from ground-truth `M_f` to ground-truth goals is not a systematic Step 3 or `M_i` weakness. It is
    mostly 6 rows on heavily reused clusters, and the difference is within noise.
  - No retraining is justified by it.
  - For the paper: report CL5 with intervals and the unique-window variant, and lead with CL1 plus the
    action-level tests.
  - The arm-only-mask lead was tested in §0.4 and is not a systematic cause.

### 0.4 Our failing clusters: not missed parts, not loose masks, not copying `M_i` (2026-11-30)

`run/final_mask/far_mask/`. Question from §0.3: does our `M_f` fail on clusters 6 (`close_drawer`), 21
(`move_slider_left`) and 73 (`push_blue_block_right`) because it misses moved parts away from the arm?

- **Far recall on test** (`far_recall.py` → `far_recall_test.{txt,json}`). "Far" means ground-truth `M_f` pixels more
  than 8 px from the learned `M_i`; 694 rows have more than 1% of such pixels.
  - Ours recovers 0.50 of the far region and Ref 0.23. Ours under-predicts it: area outside `M_i` 0.029 vs 0.036 in
    the ground truth.
  - On the 91 rows where ours fails and ground-truth `M_f` succeeds, far recall is 0.26 (0.52 elsewhere).
  - Rows with far recall < 0.25: ours 0.78 vs ground-truth `M_f` 0.88.
- **Threshold, on validation** (`probs.py` saves probability maps locally in `probs_{val,test}.npz`; `sweep_val.py`
  → `sweep_val.{txt,json}`):
  - A lower threshold, globally or only away from `M_i`, raises far recall (0.55 → 0.61 at 0.3) but lowers far
    precision. IoU moves by at most +0.003.
  - The predictor does find the far region (median max probability inside it 0.98) but under-segments it.
- **`M_i`'s thin parts, on validation** (`union_val.py` → `union_val.{txt,json}`): adding `M_i` or its thin
  structures lowers IoU (0.532 → 0.475 / 0.524), in every task.
- **Probability maps** (`prob_examples.png`): smooth blobs. Thin bars (drawer handle, slider strip) are dropped.
  Some ground-truth labels include static handles (row 883), so part of the "miss" is label noise.
- **Oracle test on the 45 rows of clusters 6, 21 and 73** (`run_mask_oracle.sh`, `mask_oracle_summary.json`,
  `mask_oracle_goals.png`; uses ground truth, diagnosis only; Step 3 and rollouts as usual; 2026-11-30, 16:41 →
  17:31):

  | Variant | `close_drawer` | `move_slider_left` | `push_blue_block_right` | Total / 45 |
  |---|---|---|---|---|
  | Ours | 3 | 10 | 1 | 14 |
  | Ours + the ground-truth parts it missed (`mfo_recall`) | 5 | 8 | 1 | 14 (10 / 10 vs ours) |
  | Ours trimmed to within 8 px of the ground truth (`mfo_prec`) | 8 | 8 | 4 | 20 (13 / 7, p = 0.26) |
  | Ground-truth `M_f` | 14 | 12 | 12 | 38 |

  **Adding the missed parts does nothing. Trimming helps a little, not significantly.**
- **Copying `M_i`** (`copy_mi.py` → `copy_mi_test.{txt,json}`):
  - Ours is closer to `M_i` than the ground truth is (IoU 0.43 vs 0.34).
  - But rows where ours copies `M_i` (closer to `M_i` than to the ground truth by more than 0.1, while the arm
    really moves) succeed *more*: 132 rows, ours 0.86 vs ground-truth `M_f` 0.72.
  - Only 9 of the 91 lost rows are copy rows. `close_drawer` and `push_blue_block_right` have none.
- **Conclusion:**
  - The bad clusters come from no single mask property we can name: not recall, precision, thin parts or copying.
  - The 15 rows of a cluster are shifted windows of one action with nearly identical inputs, so a cluster is
    effectively one observation. Ours loses some actions and wins others (e.g. cluster 26, `push_red_block_right`,
    15 vs 11).
  - At the action level ours ties ground-truth `M_f` (18 better, 11 worse, p = 0.27), and on clean rows at CL1
    (91.27 vs 91.16).
  - The only systematic gap left is colour-free instructions (§0, §0.1). No predictor change is justified by these
    clusters.
- **Training-label check, inconclusive** (`label_noise.py` → `label_noise.{txt,json}`, 3,000 train rows): 25% of a
  ground-truth `M_f` covers unchanged pixels. But "changed" pixels also include the area the arm leaves, so this
  doesn't measure label noise cleanly.

### 0.5 Colour-named retraining of the predictor: done, negative (2026-11-30 → 12-01)

- **Why:** the only systematic gap left is colour-free instructions (§0.1, §0.4). The predictor never saw a colour in
  a `push_into_drawer` training instruction, so even with the right colour it places `M_f` worse than ground truth
  (27/43 with the rule, 34/43 with the best colour per row, ground-truth `M_f` 39/43). Upside is small: at most about
  +1.1 CL1 from the push rows.
- **Stage 0, relabel (done)** (`run/final_mask/colour_retrain/relabel.py` → `named_{train,validation}.json`,
  `relabel.txt`, `relabel_sheet.png`):
  - Rows: the 3,036 colour-free block instructions in train with two or more blocks visible
    (`ambiguous_train.json`). The colour is that of the block that changes most between the start and goal images.
  - Named 2,594; the 442 with no clear moved block keep their instruction. Validation: 122 of 136 named.
  - The rewrite (`named.py`) is shared with test time: `the [grasped|stacked|top] object/block` → `the ... {c} block`,
    else a template per family. On the 42 test push rows with a rule colour it reproduces the instructions already
    used at test time exactly.
  - Check: on the 43 test push rows the image-derived colour matches the true colour on all 27 where it is clear,
    none wrong, 16 unclear. The 48-row sheet looks right.
- **Stage 1, wrapper (done):** `colour_retrain/train_named.py` runs the unchanged `train_mf_predictor.py` and swaps
  in the named instruction with probability 0.5 each time a relabelled row is drawn, using its own per-worker RNG.
  Counterfactual pairs and validation keep the original instructions. CPU check: 50% named, other rows untouched;
  10-step GPU smoke run passed (`run/_smoke_v2/`).
- **Stage 2, training (done 2026-12-01 02:09):** `colour_retrain/run_mf_colour.sh` → `run/final_mask/training/mfpred_colour/`,
  the pilot's recipe (14,888 rows, 2 epochs = 4,382 steps, seed 0, init `evf_union/best.pt`). Launched
  2026-11-30 22:01, about 6 h. Logs `run/logs/fm_mf_colour.log`, `run/logs/fm_mf_train_mfpred_colour.log`.
- **Checks queued by** `colour_retrain/run_after_training.sh` (log `run/logs/colour_checks.log`): Check A
  (`check_a.py` → `check_a.{txt,json}`), then Check B (`run_check_b.sh`) only if A passed. Both were dry-run first.
- **Training curve:** validation IoU 0.531 at the end (pilot 0.532); language test close-agreement 0.78 (pilot 0.778),
  held-out cf hit 0.648 (pilot 0.62). Same as the pilot on everything the trainer measures.
- **Check A: failed, so Check B did not run** (IoU at threshold 0.5, colour − pilot, paired bootstrap 95% CI):

  | Set | n | Pilot | Colour-trained | Diff |
  |---|---|---|---|---|
  | Validation, all | 966 | 0.532 | 0.531 | −0.001 [−0.004, +0.002] |
  | Validation colour-free rows, original instruction | 122 | 0.495 | 0.491 | −0.004 |
  | Same rows, colour named | 122 | 0.423 | **0.496** | **+0.074** [+0.050, +0.099] |
  | Test, all (original instructions) | 1087 | 0.525 | 0.522 | −0.004 [−0.006, −0.001] |
  | Test push rows, original instruction | 43 | 0.363 | 0.387 | +0.024 [+0.003, +0.044] |
  | Test push rows, rule colour named | 43 | **0.479** | 0.432 | **−0.048** [−0.070, −0.023] |

- **What it means:**
  - The new predictor learned to *tolerate* colour names, not to *use* them. On validation, naming the colour no
    longer hurts (the pilot drops 0.495 → 0.423 when named; the new one stays at 0.491 → 0.496), but naming doesn't
    help either. By family, colour-named vs original for the new predictor: push 0.467 / 0.460, stack 0.475 / 0.453,
    place in drawer 0.442 / 0.440, slider 0.593 / 0.593, unstack 0.501 / 0.506.
  - So the pilot's test-time gain from naming (push rows 0.363 → 0.479, and 16 → 27 successes) came from its
    out-of-distribution reaction to an unseen colour word: it shrinks the mask to the arm region and drops the
    drawer-floor blob (§4). Training on colour names removes that reaction, so the named test masks get worse
    (worse on 28 of 43 rows, better on 6).
  - Likely reason: the colour is almost redundant in training. `M_i` already covers the gripper and the block it
    touches, so the target barely depends on the colour word and there is no pressure to ground it. A fix would need
    pairs where only the colour word changes the target (same image, different block), which the data doesn't have.
- **Recommendation:** keep the pilot predictor with the test-time colour rule (CL1 86.66). The colour-trained checkpoint
  (`run/final_mask/training/mfpred_colour/`) is not used further.

### 0.6 Plan: upper bound for an action loss on the goal image (2026-12-01; done 2026-12-03: room exists, all checks pass)

**Question.** Can a loss on the frozen policy's *actions* make a goal image better? This is the proposal's §4.2 idea.
- A-dense tried it (§2) and lost 5.7 on `va_val`, but with no control run, only low-noise estimates built from
  the true end frame, and on Step 3.
- As the proposal wrote it, `L_beh` matches the policy's actions on the real end frame, so its ceiling is
  ground-truth goals. On v2 that is a gain of at most 2.7 CL1.
- Matching the **demonstration's** actions has no such ceiling. That is the version tested here.

**Test.** Skip the generator: optimise the goal image's pixels directly against GR-MG's training loss on the
context's own demonstration, then run rollouts.
- It uses the very context's demo actions, so it is an **oracle upper bound**, not a method.
- If even this doesn't beat a random change of the same size, no generator trained with this loss can, so stop
  generator-side action losses and go policy-side (§5.2).
- If it passes, it only shows there is room. Whether a generator learns it across contexts is the next experiment.

**Measured 2026-12-01** (`mem_probe`, synthetic inputs, GPU shared with another user's job at 100%): GR-MG
frozen, gradient to the goal pixels: weights 0.87 GB; batch 2 → 2.1 GB peak, 0.89 s/step; batch 4 → 3.2 GB,
0.74 s/step; batch 8 OOM in the ~6 GB left free. Fits locally; no Modal.

**Contexts** (`va_val`, existing rollouts: ours = `run/final_mask/mfpred_val/`, ground truth = `run/variant_a/val/`,
perturb 0 only):

| Set | Definition | n |
|---|---|---|
| F | ours fails 1 or 2 of 2 starts, ground-truth goal succeeds | 44 (22 + 22) |
| G | ground-truth goal fails | 43 (ours 0 / 1 / 2 of 2: 18 / 13 / 12) |
| S | ours 2 of 2 and ground truth succeeds; random 20 of 213 | 20 |

**Variants** (all paired: same 2 start states per context as `eval_contexts.py`):
- `po_demo_mask` (main): start from our goal; target = demo actions; only pixels inside
  D = dilate(`M_i` ∪ `M_f`, 8 px) may change, which is what Step 3 can change under its static loss.
- `rand_mask` (control): our goal plus smooth random noise inside D, with the same L2 change as `po_demo_mask`
  for that context. It is needed because 13% of outcomes flip under tiny perturbations (§2).
- `po_demo_mask_jpg`: `po_demo_mask` saved as JPEG q90 (set F only). If the gain vanishes, the optimised goal is
  an adversarial pattern, not a better scene (proposal F5).
- `gt` at perturb 1 (missing so far), so the ground truth has both start states too.
- Stage B, only if Stage A passes or is unclear:
  - `po_beh_mask`: same as the main variant, but the target is the policy's actions under the ground-truth goal
    (proposal `L_beh`). This separates the choice of target from the optimisation.
  - `po_demo_gt`: start from the real end frame, inside D. Can an action-optimised goal beat the real end frame?
  - `po_demo_free`: whole image, no mask. Measures how much adversarial room the policy has.

**Optimisation** (`po_goal.py`):
- Goal x = clamp(x0 + D ⊙ δ, 0, 1) at 200×200, the policy's input size.
- Adam on δ, lr 2e-3, 200 steps, batch 4 = windows × the existing `augment` (brightness, contrast, blur, shift),
  so the result can't depend on exact pixels.
- Loss = GR-MG's own training loss: SmoothL1 on arm actions + 0.01 × BCE on gripper, with style vector 0 as at
  test time (`train.json`: `gripper_loss_ratio` 0.01).
- Targets come from `robot_obs` by `calvin_dataset.py`'s formula: delta in the end-effector frame,
  `ACTION_POS_SCALE` 50, `ACTION_ROT_SCALE` 20, gripper of the next state, invalid past the demo's end masked.
- One window per context is held out. Keep δ at the best held-out-window loss.
- Save `edited_image.png` at 200×200, the only edited image in its folder: the loader takes `.jpg` before `.png`
  (`eval_method.py`) and passes 200×200 through unresized. Check the round trip: at most 1/255 after uint8.

**Stages:**
0. **Demo frames.** `d_train` stores images only for 2 windows per demo (frames 32–51 of 64), which leaves out the
   approach phase. Render every frame of the 107 contexts by resetting the env to each frame's
   `robot_obs` / `scene_obs` (replay is faithful for start states: plan.md §5). Check against the stored frames,
   bar below 1/255 mean. Use windows ending every 4 frames (~13 per context). If rendering fails, fall back to the
   2 stored windows and say so.
1. **Loss check, no rollouts (~30 min).** On all 300 `va_val` contexts, the demo-action loss for the
   ground-truth goal, ours, a black goal (text only) and another context's ground-truth goal.
   - Bars: ground truth < ours < black on average, and the per-context gap (ours − ground truth) predicts
     ours' failures (logistic coefficient > 0, CI excluding 0).
   - If black ≈ ground truth, the actions barely depend on the goal under this loss: stop.
2. **Optimise** `po_demo_mask` for 107 contexts (~200 × 0.75 s each, ~4.5 h on the shared GPU), then build
   `rand_mask` and the JPEG copies. Log train and held-out window loss, ‖Δ‖, the changed area, and a contact sheet.
3. **Rollouts, Stage A.** `po_demo_mask` and `rand_mask` on all 107 contexts × 2 starts (428), JPEG on F (88),
   `gt` perturb 1 (107), about 620 rollouts in total. Measure shard memory first; with ~6 GB free that's probably
   2–3 shards, ~4–7 h.

**Decision** (paired, bootstrap over contexts):

| Outcome | Reading | Next |
|---|---|---|
| On F, `po_demo_mask` − `rand_mask` ≥ +15 with CI > 0, it recovers ≥ half of the gap from ours to ground truth on F, the JPEG copy keeps most of it, and S loses ≤ 3 | room for a generator-side action loss | Stage B, then Step 3 trained with the demo-action loss **plus a control run with the same settings and no action loss**, goals from sampled images; Modal run under $30 with a timing run first |
| On G, `po_demo_mask` clearly > `rand_mask` | action-optimised goals beat the real end frame on some contexts: the ceiling claim (proposal H4) is alive | report with images and the faithfulness checks |
| Gain only without JPEG, or only in `po_demo_free` | adversarial room, not better scenes | write up as the faithfulness result; don't train a generator for it |
| `po_demo_mask` ≈ `rand_mask` on F | no room against frozen GR-MG, even with an oracle | stop generator-side action losses; policy-side (§5.2, Idea 2A) |

**Files** (new, under `run/action_loss/`): `make_sets.py` (F, G, S → `sets.json`), `render_demo_frames.py`, `demo_windows.py`,
`loss_check.py`, `po_goal.py`, `run_ub.sh` (stages, resumable, as `run_val_eval.sh`), `analyze_ub.py`. Goal folders go in
`run/CALVIN-EVALS/va_val/<variant>/`, results in `run/action_loss/ub/`. Reuses `sge_goal/variant_a/behavior_loss.py`
(`load_grmg`, `policy_actions`, `augment`) and `run/variant_a/eval_contexts.py`.

**Time:** about 1 day of code, then ~12 h of compute on the shared A6000 (overnight). No Modal cost.

**Stage 0 result (2026-12-01, done).** `make_sets.py` → `sets.json`: F 44, G 43, S 20 (drawn from 213).
`render_demo_frames.py` rendered all frames of the 300 `va_val` demos (`run/action_loss/frames/`, 1.1 GB, gitignored;
2.7 s per demo; log `run/logs/al_render.log`; per-demo check `frames/render_check.json`):
- Against the stored frames: static camera mean |Δ| 0.066 / 255, worst single frame 3.0 (ep 2943).
- Wrist camera: mean 0.35 / 255. Three demos average 3.7–6.1 / 255 (eps 285, 2097, 3405; worst frame 9.6), still
  far below the ~25 between episodes. Probably the gripper fingers' pose. Not blocking.
- Windows: `demo_windows.py` (shared by the next stages), window ends every 4 frames. Action targets checked on 2
  demos: arm deltas track the policy's predictions, and the gripper is right 86–91% of the time. The misses are
  switch timing, predicted confidently wrong, which is why the gripper BCE is ~0.55 while the arm SmoothL1 is ~0.01.
  With GR-MG's weight of 0.01, the gripper is ~40% of the total loss.

**Stage 1 result (2026-12-01, done; bars passed).** `loss_check.py` → `run/action_loss/loss_check/`
(`summary.{txt,json}`, `per_context.jsonl`); 300 contexts, ~13 windows each, ~25 min:

| Goal | Mean loss | Arm (SmoothL1) | Gripper (BCE) |
|---|---|---|---|
| Ground truth | 0.0133 | 0.0079 | 0.540 |
| Ours | 0.0155 | 0.0098 | 0.569 |
| Other context's ground truth | 0.0170 | 0.0115 | 0.549 |
| Black (text only) | 0.0173 | 0.0115 | 0.581 |
| Start image (asks for no change) | 0.0207 | 0.0141 | 0.660 |

- **Ranking as required:** ground truth < ours < black.
  - Ours − ground truth: +0.0022 [+0.0018, +0.0026], higher in 82% of contexts.
  - Black − ours: +0.0019 [+0.0014, +0.0023].
  - So in action terms our goals sit about halfway between no goal and the real end frame, although their
    success is close (80.8 vs 85.7). The loss sees more room than success does.
- **The loss predicts our failures, weakly.**
  - Per rollout, a logistic of ours' success on (ours − ground truth) gives −0.40 per SD [−0.69, −0.16].
  - AUC 0.65 for "ours fails 1 or more of 2" (75 contexts).
- **It barely predicts ground-truth failures:** AUC 0.56 (43 contexts). In set G the ground truth still has the lower
  loss in 79% of contexts. So the loss doesn't see why real end frames fail. Beating the real end frame on G
  (the ceiling claim) is less likely than closing F; watch for that in Stage 3.
- **A goal that asks for no change is worse than no goal** (start 0.0207 vs black 0.0173). GR-MG reads the goal
  image, not just the text.
- **Go:** stage 2 (`po_goal.py`, optimisation) and stage 3 (rollouts).

**Stages 2–4 (launched 2026-12-02 13:50, `run_ub.sh`, `N_OPT=4 N_SHARDS=6`; log `run/logs/al_ub.log`, shard logs
`run/action_loss/ub/logs/`, rollouts `ub/rollouts/`, result `ub/summary.{txt,json}` and `ub/sheet_{F,G,S}.png`).**
- **Added variant `po_demo_mask_lr`.** On the smoke test the pixel-optimised goals carry rainbow high-frequency
  texture over the masked region rather than a changed scene, and JPEG q90 doesn't remove it (loss 0.0090 vs 0.0096
  after JPEG), so the JPEG check alone can't tell a better scene from an adversarial pattern.
  - `po_demo_mask_lr` optimises δ on a 25 × 25 grid, bilinear-upsampled (8 px cells): block-sized colour changes, no
    fine texture. It reaches the same loss (0.0090 and 0.0046 vs pixel 0.0090 and 0.0041) with smooth colour washes
    over the arm and table, again without moving objects.
  - So the demo-action loss can be driven well below the ground-truth goal's level (~0.013) by changes that are not
    scene changes. Whether GR-MG's rollouts follow is what stage 3 measures.
- **Smoke test** (contexts 93 and 97, set F; scratchpad, not kept): ~310 s per context for both optimisations;
  held-out window loss falls too (0.042 → 0.011, 0.0115 → 0.0082); `rand_mask` at the same L2 leaves the loss
  unchanged (0.0238, 0.0109); the PNG loader round trip is exact.
- **Memory:** optimisation shard 3.7 GB; rollout shard ~2.5 GB. Six rollout shards, not eight, to leave room for the
  other user's 40 GB job if it returns.
- **Expected (measured on the first contexts):** optimisation 690 s per context per shard with 4 shards on a busy GPU
  (1.8× the serial rate), ~5.2 h, so until ~19:00 on 2026-12-02. Then 944 rollouts (107 × 4 variants × 2 starts +
  44 JPEG × 2), ~5–6 h, so done ~01:00 on 2026-12-03. The first contexts reproduce the smoke test exactly (eps 93, 97).
- **`analyze_ub.py`** reports success per set and paired differences (bootstrap over contexts), using the earlier
  ours rollouts (same 2 start states), the gap from ours to ground truth that is recovered, the gt start-0 agreement
  with the earlier run, and the decision checks of the table above, plus `F_lowres_minus_rand_ci_pos`.

**Stages 2–4 result (UB_DONE 2026-12-03 ~01:00; `run/action_loss/ub/summary.txt`, `ub/sheet_{F,G,S}.png`).**
944 rollouts, 2 start states per context, success = mean over the 2; paired differences, bootstrap over contexts.

| Set | n | ours (earlier run) | `rand_mask` | `po_demo_mask` | `po_demo_mask_lr` | JPEG of po | gt (rerun) |
|---|---|---|---|---|---|---|---|
| F (ours fails, gt succeeds) | 44 | 0.250 | 0.398 | **0.784** | **0.784** | 0.727 | 0.841 |
| G (gt fails) | 43 | 0.430 | 0.407 | **0.547** | 0.512 | – | 0.151 |
| S (random) | 20 | 1.000 | 1.000 | 1.000 | 0.950 | – | 1.000 |

Demo-action loss (all windows): x0 0.0165 → po 0.0110, lr 0.0112, JPEG 0.0112, rand 0.0165. L2 change: po 6.3,
lr 11.2, rand 6.3 (matched to po).

- **F:** po − rand **+0.386 [+0.261, +0.523]** (better 25 / worse 2); lr − rand +0.386 [+0.239, +0.511]; po − gt
  −0.057 [−0.170, +0.057]; JPEG − po −0.057 [−0.148, +0.034].
- **G:** po − rand **+0.140 [+0.023, +0.267]** (14 / 5); po − gt +0.395 [+0.256, +0.535] (24 / 2); lr − rand
  +0.105 [+0.000, +0.209].
- **S:** po no loss (all succeed); lr fails 2 of 40 rollouts (−0.05 [−0.125, 0]).
- gt start-0 outcome agrees with the earlier run in 91% of contexts (the usual ~10–13% flip rate).
- **Decision checks:** all six pass (F po − rand ≥ 0.15 with CI > 0; ≥ half the gap recovered; JPEG keeps most;
  S loses ≤ 3; F lowres − rand CI > 0; G po − rand CI > 0). Rows 1 and 2 of the decision table both apply.

**How to read it (caveats):**
- **Use po − rand, not po − ours or "gap recovered".** F was selected *on these same* ours rollouts (ours failed),
  so ours on F is biased low; `rand_mask` is a fresh rerun of almost the same image and gains +0.148 over ours on F
  from regression alone. Likewise gt on F was selected to succeed and gt on G to fail (start 0), so gt is biased
  high on F and low on G. The "gap recovered 0.90 / 2.04" numbers inherit that bias. The clean effect is
  po − rand: +0.39 on F, +0.14 on G.
- **"all" (n 107) over-samples F and G**, so its rates (po 0.73 vs ours 0.46) are not population rates.
- **It's an oracle:** each goal is fitted to that context's own demo actions, which no generator has at test
  time. It shows that the goal-image channel can carry enough to steer frozen GR-MG; it doesn't show that a
  generator can learn to produce such goals from the start image and the instruction.
- **What the goals look like** (sheets): no object is moved. The pixel version puts rainbow texture over the arm and
  the nearby table; the low-res version puts smooth colour washes there. So GR-MG reads arm-region appearance in
  the goal as a cue for motion. This is not "a better scene" in the proposal's sense. But it isn't fragile
  either: it survives JPEG q90, works with 8 px blocks, and a random change of the same L2 doesn't do it.
- **G result:** on contexts where the real end frame fails, the action-optimised goal succeeds 55% vs 15%. This
  supports the ceiling claim (H4): the GT goal is not the best goal for this policy.

**Next (proposed):** Stage B, a generator trained with the demo-action loss on d_train, plus a control run with the
same settings and no action loss. Goals come from sampled images (no demo at test time), evaluated on va_val
with the F/G/S sets and a rand control. The loss can be added to the Step 3 LoRA objective, or used for a small
residual "action-cue" head on top of our goal, which is cheaper and matches what the oracle found: low-res colour
over the arm region. Modal run under $30, with a timing run first.


### 0.7 Plan: Stage B, a learned action-cue head (2026-12-03 → 04; image head failed the gate; instruction-only head +0.03 on va_val, borderline vs random)

**Question.** The §0.6 oracle shows the goal image can steer frozen GR-MG (+0.39 over a matched random change on
our failing contexts), but each goal was fitted to that context's own demo actions. Can a model that sees only
what we have at test time (start image, our goal, masks, instruction, start robot state) learn to add those cues?
That's the "amortised" version of the oracle, and it's the claim we would publish.

**Why a head on top of our goal, not the Step 3 LoRA first.**
- The oracle's useful change is low-resolution colour over the arm region (25 × 25 δ did as well as pixels).
  A small network that outputs that δ is the direct amortisation of what worked.
- It trains locally on the A6000 with no FLUX in the loop. Our goals are generated once and stay fixed, so
  the loss is on the real sampled goal, not on Variant A's one-step estimates near the true end frame
  (one of the likely reasons `L_beh` failed, §2).
- If a head can't learn it, a 12B LoRA with a noisier gradient path is unlikely to. If the head works, Step 3
  with the action loss (on Modal, plus the same-settings control without it) becomes a follow-up.

**Model** (`run/action_loss/cue_head.py`).
- Input: start static image, our goal x0 and the edit region D = dilate(M_i ∪ M_f, 8 px), 7 channels at
  200 × 200; GR-MG's own text embedding of the instruction; start robot state (15-d). All are available at test
  time.
- ResNet-18 (ImageNet init) → FiLM with text + state → 25 × 25 × 3 δ, tanh-bounded. The last layer is
  initialised to zero so it starts at x0.
- Goal = clamp(x0 + D · up(δ)) as in `po_goal.py`.
- Loss: demo-action loss through frozen GR-MG (`demo_windows.demo_action_loss`, EOT `augment`) + small ‖δ‖²
  so the change stays near the oracle's size (L2 ~11).

**Data.**
- d_train **train split** (4,824 contexts, never va_val). We already have learned `M_i` (`CALVIN-EVALS/va_dense/cond`),
  the demo frames and 2 window ends per context (`run/calvin/d_train/frames_*`).
- To build: `mfpred` `M_f` (predictor, seconds) and released Step 3 goals at seed 5000 (~14 s each, local).
  Start with **1,500 contexts, task-stratified (~6 h)**. Extend to all 4,824 (~19 h) only if the learning curve
  (500 vs 1,500) is still rising.
- **Leak check first:** if `mfpred` or the released Step 3 LoRA saw these episodes in training, our goals on
  d_train would be better than at test time and the head would learn on the wrong inputs. Compare x0's
  demo-action loss and `M_f` IoU on 200 train contexts vs va_val. A clearly better train figure means using only
  contexts outside the overlap.

**Stages.**
0. Build the context list, `M_f` and goals for 1,500 train contexts, run the leak check, and do a 2-context
   smoke test of the head (loss falls, memory fits next to other users).
1. Train (~3–4 h local). Held-out = va_val (d_train val split, 300 contexts, 2 windows each).
   - **Offline gate (no rollouts):** on va_val the head must cut the demo-action loss by at least a third of the
     oracle's cut (oracle 0.0165 → 0.0110 on §0.6 sets, so ≥ 0.0018), and `rand` at the same L2 must not.
   - **Diagnostic:** an instruction-only head (no image input). If it does as well, the cue is a per-task
     constant, not context-specific.
2. Rollouts on all 300 va_val contexts × 2 start states (the same starts as `mfpred_val`): head, and
   `rand_head` (smooth noise at the head's L2 per context). 1,200 rollouts, ~7–8 h at 6 shards.
   - Compare against the existing ours rollouts (80.8). That's fair here because va_val as a whole was not
     selected on outcomes. Also report the §0.6 F / G / S subsets for reference only (F is biased).
3. If it passes: CALVIN test, 1,087 rows, CL1–5, vs ours 85.65 CL1 (86.66 with colour naming).

**Decision** (paired, bootstrap over contexts).

| Outcome | Reading | Next |
|---|---|---|
| va_val head − ours ≥ +3 with CI > 0, head − `rand_head` CI > 0, and no loss on contexts ours already solves | the cue is learnable without the demo | Stage 3 test eval; then Step 3 LoRA with the action loss plus same-settings control (Modal < $30, timing run first) |
| Offline gate passes, rollouts flat | the loss can be lowered without helping success off the oracle | write up as a negative with the oracle; go policy-side (§5.2) |
| Offline gate fails | not learnable from test-time inputs at this size | try the full-pixel head or more data once; else stop |
| Instruction-only head ≈ full head | a per-task constant cue | report it; it's a much weaker claim (prompting the policy, not better goals) |

**Faithfulness, to report with any gain.** The oracle's cues are not a more correct scene: no object moves. Report
success alongside fidelity to the real end frame (PSNR / LPIPS inside and outside D) and the contact sheets. Any
gain is "goal images tuned to this policy", and the claim must say so. The proposal's F1–F6 checks apply.

**Files** (new, under `run/action_loss/`): `make_train_list.py`, `build_train_goals.sh` (`mfpred` `M_f` + Step 3 for
the train list → `run/CALVIN-EVALS/al_train/`), `cue_head.py` (model, training, offline eval),
`apply_head.py` (writes `CALVIN-EVALS/va_val/{cue_head, rand_head}`), `run_stage_b.sh`, `analyze_stage_b.py`.

**Time:** ~1 day of code, then ~6 h goals + ~4 h training + ~8 h rollouts on the local A6000. No Modal cost.

**Build status (2026-12-03).**
- **Leak check done** (`leak_check.py` → `stage_b/leak_check.txt`): nearest HF train image to each d_train start
  image, 32 × 32 mean |diff|: median 4.91 for the train split, 4.88 for va_val. Between two different d_train
  contexts it's 4.37, so there's no sign of shared episodes, and train and va_val are affected alike. Near-duplicates
  (< 1.0, 7%) are dropped from the training list anyway.
- **Training list** (`make_train_list.py` → `stage_b/train_list.json`): 1,500 of 4,465 eligible train contexts,
  all 34 tasks (the first 500 also cover all 34).
- **`mfpred` masks done** for the 1,500 (mean area 0.127; va_val 0.128).
- **Step 3 goals made on Modal** (the local GPU had another user's 41 GB `lerobot-train`):
  `modal_step3_goals.py`, same script, seed rule, LoRA and package versions as the local runs, H100 without
  `--low-vram`.
  - Parity on 3 va_val cases vs the local goals: PSNR 36.4–39.8 dB, mean |diff| 1.3–1.6 / 255.
  - Full run: 1,500 / 1,500 at 2.7 s per goal including load, 68 min, about $4.5.
  - Mean |goal − start| is 14.5 / 255 (10–90%: 7.5–20.7), vs 14.9 (8.5–21.5) for the va_val `mfpred` goals.
  - Downloaded to `stage_b/modal_dl/`, copied into `run/CALVIN-EVALS/al_train/`.
- **Smoke test** (16 va_val contexts, train = val, plumbing only): 1.76 s per step at batch 4 × 2, so 3,000 steps
  take ~1.5 h. The loss on the 2 trained windows falls 0.0186 → 0.0123, but on all windows of the first 4 contexts
  it rises (0.0159 → 0.0168). With 2 windows per context the head can fit windows rather than contexts. The offline
  gate uses all windows (step 4, rendered frames), so it will catch this.
- **Chained:** `after_goals.sh` starts `run_stage_b.sh` when the goals finish (log `run/logs/al_stage_b.log`).
  Released 2026-12-03 14:27: ~1.5 h training (`stage_b/logs/train_head_img.log`), eval and gate, then ~8 h
  rollouts.

**Result (2026-12-03): the offline gate failed, so no rollouts.** Demo-action loss on all va_val windows (step 4,
`stage_b/<head>/eval_best.txt`). The gate needs a cut of ≥ 0.0018.

| Head | x0 | head | cut (all) | cut F / G | head < x0 | L2 |
|---|---|---|---|---|---|---|
| `head_img` (1,500 contexts, the gated one) | 0.0155 | 0.0155 | −0.0001 | +0.0002 / +0.0002 | 43% | 8.4 |
| `head_txt` (instruction + state only) | 0.0155 | 0.0148 | +0.0007 | +0.0015 / +0.0017 | 69% | 6.4 |
| matched random change | 0.0155 | 0.0155 | 0.0000 | | | |

- **The image head switched itself off.** Its best validation point was step 250. After that, L2 fell from 8 to
  ~0.8 and the validation loss stayed at x0. With only 2 windows per context it fits the training windows from the
  image, which doesn't carry over to new contexts. The L2 penalty then shrinks the change.
- **The instruction-only head learns something,** but it's a per-task constant cue. On F and G it gets close to the
  gate (+0.0015 / +0.0017), but over all va_val it reaches less than half of it. By the decision table that is the
  weak claim: prompting the policy, not better goals.
- `head_img_n500` (500 contexts) also fails: cut +0.0001 overall, +0.0004 / +0.0005 on F / G, L2 2.8. More data
  doesn't rescue the image head.

**Follow-up (2026-12-04): rollouts of the instruction-only head on F + G** (`run_txt_rollouts.sh` →
`stage_b/summary_txt.txt`). Its goals and matched random changes (`CALVIN-EVALS/va_val/cue_txt{,_rand}`) were rolled
out on the 87 F + G contexts × 2 start states (348 rollouts). Ours = the existing `mfpred_val` rollouts.

| Contexts | n | ours | head | rand | head − rand | head − ours |
|---|---|---|---|---|---|---|
| F + G | 87 | 0.339 | 0.494 | 0.402 | **+0.092 [+0.017, +0.172]** (24 / 11) | +0.155 [+0.075, +0.247] |
| F (picked where ours fails) | 44 | 0.250 | 0.511 | 0.432 | +0.080 [−0.057, +0.216] | +0.261 [+0.125, +0.386] |
| G | 43 | 0.430 | 0.477 | 0.372 | +0.105 [+0.012, +0.198] | +0.047 [−0.058, +0.151] |
| ours solved 2/2 | 12 | 1.000 | 1.000 | 0.958 | +0.042 | 0.000 |

- **The learned cue beats a random change of the same size,** on F + G and on G alone. Per context, the offline loss
  cut predicts the success change vs ours (corr +0.29), so the demo-action loss is a usable proxy.
- **Most of head − ours on F is regression to the mean:** F was picked where ours fails, and even the random change
  gains +0.18 there. On G, head − ours is +0.05 with a CI across 0. Part of head − rand on G is the random change
  hurting (rand − ours −0.06).
- **No harm** on the 12 contexts ours already solves.
- **Reading:** a fixed cue per task, learned from the demo-action loss without the demo, steers frozen GR-MG a little.
  This is the weak claim from the decision table: prompting the policy, not better goals. F + G are §0.6 subsets,
  so this isn't yet a va_val-wide number.

**All 300 va_val contexts (2026-12-04)** (`PART=rest run_txt_rollouts.sh`, 852 more rollouts →
`stage_b/summary_txt_all.txt`):

| Contexts | n | ours | head | rand | head − ours | head − rand |
|---|---|---|---|---|---|---|
| all va_val | 300 | 0.808 | 0.840 | 0.812 | **+0.032 [+0.005, +0.060]** (28 / 19) | **+0.028 [+0.000, +0.055]** (29 / 16) |
| ours solved 2/2 | 225 | 1.000 | 0.982 | 0.978 | −0.018 [−0.031, −0.007] | +0.004 |
| ours failed ≥ 1 (= F + G failures) | 75 | 0.233 | 0.413 | 0.313 | +0.180 [+0.080, +0.280] | +0.100 [+0.007, +0.193] |

- Decision checks: head − ours ≥ +0.03 with CI > 0 **passes** (just); head − rand CI > 0 **fails at the edge** (lower
  bound 0.000); no loss ≥ −0.03 where ours solved **passes** (−0.018, the same as a random change: −0.022).
- Per-context loss cut vs success change: corr +0.30.
- **Reading:** a small, borderline gain. The cue helps where ours fails (+0.10 over random), and costs ~2 points where
  ours already works, as any change of that size does. Overall it's +3 points over ours, and only just separable
  from a random change of the same size. The head never sees the image, so it is a per-task cue: prompting the
  policy, not better goals.

### 0.8 Policy fine-tuning on generated and real end-frame goals (started 2026-12-05)

**Why.** With the policy frozen, our goals are 2.7 CL1 behind the real end frame (85.65 / 86.66 vs 89.33), and
the action-loss work (§0.6–0.7) adds only about +3 on va_val, borderline against a random change. The policy itself
caps everything: even real end frames reach only 67.24 CL5.

**Two facts found while setting up (2026-12-05).**
- **GR-MG never saw an end-of-demo goal.** `calvin_dataset.py` picks the training goal 0–24 frames after the window
  (capped at the demo's last frame). The original GR-MG re-plans the goal every 20 steps. Our evaluation gives one
  end-of-demo goal for the whole 360-step rollout.
- **The public checkpoint was trained on CALVIN ABC only** (checkpoint `hyper_parameters`: `task_ABC_D`, `mode
  train`, labelled data, 32 GPUs × batch 16, 1,744 steps per epoch). All our tests run in environment D. Our
  fine-tuning data is d_train, i.e. environment D. So any fine-tuning arm also adapts the policy to D. The arms
  below are compared with each other, and the frozen policy is no longer the right baseline. A 150-step smoke run
  on 60 contexts already cut the va_val action loss from 0.0146 to 0.0099 (real end-frame goal).

**Arms** (same data, steps, LR, seed; only the goal during fine-tuning differs):

| Arm | Goal during fine-tuning | Tells us |
|---|---|---|
| `orig` | GR-MG's own: a frame 0–24 steps ahead | effect of D data alone |
| `real` | the demo's last frame | + the goal-distance fix |
| `mix` (main) | our generated goal with p 0.5, else the last frame | + training on our goals |
| `gen` | our generated goal always | does it lose real-goal use? |

**Data.** The 4,465 d_train training contexts of the Stage B pool (`run/policy_ft/make_list.py` →
`train_list.json`; train split, not va_val, near-duplicates of HF train images dropped; same task-stratified order,
so the first 1,500 are the Stage B contexts that already have goals). 54 windows per 64-frame demo, about 232k
windows; one pass at batch 32 is about 7.3k steps.
- Frames: every frame re-rendered from its stored state (`run_render.sh` → `run/policy_ft/frames/`, 4 shards,
  ~0.4 s per demo overall, ~16 GB, not committed). The renderer checks against the stored d_train frames.
- Goals: learned `M_i`, `mfpred` `M_f`, released Step 3 at seed 5000. The new 2,965 come from `build_goals.sh`
  (masks locally, Step 3 on Modal, ~$9) into `run/CALVIN-EVALS/pft_train/mfpred/`.

**Training** (`run/policy_ft/pft_train.py`, `run_arms.sh`): the public checkpoint, GR-MG's own losses (arm SmoothL1,
0.01 × gripper BCE, KL, 0.1 × future static and wrist image, progress), its shift augmentation (moved to the GPU),
MAE and CLIP frozen (48.6 M of 285.7 M parameters trained). AdamW, LR 5e-5, 500 warm-up steps, cosine to 0.1×,
8,000 steps, batch 32, bf16. Validation: action loss on all 300 va_val contexts (windows every 8 frames) with our
goal and with the last frame. Checkpoints load in `eval_method.py` / `eval_contexts.py` (checked).

**Evaluation.**
1. Offline: va_val action loss per arm, with our goals and with the last frame.
2. Rollouts on va_val (300 contexts × the same 2 start states as `mfpred_val`): every arm with our goals; `real`
   and `mix` also with the last frame. About 3,600 rollouts.
3. The best arm on the 1,087 test rows with all four goal sources (real frame, ground-truth `M_f`, ours, FLUX).

**Decision** (va_val, our goals, paired bootstrap over contexts): `mix` − `real` CI > 0 means training on our goals
helps beyond the D data and the goal-distance fix. `real` − `orig` measures the goal-distance fix. Report every arm
with real end-frame goals too, so a policy that learned to rely on our generator's quirks shows up.

**Status (2026-12-08): arms trained and rolled out; every arm is below the frozen policy (see Results).**
- Rendering: 4,465 / 4,465 (`logs/pft_render.log`). Goals: 2,965 / 2,965 (masks local, mean area 0.128 as for
  va_val; Step 3 on Modal H100, 6,845 s ≈ 1.9 h ≈ $8).
- Training (`logs/pft_arms.log`, `run/policy_ft/arms/<arm>/train.log`): 8,000 steps each, 2.8–3.1 h at
  1.25–1.38 s/step on the shared A6000, 22.5 GB peak. Checkpoints at 4,000 and 8,000 steps
  (`epoch=104-step=4000.ckpt`, `epoch=108-step=8000.ckpt`; 8.6 GB in all, not committed).
- **Offline result: va_val action loss** (arm SmoothL1 + 0.01 × gripper BCE, eval mode, all 300 contexts, windows
  every 8 frames), step 8,000; curves flatten after ~5,000 steps:

  | Policy | with our goal | with the last frame |
  |---|---|---|
  | frozen (step 0) | 0.0167 | 0.0148 |
  | `orig` | 0.0085 | 0.0058 |
  | `real` | 0.0074 | **0.0052** |
  | `mix` | 0.0057 | 0.0054 |
  | `gen` | **0.0056** | 0.0055 |

  - Every arm roughly halves the loss: most of the drop is adapting to environment D, not the goal.
  - With our goals, training on our goals (`mix`, `gen`) cuts the loss by another ~23% vs `real` and ~33% vs
    `orig`. With the last frame, `mix` and `gen` lose little (0.0054 / 0.0055 vs 0.0052), so they still use real
    goals.
  - This is a proxy: the per-context loss cut predicted success with correlation only ~0.3 in §0.7. Rollouts decide.
- **Rollouts started 2026-12-07 22:09** (`run/policy_ft/run_rollouts.sh`, `logs/pft_rollouts.log`, output
  `run/policy_ft/rollouts/<arm>/`): step-8,000 checkpoints, 300 va_val contexts × 2 start states. Phase 1: all four
  arms with our goals (2,400); phase 2: `real` and `mix` with the last frame (1,200). 3 shards per (arm, goal), up
  to 6 workers. Smoke (mix, one context, both goals) loads strictly and succeeds. Frozen-policy reference on the same
  contexts: our goals 80.8% (600 rollouts, `final_mask/mfpred_val`), last frame 85.7% (300, `variant_a/val`).
- **Interim (2026-12-08 02:40): fine-tuning hurts in closed loop.** Pass 1 died at 00:36 on a full disk (another
  user; 255 GB free again), pass 2 is re-running. On the rollouts done so far, paired with the frozen policy on the
  same (context, start state), with our goals:

  | Arm | rollouts | fine-tuned | frozen, same rollouts |
  |---|---|---|---|
  | `orig` | 275 | 53.5% | 85.1% |
  | `real` | 325 | 54.8% | 79.7% |
  | `mix` | 100 | 74.0% | 80.0% |

  - The drop is spread over almost every task (worst: `stack_block` 0.33 → 0.00, `rotate_red_block_right`
    0.97 → 0.33, `turn_on_led` 1.00 → 0.20), and successes are slower (median 78 vs 61 steps).
  - Checked and ruled out: the re-rendered frames match the stored CALVIN frames (MAE < 1/255); the action targets
    have CALVIN's scale (median |Δxyz|·50 0.295 vs stored `rel_actions` 0.297); the checkpoint loads strictly.
  - Open: does it also drop with real goals (phase 2, `real`:gt)? If yes, the recipe is broken (suspect: LR 5e-5 at
    batch 32 vs the original's ~1.5e-5 at batch 512 by epoch 47 of its cosine schedule); if no, fine-tuning on
    exact end frames made the policy more sensitive to goal errors.
- **Results (2026-12-08 19:45, 16 / 18 shards; paired with the frozen policy on the same context and start state,
  ±95% CI):**

  | Arm | goal | rollouts | fine-tuned | − frozen |
  |---|---|---|---|---|
  | `orig` | ours | 576 | 50.5% | −29.9 ± 4.0 |
  | `real` | ours | 600 | 56.8% | −24.0 ± 3.9 |
  | `mix` | ours | 434 | 72.6% | −7.1 ± 4.8 |
  | `gen` | ours | 600 | 71.7% | −9.2 ± 4.2 |
  | `real` | last frame | 600 | 76.2% | −8.7 ± 5.1 (300 paired) |
  | `mix` | last frame | 600 | 75.5% | −6.7 ± 5.3 (300 paired) |

  - **Two effects.** (1) A general penalty of ~7–9 points for every arm, even `real` with the last frame, which is
    exactly its training condition. (2) On top of that, arms trained only on real goals (`orig`, `real`) lose another
    ~15–20 points with our goals; `mix` / `gen` do not. So training on our goals does what it should (`mix` − `real`
    with our goals = +15.8, the §0.8 decision rule passes), but the recipe as a whole is worse than not fine-tuning.
  - **Not an input mismatch.** `replay_check.py` replays 20 va_val demos through the evaluator's own `CustomModel.step`
    (open loop): `real` matches the demo's next action better than the frozen policy (xyz error 0.043 vs 0.063,
    gripper 97.6% vs 94.5%, steps 9+, our goals). The drop is as large from the exact demo start (p0) as from the
    noisy one, and successes are slower (median 78 vs 61 steps).
  - **Reading:** better open-loop fit, worse closed loop: the fine-tune overfits the narrow D demos and loses the
    frozen policy's robustness to its own drift. Likely drivers: LR 5e-5 at batch 32 (vs ~1.5e-5 at batch 512 at the
    end of GR-MG's own schedule), 8,000 steps on 4,824 demos from one environment, all 48.6 M trainable parameters
    moving.
- **v2, gentler recipe (started 2026-12-08 20:05, `run/policy_ft/run_v2.sh`, `logs/pft_v2.log`):** `mix` with
  LR 1e-5 (was 5e-5), 2,000 steps (was 8,000), warmup 200, effective batch 32 (16 × 2 accumulation), plus a pull
  toward the frozen policy: `--distill 1.0` adds SmoothL1 + 0.01 × BCE between the policy's eval-mode actions with
  the sample's goal and the frozen GR-MG's actions on the same frames with the demo's last frame. Aim: keep the
  frozen policy's closed-loop behaviour, learn to read our goals. ~7 s/step on the shared GPU (24.5 GB peak), ~4 h.
  The first launch died of out-of-memory after 6 min (another user's job took 15 GB; log `logs/pft_v2_oom1.log`).
  Relaunched 2026-12-10 02:01 with 8 × 4 accumulation (same effective batch 32), expandable CUDA segments and up to 5
  restarts: 4.2 s/step, 13.6 GB peak. v1 rollouts ended at 3,434 / 3,600 (`mix` ours, shard 2: 34 / 200); left as is.
  Then rollouts with our goals on the first 100 va_val contexts × 2 start states for the 1,000- and 2,000-step
  checkpoints (400 rollouts), paired with the frozen policy. Gate: v2 ≥ frozen (CI not below 0) before a full run.


---

### 0.9 Plan: best-of-N, the room for beating ground truth (2026-12-11 → 12; best-of-5 ≈ gt, not above)

**Question.** Do our test-time pipelines already produce, for each context, some goal that beats the ground-truth
goal for frozen GR-MG, if we could pick it? If a pick by true outcome clearly beats ground truth on start states
not used for the pick, then a success critic (route 5) or success-ranked training (route 3) has something to find.

**First design (Step 3 seeds only) dropped before running.** The Variant A pilot (300 d_train contexts, 4
candidates = 2 released Step 2 mask samples × 2 Step 3 seeds, 2 start states) already answers it: two Step 3 seeds
disagree on 14.7% of contexts, about the rerun noise (same goal, start 0 vs 1: 12.3%); picking the better seed
gains +0.020 [+0.000, +0.040]. Two mask samples disagree on 27%, and picking the better mask gains
+0.087 [+0.057, +0.123] (picked on start 1, scored on start 0). **The variety is in `M_f`, not in the Step 3 seed.**

**Existing va_val rollouts, no new runs** (`run/action_loss/bon/existing_bon.py` → `existing_bon.txt`). 8 test-time
pipelines with start states 0–1: ours (`mfpred`) 0.823, `cue_txt` 0.853, `ioudpo` 0.663, `ref` 0.643, `asparse`
0.643, `onestep` 0.640, `adense` 0.627, `cue_txt_rand` 0.827; ground truth 0.857 (start 0 only). Pick on start 1,
score on start 0:

| Candidates | picked | − ground truth | − ours |
|---|---|---|---|
| masks (ours, ioudpo, onestep, ref) | 0.850 | −0.007 [−0.050, +0.037] | +0.027 [+0.003, +0.050] |
| ours + cue variants | 0.853 | −0.003 [−0.050, +0.043] | +0.030 [+0.007, +0.053] |
| all 8 | **0.870** | **+0.013 [−0.030, +0.057]** (23 / 19) | +0.047 [+0.020, +0.077] |

With one start state as evidence, the best of 8 reaches ground truth but doesn't clearly pass it. The optimistic
number (pick and score on start 0) is 0.953, which is mostly noise. Where ground truth fails at start 0 (43
contexts), some candidate succeeds there 79% of the time (same start, so partly noise).

**Running: 4 start states per context** (`run_bon.sh` → `analyze_bon.py`).
- New rollouts: the 5 strongest distinct candidates (ours, `ioudpo`, `onestep`, `ref`, `cue_txt`) on start
  states 2–3 (3,000), ground truth on 1–3 (900). `eval_contexts.py` got `--perturb_offset` (default 0, so existing
  calls are unchanged).
- Pick cross-validated: for each held-out start, pick on the other 3 (ties → ours), score on the held-out one.
  Also pick on 1 start (how much evidence matters) and subsets of candidates.
- Checked on synthetic i.i.d. outcomes: the cross-validated pick shows no gain on pure noise (−0.048), while the
  optimistic max reads 0.965. Groups defined by ground truth's own outcomes are biased (+0.107 on pure noise), so
  they are reference only.

**Decision.**

| Result (best-of-5, cross-validated) | Reading | Next |
|---|---|---|
| − gt ≥ +0.03 with CI > 0 | better-than-gt goals exist among our pipelines and can be picked | success critic (route 5) and success-ranked DPO on `M_f` / Step 3 (route 3) |
| > ours, ≈ gt | room up to gt only | add mask variety (more `M_f` samples, thresholds) and rerun before training |
| ≈ ours | the one-start gain was noise | drop picking; back to routes 1–2 |

**Time:** 3,900 rollouts, 8 at a time, ~7.5 h locally; no Modal.

**Result (2026-12-12, finished 08:56; `run/action_loss/bon/bon_summary.txt`).** 4 start states per context, n = 300.
Single pipelines over 4 starts: ours 0.803, `cue_txt` 0.835, `ioudpo` 0.642, `onestep` 0.639, `ref` 0.637, gt 0.848
(ours − gt −0.044 [−0.082, −0.007]).

| Candidates | picked on 3 starts | − gt | − ours | picked on 1 start | optimistic |
|---|---|---|---|---|---|
| ours + `cue_txt` | 0.833 | −0.015 [−0.048, +0.016] | +0.029 [+0.009, +0.052] | 0.831 | 0.861 |
| ours + `ioudpo` | 0.827 | −0.021 [−0.055, +0.013] | +0.023 [+0.006, +0.043] | 0.823 | 0.849 |
| masks (4) | 0.846 | −0.002 [−0.035, +0.031] | +0.043 [+0.019, +0.068] | 0.835 | 0.885 |
| all 5 | **0.861** | **+0.013 [−0.017, +0.043]** (44 / 36) | +0.058 [+0.030, +0.086] | 0.848 | 0.907 |

Reference groups (biased, selected on gt's or ours' own outcomes): where gt succeeds 4/4 (223) best-of-5 is 0.945
(−0.055 vs gt, 0 better / 25 worse); where gt fails ≥ 1 (77) it is +0.211 [+0.120, +0.299] over gt.

**Reading.** Decision row 2: best-of-5 clearly beats ours (+0.058) and reaches ground truth, but not past it
(+0.013, CI includes 0; the +0.03 bar is not met). More evidence helps (pick on 3 starts 0.861 vs on 1 start
0.848), and the optimistic ceiling is 0.907, so a perfect picker over these 5 would be above gt, but much of that
gap is rerun noise. The losses are on contexts gt always solves: switching away from ours there costs ~5 points,
which cancels most of the gain where gt fails. Next per the table: more `M_f` variety before any critic or DPO.

### 0.10 Plan: reinforcement learning on the `M_f` predictor, reward = downstream success (2026-12-12 → 14; round 1 gate failed: best-of-6 ≈ gt)

Goal: a generated goal that beats the ground-truth goal on success, with frozen GR-MG and no demonstration at test
time. §0.9 showed the variety that matters is in the mask (two masks disagree on 27% of contexts, two Step 3 seeds
on 15% ≈ rerun noise), and Variant A's success DPO on Step 3 gave +1.0 (n.s.). So only the `M_f` predictor
(`training/mfpred_pilot/best.pt`) is trained; `M_i`, Step 3, GR-MG are frozen, and Step 3 still draws the image.

- **Problem:** one decision per context. State = (start image, instruction, learned `M_i`); action = a binary mask;
  policy = the predictor's per-pixel probabilities p_θ, so any mask M has log π_θ(M) = Σ_x M log p + (1 − M) log(1 − p).
  Batched RL (collect, train, repeat), since each reward is a ~1.4 min simulation.
- **Reward:** success rate of GR-MG with the goal Step3(M) over **5 start states** (perturb 0–4: the demo start and
  4 with arm-joint noise 0.02), r ∈ {0, 0.2, …, 1}. Nothing else (no IoU, no demo-action loss). The Step 3 seed is
  fixed per context (5000 + index; every candidate folder holds the same cases), so reward differences come from
  the mask.
- **Candidates (K = 6)** on 400 of the 1,500 `al_train` contexts (`random.Random(0)`), `run/action_loss/rl/
  make_candidates.py` → `run/CALVIN-EVALS/rl_r1/<cand>`, probabilities in `rl/r1/probs.npz`:

  | Candidate | Mask | Area | IoU with t50 |
  |---|---|---|---|
  | t50 (ours) | p > 0.5 | 0.126 | 1 |
  | t35 / t65 | p > 0.35 / 0.65 | 0.140 / 0.112 | 0.90 / 0.89 |
  | n1 / n2 | logit(p) + σ·z > 0, z = blurred noise (8 px), σ = 1.5 / 3.0 | 0.126 / 0.140 | 0.80 / 0.58 |
  | s2 | released Step 2 sample (seed 1000) | | |

  σ = 1.0 gave IoU 0.87, too close to ours, so two larger scales. t50 matches the existing `al_train` masks
  (IoU 0.997; batch-size rounding). Plus the ground-truth goal on the same 5 starts.
  Rollouts: 400 × 7 × 5 = 14,000 (`rl/run_r1.sh`, 8 processes, ~30 h locally).
- **Gate before training** (`rl/analyze_r1.py` → `rl/r1/gate.txt`): best-of-6 picked on 4 starts, scored on the
  held-out 5th (rotated) must beat gt by ≥ +0.03 with CI > 0. Otherwise stop: the candidates hold nothing better
  than gt for the predictor to learn.
- **Training:** mask DPO plus a supervised anchor,
  L = −log σ(β·(Δ_θ − Δ_ref)) + λ_sup·(BCE + Dice on gt `M_f`), Δ = mean over the pixels where winner and loser
  differ of log π(W) − log π(L) (equal pixels cancel exactly). Pairs: per context, best vs worst reward, kept if
  the gap ≥ 0.6. β 0.1 (from {0.03, 0.1, 0.3} by held-out pair accuracy), λ_sup 0.5, lr BEiT 1e-5 / head 5e-5,
  3 epochs, batch 8 pairs, 15% of contexts held out by episode. Fallback if pairs are few: reward-weighted
  regression over all 6 (w ∝ exp(A/τ), A = r − context mean). Up to 3 rounds, each resampling from the new predictor.
- **Evaluation:** the trained predictor alone (threshold 0.5, one mask, no picking) on va_val 300 × 4 starts
  (ours and gt rollouts exist); claim = trained − gt ≥ +0.03 with CI > 0; diagnostics: IoU with gt `M_f`, area,
  success where gt always succeeds.
- **Build status (2026-12-12):** the local Hugging Face cache no longer holds FLUX.1-Kontext-dev (the gated
  download fails without a login), so Step 2 / Step 3 for the candidates go to Modal (`modal_step3_goals.py`, now
  with `--step 2`; FLUX and both released LoRAs are on volume `sge-variant-a`). Ground-truth rollouts started
  locally at 15:07.
  - Modal run (`rl/run_r1_modal.sh`, 16:48–17:23, 6 H100 containers in parallel, ~$10): 400/400 Step 2 masks for
    s2, 2,400/2,400 goals. Mean |goal − start| 14.3–14.7 for every candidate (the earlier al_train goals: 14.5);
    s2 mask area 0.118; t50 and n2 goals differ by 9.8/255 on average. Candidate rollouts start after the goals.
  - The machine crashed and rebooted at 16:28 on 2026-12-14 with 13,529 / 14,000 rollouts done (shards c4–c7
    stopped at 15:37). Since the reboot the GPU is in an error state (`nvidia-smi` shows ERR!, torch sees no CUDA
    device), so the last 471 rollouts (18 contexts) could not be resumed.
- **Result, 382 / 400 contexts** (`rl/r1/gate_partial.txt`; 5 starts, pick on 4, score on the held-out one):

  | | Success | − gt | − ours |
  |---|---|---|---|
  | gt | 0.859 | | |
  | ours (t50) | 0.805 | −0.054 [−0.082, −0.026] | |
  | best of thresholds (3) | 0.818 | −0.041 | +0.013 [+0.001, +0.026] |
  | best of predictor masks (5) | 0.854 | −0.005 [−0.029, +0.019] | +0.049 [+0.030, +0.070] |
  | **best of all 6** | **0.869** | **+0.010 [−0.012, +0.034]** | **+0.064 [+0.042, +0.088]** |

  Single candidates: t35 0.795, t65 0.814, n1 0.789, n2 0.731, s2 0.646. Optimistic best-of-6 0.908.
  Pairs (gap ≥ 0.6): 149 of 382 contexts (237 with any difference); ours is the loser in 22.
  **Gate failed**: best-of-6 reaches gt but not +0.03 above it; the missing 18 contexts cannot change that (they
  would need +0.45 on average). Same as §0.9 on va_val (+0.013): within reach of our masks, goals are as good as
  ground truth, not better. The gain over ours (+6.4) is real, mostly from the shape-noise masks.

## 1. Test results (GR-MG, all 1087 CALVIN test rows) — old mapping, superseded by §0

| Goal images | `M_i` | `M_f` (test IoU) | CL1 | CL2 | CL3 | CL4 | CL5 |
|---|---|---|---|---|---|---|---|
| Ground-truth goals (`ground_truth`) | – | – | 73.51 | 63.25 | 51.15 | 42.03 | 36.84 |
| `sge_goal_union_gtmf` | learned | ground truth (1.0) | 72.86 | 58.63 | 44.71 | 34.05 | 29.08 |
| `sge_goal_union_nnmf2` | learned | tuned retrieval (0.494) | 71.21 | 52.03 | 32.45 | 19.30 | 13.64 |
| `sge_goal_union_nnmf` | learned | retrieval, nn5 vote (0.422) | 66.33 | 43.18 | 26.88 | 16.93 | 12.44 |
| `sge_goal_union_ier` (Ref) | learned | Step 2 (0.341) | 62.74 | 36.40 | 14.38 | 5.16 | 2.55 |
| `sge_goal_gt_ier` | ground truth | Step 2 (0.368) | 57.22 | 24.32 | 7.70 | 2.79 | 0.85 |
| `sge_goal` (original pipeline) | training-free | Step 2 | 53.17 | 26.09 | 9.34 | 3.47 | 1.84 |

- Only `M_f` differs between the `sge_goal_union_*` rows (same learned `M_i`, Step 3 seed 0).
- **With a perfect `M_f`, Steps 1 + 3 are nearly at the ceiling.** Step 3 is not the problem.
- CL1 rises with `M_f` IoU, then flattens: 0.341 → 62.74, 0.422 → 66.33, 0.494 → 71.21, 1.0 → 72.86.
  Long chains don't flatten (CL5: 2.55 → 12.44 → 13.64 → 29.08).
- IoU may not be the only cause: retrieval masks are voted consensus masks, not diffusion samples.
- Paired tests at CL1 (exact McNemar, all 1087 rows), `sge_goal_union_nnmf2` vs:

  | Compared with | Difference | Wins / losses | p |
  |---|---|---|---|
  | `sge_goal_union_ier` (Step 2) | +8.46 | 161 / 69 | 1e-9 |
  | `sge_goal_union_nnmf` (old retrieval) | +4.88 | 112 / 59 | 6e-5 |
  | `sge_goal_union_gtmf` (ground-truth `M_f`) | −1.66 | 70 / 88 | 0.18 |
  | `ground_truth` (ground-truth goals) | −2.30 | 66 / 91 | 0.055 |

- Results: `run/eval_<method>/table.csv`, per-row `per_sample_*.jsonl` (for McNemar).
- Still unexplained: learned `M_i` beats ground-truth `M_i` (62.74 vs 57.22; see plan.md §1). Likely but
  unproven: labels are noisy, with learned `M_i` agreeing 0.94 with itself on near-duplicates vs 0.79 for
  ground truth (ground-truth `M_f` agreement ~0.8).
- **Use cluster-aware statistics.** The 1087 rows come from 214 start frames, so McNemar above is
  pseudoreplicated. Bootstrap over start frames, CL1:

  | Comparison | Difference (95% CI) |
  |---|---|
  | `nnmf2` − `ier` | +8.46 (4.6, 12.5) |
  | `nnmf2` − `gtmf` | −1.66 (−5.0, 1.6) |
  | `ier` − `gt_ier` | +5.52 (2.5, 8.7) |
  | `gtmf` − `nnmf2`, CL5 | CI (−19.9, +18.2) |

- **CL-n is not a closed-loop rollout:** `aggregate_chain_success.py` multiplies per-row CL1 successes over
  chain skeletons. CL5 rests on 13 subchains from 24 clusters, and `stack_block` is in 89% of CL5 instances.
- **What in the mask predicts success:** better IoU predicts success (logit +0.58, CI 0.24–1.01). Precision
  ≥ 0.7 or recall ≥ 0.85 loses almost nothing. Six articulated tasks account for 52 of the 110-row gap
  between Step 2 and ground-truth `M_f`.

---

## 2. Variant A: done, negative

Held-out comparison on the 300 `va_val` contexts × 2 start states (600 paired rollouts). Only Step 3
differs. Source: `run/variant_a/val/summary.json`.

| Step 3 | Success | vs Ref (95% CI) |
|---|---|---|
| Ref (released) | 64.2 | – |
| A-sparse pilot (Flow-DPO, 102 success pairs) | 65.2 | +1.0 (−1.7, +3.7) |
| A-dense (original loss + `L_beh`, 2 epochs, Modal) | 58.5 | −5.7 (−10.2, −1.0) |
| Ground-truth end-frame goal | 85.7 | +21.5 |

- **A-sup** (supervised Step 2 on learned `M_i`): validation IoU fell 0.330 → 0.28. With ground-truth
  `M_i` it stayed flat (0.358). The released LoRA sits at a plateau for supervised training, and flow loss
  is not a proxy for mask quality (plan.md §6.1).
- **Pilot:** 2,400 rollouts on 300 contexts, 47% with mixed outcomes, but that yielded only 76 Step 2 /
  102 Step 3 pairs (`run/variant_a/pilot/pilot_stats.json`).
  - Success labels are noisy: rollouts are 95% reproducible, and 13% flip under tiny start perturbations.
- **Why the sparse pilot failed:** success labels are too few and too noisy.
- **Why `L_beh` failed** (the loss itself worked: validation `L_beh` fell 0.0036 → 0.00018; 55 wins / 89
  losses):
  - it trained Step 3, which has little room: with a perfect `M_f`, Step 3 is 0.65 CL1 from ground-truth
    goals;
  - it saw one-step estimates below noise 0.35 built from the true end frame, not images sampled from pure
    noise (likely, not tested);
  - there is no control: Step 3 was never trained with the same settings without `L_beh`, and plain
    retraining also hurt Step 2, so −5.7 can't be attributed to `L_beh` itself.

---

## 3. Final-mask work

### 3.1 Diagnostics: what is wrong with Step 2

Sources: `run/final_mask/run_diag.sh` → `fer_diag_summary.json`, `nn_baseline.json`, plus a re-score of
`run/final_mask/step2_samples/`.

- **No better than copying `M_i`:** test IoU 0.341 (Step 2) vs 0.343 (learned `M_i` copied as `M_f`).
- **Underfits its own training data:** 256 train tuples with ground-truth `M_i` score 0.345, vs 0.381
  on validation.
- **High sampling variance.** On 256 validation tuples (learned `M_i`), 8 seeds:

  | Single sample | Agreement between 2 samples (IoU) | Vote of 4 | Vote of 8 | Best of 4 | Best of 8 |
  |---|---|---|---|---|---|
  | 0.349 | 0.42 | 0.406 | 0.411 | 0.446 | 0.478 |

  "Best of N" needs the answer to pick the sample, so it is only an upper bound.
- **Same on 2,000 train tuples × 4 seeds:**

  | Copy `M_i` | Single sample | Vote of 4 | Best of 4 | Mean spread between seeds |
  |---|---|---|---|---|
  | 0.325 | 0.338 | 0.392 | 0.433 | 0.19 IoU |

- **Reading:** a diffusion model draws one plausible mask; IoU rewards the consensus. Averaging alone
  is worth +0.05–0.06 IoU. Retrieval shows the same effect: 1 neighbour 0.433, a vote over 25 0.501
  (validation).
- **Change one input at a time** (`run/final_mask/diag_step2_cause.py`, `diag_step2_controls.py` →
  `step2_cause.json`, `step2_controls.json`; validation, IoU with the original mask):

  | Change | Agreement | IoU with truth |
  |---|---|---|
  | Wrong instruction, same seed (187/192 a different task) | 0.95 | 0.355 vs 0.357 |
  | Other image | 0.70 | 0.315 |
  | Different seed | 0.43–0.45 | – |
  | `M_i` of another row | 0.37 | 0.197, output follows the donor |
  | Black `M_i` | empty mask | – |

- **Ruled out:** the VAE (round trip IoU 0.999) and too few steps (20 steps 0.337 vs 10 steps 0.349).
- **Not better than copying:** from ground-truth `M_i`, Step 2 scores 0.371 while copying that mask scores
  0.413 (test).
- **The text has usable information:** retrieval scores 0.282 with the wrong task, 0.415 with no text and
  0.501 with the right one (articulated: 0.195 / 0.349 / 0.515).

### 3.2 IoU-ranked Flow-DPO on Step 2: done, better IoU but no success gain

The idea was to replace the noisy success labels with clean IoU labels.

- **Samples** (`sge_goal/final_mask/sample_step2.py`, `run/final_mask/run_sample_step2.sh`, local):
  - released Step 2 × 4 seeds on 2,000 HF train tuples (fixed permutation, learned `M_i`);
  - each sample scored by IoU vs ground-truth `M_f`.
- **Pairs** (`run/final_mask/build_iou_pairs.py` → `iou_pairs.json`):
  - winner = best-IoU sample, loser = worst, kept if the gap ≥ 0.1;
  - 1,479 train / 83 held-out pairs, split by episode.
- **Training** (`run/final_mask/run_dpo_step2.sh`):
  - the Variant A trainer through `sge_goal/final_mask/train_flux_lora_lowmem.py` (startup peak ~29 GB
    instead of ~39 GB);
  - init and frozen reference = released Step 2 LoRA; anchor = original Step 2 loss with ground-truth
    `M_i`;
  - lr 1e-5, β 1000, 1 epoch = 184 updates (~46 s each).
- **Run 1 result** (`run/final_mask/training/iou_dpo_step2/metrics.jsonl`):
  - validation IoU (256 tuples, learned `M_i`) 0.330 → best 0.338 (step 106) → 0.334 at the end;
  - held-out pair accuracy 0.55–0.63;
  - no rollouts run.
- **Run 2 result** (lr 5e-5, 2 epochs = 368 updates, ~5 h,
  `run/final_mask/training/iou_dpo_step2_lr5e5/metrics.jsonl`):
  - validation IoU by checkpoint: 0.330 (start), 0.354 (74), 0.341 (148), 0.344 (222), 0.355 (296),
    0.364 (368, the last, = `best/`);
  - held-out pair accuracy 0.51–0.67, pair loss well above its starting 0.69 (4.8–8.4);
  - validation flow loss rose 0.183 → 0.201;
  - `best/` was chosen on the same 256 tuples, so 0.364 may be optimistic, and the checkpoint-to-checkpoint
    swings suggest noise of about ±0.01.
  - Still far below retrieval on validation (0.501).
- **Only 2,000 of the 22,000 train tuples were sampled** (× 4 seeds, 7.8 h, 3.63 s per mask), so this is not a
  full-scale test.
- **Run 2 checked** (`run/final_mask/run_iou_dpo_val.sh` → `run/final_mask/ioudpo_val/`):

  | Measure | Released / Ref | IoU-DPO | Difference (95% CI) |
  |---|---|---|---|
  | IoU, 710 held-out rows | 0.340 | 0.369 | +0.029 (0.024, 0.034) |
  | `va_val` success, 600 rollouts | 64.2 | 64.0 | −0.2 (−4.3, +4.2), 57 wins / 58 losses |

  | Family (contexts) | Ref | IoU-DPO | Difference (95% CI) |
  |---|---|---|---|
  | Articulated (81) | 58.6 | 62.3 | +3.7 (−4.9, 12.3) |
  | Lift / place / stack (117) | 67.9 | 67.5 | −0.4 (−7.3, 6.8) |
  | Push (49) | 56.1 | 45.9 | −10.2 (−18.4, −3.1) |
  | Rotate (53) | 71.7 | 75.5 | +3.8 (−4.7, 13.2) |

  The push drop is one of four post-hoc families, and one-step moved push by +10.2, so don't rely on it.
- **Why no gain (not proven):**
  - +0.03 IoU predicts only about 1–2 points (rough), which this test can't detect; it does exclude +5;
  - better masks didn't give better goals: L1 to the true end frame stayed at 15.52 → 15.56, though masks
    (agreement with Ref 0.74) and goals did change;
  - mask area grew 0.114 → 0.138, which raises IoU by hedging without being more correct (one-step shows the
    same pattern); `va_val` has no true masks to check precision;
  - both masks in a pair share one instruction, so nothing pushes the model to use language.
- **Decision:** drop IoU-DPO; don't combine it with counterfactual DPO (§5).

### 3.3 Retrieval (lookup) `M_f`: a CALVIN-only diagnostic

**Method.** No model is learned. For a query (image, instruction, learned `M_i`):
1. **Candidates:** train tuples of the same CALVIN task from other episodes. Instruction → task comes
   from `~/calvin/calvin_models/conf/annotations/new_playtable*.yaml` (34 tasks).
2. **Score:** IoU(query learned `M_i`, candidate ground-truth `M_i`) − α × standardised image L1, both at
   52×52.
3. **Prediction:** a pixel vote over the top-K candidates' ground-truth `M_f`.

| Version | Settings | Validation IoU | Test IoU (≥ 0.5) | CL1 |
|---|---|---|---|---|
| `run/final_mask/nn_baseline.py` | same instruction, α 0.1, K 5, vote ≥ 0.5 | 0.432 | 0.422 (35.9%) | 66.33 |
| `run/final_mask/tune_retrieval.py` | same task, α 0.3, K 25, vote ≥ 0.4 | 0.501 | 0.494 (51.5%) | 71.21 |
| Oracle: best of the 25 neighbours | – | 0.626 | – | – |

- **Tuning protocol:** tuned on the 966 validation tuples with learned `M_i`; test evaluated once.
  Output: `run/final_mask/retrieval_tuning.json`.
- **What mattered:** the task pool (+0.035) and a vote over more neighbours (+0.03).
- **What never helped:** centroid shift and the medoid. Candidates' ground-truth `M_i` rank better than
  their learned `M_i`.
- **Rollouts by task** (successes for tuned retrieval / Step 2 / ground-truth `M_f`, of n rows):

  | Task | n | Retrieval | Step 2 | Ground-truth `M_f` |
  |---|---|---|---|---|
  | `stack_block` | 40 | 20 | 10 | 22 |
  | `turn_on_led` | 27 | 27 | 17 | 27 |
  | `push_red_block_right` | 46 | 27 | 17 | 23 |
  | `turn_off_lightbulb` | 11 | 11 | 2 | 10 |
  | `push_into_drawer` | 41 | 11 | 22 | 23 |
  | `push_blue_block_left` | 43 | 29 | 34 | 37 |
  | `push_blue_block_right` | 43 | 17 | 18 | 29 |

  The largest shortfalls are block-pushing tasks. That fits the weakness below (fixed pixel positions),
  but it hasn't been tested directly.
- **Not a method:**
  - every test instruction appears verbatim in training (1087/1087 rows, 299 distinct);
  - CALVIN is one fixed scene and camera;
  - it uses CALVIN's hand-written task table;
  - it would fail on new tasks, scenes or object positions.
- **Use it only as:** (a) proof that Step 2 underuses its training data (a lookup beats it in-domain);
  (b) a point on the IoU → success curve. Label it "in-domain retrieval baseline" if reported.

### 3.4 One-step masks: not a new baseline

Threshold the model's one-step estimate at 64 (`run/final_mask/predict_onestep.py`, `run_onestep_val.sh`,
`analyze_onestep_val.py` → `run/final_mask/onestep_val/`).

- **Mask quality:** IoU 0.417 on the 966 validation rows, seed agreement 0.88, 8× faster than 10 steps.
- **Success:** 63.8 vs Ref 64.2, −0.3 (−5.5, +4.8), 79 wins / 81 losses.
- **By family (Ref / one-step):** articulated 58.6 / 55.6, lift-place-stack 67.9 / 68.8, push 56.1 / 66.3,
  rotate 71.7 / 63.2. Mask area 0.149, agreement with Ref 0.54.
- **Reading:** IoU alone doesn't select a model; judge by rollouts. Keep 10 steps.

### 3.5 Language test: Step 2 barely uses the instruction

`run/final_mask/diag_language.py` → `run/final_mask/language_test.json`. 96 validation rows from task groups
with opposites (push, rotate, drawer, slider, LED, lightbulb), same image and seed. 95 of 96 opposite swaps
change one word. Agreement with the original mask:

| Instruction changed to | Step 2 text only | `M_i` only | Both |
|---|---|---|---|
| Opposite task | 0.975 | 0.942 | 0.932 |
| Other wording, same task | 0.956 | 0.952 | 0.925 |
| Task from another group | 0.938 | 0.568 | 0.552 |

- Seed-to-seed agreement is 0.42, so noise changes the mask far more than the instruction.
- IoU with the truth: baseline 0.324, another group's text 0.321 (−0.003), its `M_i` 0.219 (−0.104, CI −0.136,
  −0.075).
- Other wording moves the mask more than the opposite meaning (+0.019, CI 0.009, 0.031), so sensitivity tracks
  text difference rather than meaning.
- `M_i` barely reacts to opposites either (IoU 0.977 between the masks). Direction has to enter through
  Step 2's text input.
- `M_i` is mostly the arm: by the paper's definition it is arm + moved objects. In six extreme rows inspected,
  "turn off the yellow lamp" → "lift the blue block" changed 18 pixels. So IoU may mostly score arm position
  (share not measured).

**Real masks do depend on the instruction** (train split, nearest scene per row, L1 < 6 on 32×32 images):

| Group | Same task | Opposite task | Model, opposite instruction (both) |
|---|---|---|---|
| Push | 0.665 | 0.314 | 0.949 |
| Rotate | 0.631 | 0.428 | 0.868 |
| Slider | 0.539 | 0.319 | 0.939 |
| LED | 0.521 | 0.422 | 0.945 |
| Lightbulb | 0.508 | 0.396 | 0.941 |

Drawer has no such pairs. Closer scenes (L1 < 3): push 0.708 vs 0.263 (n = 10), rotate 0.662 vs 0.533 (n = 40).

**Likely causes (not proven):**
1. **The data rarely needs the text.** Close-scene matches (L1 < 3): push 2,332 same-task vs 10 opposite, rotate
   2,447 vs 40. The image nearly gives away the task.
2. **Ground-truth `M_i` already marks which objects will move**, leaving mainly direction for the text.
3. **`M_i` lines up with the output by position**; text has no position.
4. **Noisy labels:** same-task masks agree only ~0.7, so learning direction lowers the loss less.
5. **The prompt:** the instruction is 4–8 of ~285 T5 tokens; the rest is a fixed paragraph. CLIP (233–237 tokens)
   is cut at 77, so it keeps the instruction, which comes first. Encoders are frozen.
6. **The loss has no such term:** flow MSE + 25 × channel consistency (σ < 0.35), no text dropout.

### 3.6 Same-scene pair supply

Scratch scripts (not kept in the repo). Counted on train data only.

Authors' masked rows (HF train, 21,998 with a known task). Only 7 exact images appear under 2+ different tasks.

| Scene L1 (32×32) | Rows with a different-task match | Same-object match | Real `M_f` IoU: same object, different task | Same task |
|---|---|---|---|---|
| < 1.5 | 95 | 51 | 0.482 | 0.687 |
| < 3 | 920 | 325 | 0.411 | 0.652 |
| < 6 | 14,139 | 5,438 | 0.343 | 0.581 |

- 35% of rows have a same-task match below L1 3 (7,615) and 4% a different-task one.
- 537 of the 920 matches are in the same video, so split by video.
- `M_i` between matched rows is only 0.49–0.55 IoU at L1 < 3, so each row's own `M_i` would leak the answer.
- Opposite-only pairs are scarcer: ~61 rows at L1 < 3, ~1,560 at L1 < 6.

CALVIN D demos by simulator state (`run/calvin/d_train`, 5,124 demos, no masks), start scene only:

| Tolerance (articulated / blocks) | Different-task pairs | Same object | Same object, arm < 5 cm |
|---|---|---|---|
| 1 cm / 0.5 cm | 312 | 247 | 59 |
| 2 cm / 2 cm | 1,071 | 570 | 178 |
| 3 cm / 4 cm | 2,243 | 813 | 200 |

Same-object pairs almost never cover articulated tasks (2 cm: drawer 2, slider 0), since an open drawer can only
close.

### 3.7 `M_i` dropout: failed the language test

`sge_goal/final_mask/train_step2_midrop.py`, `run/final_mask/run_midrop_step2.sh` →
`run/final_mask/training/midrop_step2/`, `run/final_mask/midrop_val/`.

- **Setup:** 1 epoch from the released LoRA, ground-truth `M_i`, lr 5e-5, batch 32 (settings of
  `diag_gtmi_step2`). Each row: 25% black `M_i`, 25% damaged (one shift / grow / shrink / cut, mean IoU 0.71 with
  the true `M_i`, like learned `M_i` at 0.715), otherwise unchanged. Validation untouched.
- **IoU, 256 rows:** 0.330 → 0.317 → 0.314 → 0.319 → 0.345 (steps 0 / 172 / 344 / 516 / 687).
- **IoU, 710 held-out rows:** 0.340 → 0.354, +0.014 (0.010, 0.018).

| Agreement with the original mask | Released | Dropout, real `M_i` | Dropout, black `M_i` |
|---|---|---|---|
| Opposite instruction | 0.975 | **0.971** | 0.960 |
| Task from another group | 0.938 | 0.921 | 0.889 |
| IoU with the truth | 0.324 | 0.331 | 0.231 |

- **Failed:** the bar was below ~0.7 for opposite instructions with real `M_i`. No rollouts run.
- **The image is a shortcut too:** with black `M_i` the model now produces real masks but still ignores the
  text (another group's text: 0.231 → 0.227). Push still reaches 0.396 with no `M_i`; drawer 0.107, slider 0.141.
- **Reading:** removing `M_i` doesn't force the text. Only rows where the image and `M_i` are the same and the
  answer flips can do that.

### 3.8 Prompt format: not the bottleneck

`run/final_mask/diag_text_embed.py` → `run/final_mask/text_embed_test.json`. Frozen CLIP-L and T5-XXL only, on the
96 language-test rows, for three prompt encodings: the current one (instruction + fixed paragraph to both
encoders), instruction only, and split (instruction only to CLIP, current to T5). Distances from the original
instruction's embedding:

| Instruction changed to | CLIP pooled, current | CLIP pooled, instruction only | T5 instruction tokens, current | T5, instruction only |
|---|---|---|---|---|
| Opposite task | 0.014 | 0.042 | 0.119 | 0.110 |
| Other wording, same task | 0.061 | 0.202 | 0.473 | 0.513 |
| Task from another group | 0.163 | 0.520 | 0.549 | 0.628 |

- The paragraph dilutes CLIP about 3×, but in every encoding the opposite instruction sits closer to the original
  than a rewording does. The opposite is further in only 1–10% of rows.
- Dropping the paragraph wouldn't make opposites distinguishable to the frozen encoders, so the prompt was left as
  is. The model has to learn direction from words that change by one token.

### 3.9 Counterfactual pairs

`run/final_mask/build_cf_pairs.py` → `run/final_mask/cf_pairs.json`. Image sheets: `sheet_cf_pairs.py` →
`run/final_mask/cf_pairs_sheets/`.

- **Rule:** two HF train rows with the same block colour and a different task, scene L1 < 6 (32×32), and the
  block in the same place. Same place means block IoU ≥ 0.5 by colour segmentation at 208×208, both ≥ 30 px.
  Each row's ground-truth `M_i` must cover ≥ 0.3 of its block (drops broken labels). Each row keeps at most 3
  partners.
- **Articulated tasks are left out:** their pairs are opposite states (LED on vs off), so the other row's
  instruction isn't valid for this image.
- **Why the block filter:** in the sheets, many pairs at L1 4–6 had the block on the shelf in one image and
  on the table in the other.
- **Split by episode:** 25% of episodes by hash are held out (48 episodes, 7,112 rows); they're also removed
  from the anchor rows in training.

| Split | Pairs | Rows | L1 < 3 | Real `M_f` IoU between the two | `M_i` IoU | Same video |
|---|---|---|---|---|---|---|
| Train | 537 | 555 | 56 | 0.374 | 0.512 | 47% |
| Held-out | 115 | 147 | 24 | 0.378 | 0.489 | 78% |
| HF validation | 1 | 2 | 0 | – | – | – |

- **Mostly push vs rotate and rotate left vs right;** few opposite push pairs. Train top pairs: push right vs
  rotate left 111, push right vs rotate right 90, rotate left vs rotate right 78.

### 3.10 Counterfactual Flow-DPO: done, negative

`sge_goal/final_mask/train_step2_cfdpo.py`, `run/final_mask/run_cfdpo_step2.sh` →
`run/final_mask/training/cfdpo_step2/`, `run/final_mask/cfdpo_val/cfdpo_step2/`.

- **Setup:** as in §5 of the previous version of this plan:
  - loss: L = flow MSE + 25 × channel consistency on anchor rows + (L_own + L_other) / 2;
  - init and reference = `midrop_step2/last`, β 300, λ 1, lr 5e-5;
  - each update: 8 pair items (both orientations) + 8 anchor rows;
  - 1.5 epochs = 201 updates (~54 s each), ~8.5 h with validations and stages.
- **Dropout:** anchor rows 25% black `M_i` + 25% damaged; pair rows 25% damaged, the same damage in all
  four terms.
- **Pair metrics** (fixed noise, 3 draws per pair; held-out 115 pairs, 115 train pairs). Chance is 0.5:
  - `text_acc`: E(M | right T) < E(M | wrong T), with only the text changed;
  - `cf_acc`: under the other row's text, prefers the other row's mask.

| | Released | Step 0 (midrop) | Step 201 |
|---|---|---|---|
| Held-out `text_acc` | 0.496 | 0.478 | 0.526 |
| Held-out `cf_acc` | 0.383 | 0.409 | 0.426 |
| Train `text_acc` | 0.574 | 0.522 | 0.565 |
| Train `cf_acc` | 0.313 | 0.330 | 0.357 |
| Train DPO accuracy | – | – | 0.49 (≈ 0.5 at every validation) |

- **Pair accuracy:** moves are within noise (±0.047 per 115 pairs). The run didn't fit its own training pairs.
  The text gap (relative error change from the instruction) stayed around 1e-4.
- **Language test:** opposite-instruction agreement 0.966 (midrop 0.971); the bar was < 0.7. Failed.
- **Held-out IoU (710 rows):** 0.345 vs released 0.340 (+0.004, CI 0.000, 0.009). That's below midrop's 0.354.
  Validation IoU (256 rows): 0.345 → 0.336.
- **Training signal was noisy:** per-update DPO loss jumped up to 8.9. Gradient norms of 4–47 were clipped to
  1.0, and held-out DPO loss rose to 1.09 from 0.69.
- **Decision rule:** pair accuracy rose on neither train nor held-out, so don't generate GR-MG rollouts yet.

### 3.11 Overfit tests on 16 train pairs

`run/final_mask/run_cfdpo_overfit.sh`.
- **Setup:** `--n-train-pairs 16 --no-anchor --skip-held --pair-mi-damage 0`, from `midrop_step2/last`. The
  pairs are scored on themselves (orientation a, 3 fixed noise draws, 16 pairs × 2 directions).
- **Length:** 120 updates = 30 passes.

| | DPO (β 300, lr 2e-4, clip 50) | Supervised `--sft-cf` (lr 2e-4, clip 1) |
|---|---|---|
| `text_acc`, step 0 → 120 | 0.50 → 0.56 | 0.50 → 0.66 |
| `cf_acc` | 0.19 → 0.13 | 0.19 → 0.38 |
| `own_acc` | 0.81 → 0.88 | 0.81 → 0.63 |
| Fixed-noise loss on the trained pairs | DPO 0.69 → 1.82 (worse) | flow ~0.04–0.06, flat |
| IoU, 32 val rows (no anchor, so it drifts) | 0.363 → 0.306 | 0.363 → 0.308 |
| Time per update | 46 s | 20 s |

- **DPO can't fit 16 pairs.** It learned "prefer row c's own mask" whatever the text says, and the per-update
  loss swung 0.2–12.9: the β 300 logits are driven by the noise draw.
- **Supervised moves the right way, slowly.**
- **Not a plumbing bug:**
  - each instruction has its own cached embedding;
  - the LoRA covers the text-stream modules (`add_q/k/v_proj`, `to_add_out`, `ff_context`);
  - the masks of these 16 pairs differ (mean IoU 0.43).
- **`--sft-cf` loss:** flow loss of M_c under T_c and M_o under T_o, both on row c's image and `M_i`.

### 3.12 Sampled masks on the pairs, and guidance

`run/final_mask/sample_cf_pairs.py` → `run/final_mask/cf_sample/overfit_samples.json`,
`guidance_midrop.json`.
- **Setup:** 10-step masks from row c's image and ground-truth `M_i`, under T_c and under T_o with the same seed.
  The 16 overfit pairs × 2 orientations × 2 seeds, plus 32 held-out pairs × 2 orientations.
- **Shift metrics:** text shift = 1 − IoU(P_c, P_o); seed shift = same text, other seed. Ground-truth masks
  differ by 0.57.
- **cf hit:** under T_o, the output is closer to M_o than to M_c.

| Checkpoint / setting | Text shift, train / held-out | Seed shift | cf hit, train / held-out | IoU under T_c with M_c, train / held-out |
|---|---|---|---|---|
| midrop, guidance 1 (as trained and released) | 0.036 / 0.045 | 0.544 | 0.27 / 0.39 | 0.451 / 0.438 |
| Supervised overfit | 0.052 / 0.053 | 0.514 | 0.34 / 0.36 | 0.399 / 0.383 |
| DPO overfit | 0.059 / 0.059 | 0.618 | 0.30 / 0.42 | 0.392 / 0.372 |
| midrop, embedded guidance 2.5 | 0.055 / 0.051 | 0.530 | 0.23 / 0.41 | 0.456 / 0.437 |
| midrop, embedded guidance 3.5 | 0.050 / 0.067 | 0.492 | 0.28 / 0.38 | 0.473 / 0.446 |
| midrop, true CFG 2 (negative = no instruction) | 0.072 / 0.076 | 0.530 | 0.23 / 0.42 | 0.459 / 0.445 |
| midrop, true CFG 4 | 0.120 / 0.113 | 0.512 | 0.27 / 0.41 | 0.466 / 0.450 |

- **The instruction barely moves the output:** about 15× less than the seed does.
- **Guidance amplifies the instruction's effect without direction:** true CFG 4 triples the text shift, but
  cf hit doesn't rise. So it's not that the signal is weak; midrop has no mapping from "left / right / rotate /
  lift" to where the mask goes.
- **Embedded guidance is 1.0 everywhere:** in training (`guidance=1.0` in the trainer), in the released inference
  config and in our scripts.
- **Side note to verify:** embedded guidance 3.5 slightly raises IoU (0.451 → 0.473 on these rows). Worth a check
  on the 710 held-out rows; not done.
- **Why the loss sees the signal weakly (likely, not proven):** the flow MSE is averaged over the whole latent,
  the two masks differ in a small part of it, and the per-step noise dominates. DPO, a difference of such
  differences, is worse.

### 3.13 Weighted and longer supervised overfits: the model can learn the mapping

`run/final_mask/run_cfsft_weighted.sh`, `run_cfdpo_overfit.sh` (+ `--resume`), `run_cfsft_resume_chain.sh` →
`run/final_mask/training/cfsft_{w20,w100_lr5e4,w0_s1000}/`, `run/final_mask/cf_sample/cfsft_*.json`.
- **Setup:** as §3.11 (16 train pairs, no anchor, no `M_i` damage, clip 1, from `midrop_step2/last`), `--sft-cf` with
  `--diff-weight` DW (latent cells where M_c and M_o differ weigh 1 + DW).
- **Runs:**
  - `cfsft_w20`: DW 20, lr 2e-4, 300 updates;
  - `cfsft_w100_lr5e4`: DW 100, lr 5e-4, 1000 updates;
  - `cfsft_w0_s1000`: DW 0 (plain), lr 2e-4, 1000 updates: the "too few updates or weighting?" control.
- **Where:** `cfsft_w20` and updates 0–600 of the other two ran on a second server; 600–1000 resumed here
  (2026-11-09/10, ~19.5 s per update alone, ~36 s sharing the GPU). The data order is reseeded at the resume.
- **Sampled masks** (`sample_cf_pairs.py`, as §3.12; train = the 16 pairs × 2 seeds, held-out = 32 pairs):

| Checkpoint | Text shift, train / held-out | Seed shift | cf hit, train / held-out | IoU under T_o with M_o, train / held-out | IoU under T_c with M_c, train / held-out |
|---|---|---|---|---|---|
| midrop (start) | 0.036 / 0.045 | 0.544 | 0.27 / 0.39 | 0.372 / 0.393 | 0.451 / 0.438 |
| `cfsft_w20` (300) | 0.093 / 0.105 | 0.628 | 0.44 / 0.47 | 0.364 / 0.353 | 0.404 / 0.366 |
| `cfsft_w100_lr5e4` (1000) | 0.424 / 0.406 | 0.429 | 0.52 / 0.58 | 0.414 / 0.407 | 0.443 / 0.406 |
| **`cfsft_w0_s1000` (1000)** | **0.467 / 0.493** | 0.361 | **0.70 / 0.61** | **0.519 / 0.456** | **0.548 / 0.462** |

- **Fixed-noise metrics at the last step:**

| Run | `cf_acc` | `text_gap` | Val IoU, 32 rows (no anchor, drifts) |
|---|---|---|---|
| midrop (step 0) | 0.19 | 0.001 | 0.364 |
| `cfsft_w20` (300) | 0.38 | 0.004 | 0.311 |
| `cfsft_w100_lr5e4` (1000) | 0.50 | 0.134 | 0.299 |
| `cfsft_w0_s1000` (1000) | 0.38 | 0.502 | 0.344 |

- **Updates were the missing piece, not weighting.** The text effect appears only after ~600 updates (text gap
  0.04 at 600 → 0.50 at 1000 for DW 0). Plain loss beats DW 100 on every sampled metric.
- **It generalises within the pair distribution:** on 32 held-out pairs (episodes never trained), cf hit
  0.39 → 0.61 and IoU with the asked-for mask 0.393 → 0.456, from 16 training pairs. 64 cases, one seed: about
  ±0.06.
- **The instruction now moves the output more than the seed does** (text shift 0.47 vs seed shift 0.36).
- **Fixed-noise `cf_acc` is a poor proxy:** 0.38 for the run whose sampled cf hit is 0.70. Its step-0 `text_acc`
  for the same midrop checkpoint was 0.50 here and 0.69 on the second server. Judge by sampled masks.
- **Decision:** cf hit 0.70 is just under the item 1 table's ≥ 0.8 bar, but its 0.4–0.8 row (DW 100, lr 5e-4,
  more updates) is done, the text shift is ≫ 0.05 and held-out pairs moved too → item 2 with plain `--sft-cf`
  (DW 0), lr 2e-4, ≥ 1000 updates.

### 3.14 Counterfactual supervised training on 537 pairs: done, negative

`run/final_mask/run_cfsft_step2.sh` → `run/final_mask/training/cfsft_step2/`,
`run/final_mask/cf_sample/cfsft_step2_held115.json`, `run/final_mask/cfdpo_val/cfsft_step2/`. Finished
2026-11-10 21:21 (`CFSFT_DONE`).

- **Setup:** as planned (plain `--sft-cf`, DW 0, all 537 train pairs, anchor rows on, pair `M_i` damage 0.25,
  lr 2e-4, clip 1, 1000 updates from `midrop_step2/last`). 51–62 s per update on the shared GPU.
- **Sampled masks** (`sample_cf_pairs.py`; held-out = all 115 pairs, train = the 16 overfit pairs × 2 seeds):

| | Text shift, train / held-out | cf hit, train / held-out | IoU under T_o with M_o, train / held-out | IoU under T_c with M_c, train / held-out |
|---|---|---|---|---|
| midrop (start) | 0.036 / 0.050 | 0.27 / 0.38 | 0.372 / 0.371 | 0.451 / 0.415 |
| `cfsft_step2` (1000) | 0.325 / 0.302 | 0.36 / 0.47 | 0.385 / 0.357 | 0.427 / 0.389 |

- **Held-out IoU (710 rows):** 0.306 vs released 0.340. The bar was ≥ 0.340. Failed.
- **Validation IoU (256 rows):** 0.345 → 0.244 (step 200) → 0.298 (step 1000).
- **Language test** (agreement with the original mask, text changed only): opposite 0.797 (bar < ~0.7), other
  wording 0.900, another group 0.736. IoU with the truth on these rows 0.265 (released 0.324).
- **Reading:** the instruction now moves the mask (text shift 0.05 → 0.30), but not toward the right mask: held-out
  cf hit stays below chance, IoU with the asked-for mask fell, and overall mask quality fell. The 16-pair result
  (§3.13) did not carry over to 537 pairs with anchor rows in 1000 updates.
- **Decision:** no rollouts. This is the sixth negative result on fine-tuning FLUX Step 2 (supervised, success-DPO,
  IoU-DPO, `M_i` dropout, counterfactual DPO, counterfactual supervised). Stop fine-tuning it; see §5.

---

## 4. Jobs (as of 2026-11-13)

- **Done:** `run/final_mask/run_mf_eval.sh` (2026-11-13 20:13 → 2026-11-14 05:08, `MF_EVAL_DONE`): the pilot's masks on all 1087 test rows
  (`run/CALVIN-EVALS/sge_goal_union_mfpred/`) → test `M_f` IoU next to Step 2 and retrieval
  (`run/eval_sge_goal_union_mfpred/test_mask_iou.json`) → released Step 3 (default seed, as `sge_goal_union_ier`)
  → GR-MG CL1–5 table. Compare: Ref 62.74, retrieval 71.21, ground-truth `M_f` 72.86, ground-truth goals 73.51.
  Log `run/logs/fm_mf_eval.log`. Expected ~11 h (retrieval's run: Step 3 ~7 h, rollouts ~4 h).
  - **Test `M_f` IoU (1087 rows): `mfpred` 0.525 vs retrieval 0.494, Step 2 0.341** (the last two match their
    earlier numbers). Mean area 0.129.
  - **CL1–5 (`run/eval_sge_goal_union_mfpred/table.csv`):**

    | `M_f` | CL1 | CL2 | CL3 | CL4 | CL5 |
    |---|---|---|---|---|---|
    | Ground-truth goals | 73.51 | 63.25 | 51.15 | 42.03 | 36.84 |
    | Ground-truth `M_f` | 72.86 | 58.63 | 44.71 | 34.05 | 29.08 |
    | **Predictor (`mfpred`)** | **70.93** | **54.29** | **37.25** | **24.84** | **18.83** |
    | Retrieval (`nnmf2`) | 71.21 | 52.03 | 32.45 | 19.30 | 13.64 |
    | Released Step 2 (Ref) | 62.74 | 36.40 | 14.38 | 5.16 | 2.55 |

  - Paired at CL1 (exact McNemar, 1087 rows): vs Ref **+8.19, 165 / 76, p = 1e-8**; vs retrieval −0.28, 62 / 65,
    p = 0.86 (tied); vs ground-truth `M_f` −1.93, 62 / 83, p = 0.10; vs ground-truth goals −2.58, p = 0.012.
  - Where the rest of the gap is (2026-11-15, `run/final_mask/ambiguous_instructions.{txt,json}`,
    `mfpred_task_breakdown.txt`): 791 clean test rows: `mfpred` 84.8 vs ground-truth `M_f` 83.9 (no gap). 135 rows
    whose instruction names no colour while ≥2 blocks are visible (`push_into_drawer`, `stack_block`,
    `unstack_block`, `place_in_slider`, `place_in_drawer`): 45.9 vs 65.2, i.e. the whole gap (+26 rows; 22 of them
    `push_into_drawer`, where Step 3 draws the held block instead of the pushed one). 159 rows (14.6%) whose HF
    instruction disagrees with the CALVIN task the rollout is scored on (e.g. "slide the door left" scored as
    `lift_red_block_slider`): ~23% for every method, ground-truth goals 20%, so an equal handicap that caps CL1.
    Colour-free block instructions are 14.4% of train, so the predictor saw them.
  - **Naming the block (oracle colour from the ground-truth goal), `push_into_drawer`, 38 rows**
    (`run/final_mask/run_pid_named.sh`, `pid_named_summary.json`, `pid_named_breakdown.txt`,
    `mask_examples/push_into_drawer/named_vs_mfpred.png`; the policy keeps the original instruction):
    named → predictor + Step 3 **18/38** vs `mfpred` 1/38 (18 wins / 1 loss, p = 8e-5); named → Step 3 only, old
    mask: **0/38**; ground-truth `M_f` 23/38, Ref 22/38. By colour (named / ground-truth `M_f`): red 5/0 of 7,
    blue 3/8 of 16, pink 10/15 of 15. Worth ~+1.6 CL1 over all 1087 rows.
    Mechanism: the colour name changes the *mask*, not Step 3 (Step 3 ignores the text; cf. §3.5). The named mask
    drops the drawer-floor blob and keeps only the arm region, so Step 3 no longer drops the held block into the
    drawer; the goal turns cautious and the policy's language does the rest (success pattern mirrors Ref). The
    predictor never saw a colour in `push_into_drawer` instructions, so it does not yet place the named block.
    A real fix: colour-name the ambiguous training instructions (colour read from ground-truth goals) and retrain;
    at test time the colour must come from the image (detector or VLM).
  - Closes 81% of the Ref → ground-truth-`M_f` gap at CL1 and 61% at CL5. Above retrieval at CL2–5 (CL5 +5.2);
    those are products of CL1 rows over chain skeletons, so no per-row test; treat as supporting, not proof.

- **Done:** `run/final_mask/run_mf_val.sh` (2026-11-13 12:40 → 18:06): the pilot's masks (`best.pt`, threshold 0.5)
  → 710-row held-out IoU vs released (paired), masks for the 300 `va_val` contexts (`run/CALVIN-EVALS/va_val/mfpred/`),
  released Step 3 (seed 5000), 600 rollouts, paired comparison with Ref 64.2 → `run/final_mask/mfpred_val/`. Log
  `run/logs/fm_mf_val.log`. Each stage waits for free GPU memory and retries (the first launch at 12:40 hit an OOM
  at batch 4 when another user took memory; relaunched 13:00 at batch 1).
  - **710-row held-out IoU: 0.537 vs released 0.340, +0.197 (95% CI 0.185, 0.209)** (IoU-DPO was +0.029, midrop
    +0.014). Caveat: the checkpoint was selected on all 966 validation rows, these included.
  - `va_val` masks: 300 written, mean area 0.128 (Ref ~0.114, IoU-DPO 0.138, one-step 0.149), none empty, IoU with
    Ref's Step 2 masks 0.40. Step 3 done 13:17 → 14:28 (300 goal images).
  - Rollouts: at 14:28 six of eight shards hit an OOM while loading (another user's 25 GB job started at the same
    time); shards 1 and 7 finished (152 rollouts). Stage 4 now starts shards one at a time once 3.5 GB is free and
    relaunches crashed shards (they append only missing records). Resumed 15:53.
  - Partial (170 of 600 rollouts, 15:59): 79.4% vs Ref 55.3% on the same contexts.
  - **Final (18:06, `MF_VAL_DONE`, `run/final_mask/mfpred_val/summary.json`): `va_val` success 80.8 vs Ref 64.2,
    +16.7 (95% CI +11.5, +21.8), 140 wins / 40 losses.** Ground-truth end-frame goal is 85.7, so this closes ~78%
    of the Ref → ground-truth-goal gap. Every family gains: articulated 58.6 → 84.0, push 56.1 → 75.5,
    lift/place/stack 67.9 → 79.9, rotate 71.7 → 83.0. First Step 2 change to move success (IoU-DPO −0.2, one-step
    −0.3).
  - Caveats: one pilot checkpoint and one Step 3 seed (5000, same as Ref); checkpoint chosen on HF validation IoU,
    not on `va_val`. Next: CALVIN CL1–5 eval (Ref 62.74, ground-truth `M_f` 72.86, retrieval 71.21).
- **Done:** the §5.1 go/no-go pilot, `run/final_mask/run_mf_pilot.sh` (2026-11-11 15:26 → 21:36, `MF_DONE`;
  2 epochs = 4,382 updates). Trainer `sge_goal/final_mask/train_mf_predictor.py`, output
  `run/final_mask/training/mfpred_pilot/` (`best.pt` = last step), logs `run/logs/fm_mf_pilot.log`,
  `run/logs/fm_mf_train_mfpred_pilot.log`. **Passed the pilot gate:**

  | Step | Val IoU (966, learned `M_i`, t 0.5) | Precision / recall | Area ratio | Opposite / rewording / other-family agreement | Held-out cf hit (230) | Text shift |
  |---|---|---|---|---|---|---|
  | 0 (Step 1 ckpt + `M_i` prompt) | 0.316 (copy `M_i` 0.312) | 0.48 / 0.47 | 0.92 | 0.986 / 0.992 / 0.827 | 0.50 | 0.054 |
  | 750 | 0.499 | 0.60 / 0.76 | 1.21 | 0.835 / 0.962 / 0.373 | 0.71 | 0.379 |
  | 4382 (final) | **0.532** | 0.67 / 0.72 | 1.04 | **0.778** / 0.962 / 0.323 | **0.62** | 0.393 |

  For comparison: retrieval 0.501 (tuned on the same 966 rows; this run also selects on them), FLUX Step 2 ~0.33–0.35;
  FLUX opposite agreement 0.975 (rewording 0.956, other family 0.938); best FLUX held-out cf hit 0.47. Still open: the
  < 0.7 opposite bar, IoU on the 710 rows FLUX was scored on, and `va_val` rollouts (nothing downstream run yet).
- **Done:** `run/final_mask/run_cfsft_step2.sh` reached `CFSFT_DONE` on 2026-11-10 21:21 (§3.14). Logs:
  `run/logs/fm_cfsft_step2.log`, `run/logs/fm_cfdpo_train_cfsft_step2.log`.
- **Done:** the §3.13 overfits (weighted 20 / 100, plain 1000 updates), finished 2026-11-10 01:10.
- **`run_cfdpo_overfit.sh` doesn't retry;** `run_cfdpo_step2.sh`, `run_cfsft_step2.sh` and
  `run_cfsft_resume_chain.sh` do.
- **FLUX base cache:** `~/.cache/huggingface/hub` was empty on 2026-11-09 and FLUX.1-Kontext-dev was downloaded
  again (~34 GB, ~30 min, needs the HF login).
- **Earlier:**
  - `run_midrop_step2.sh` finished 2026-11-04;
  - `run_cfdpo_step2.sh` reached `CFDPO_DONE` on 2026-11-06 10:59 (§3.10).

---

## 5. Next steps (plan of 2026-11-11)

**Direction changed.** Fine-tuning FLUX Step 2 is stopped (§3.14). Step 2 is replaced by a small non-generative
mask predictor; Step 3 stays FLUX and still paints the goal inside the mask. None of the ideas below has been
built or tested yet.

**Paper claim aimed for:** in spatially grounded goal generation the "where" stage (`M_f`) is the bottleneck and it
ignores language; a language-grounded predictor fixes that (Idea 1), and adapting the policy to generated goals
pushes past the frozen-policy ceiling of 73.51 CL1 (Ideas 2 and 3).

**Order:**
1. Label audit + learning curve (2–3 days).
2. Idea 1: the one-day go/no-go pilot first (§5.1), then the full predictor through the `va_val` gate.
3. Idea 2A, with Idea 3 in parallel on logged rollouts.
4. Idea 2B only if 2A helps.
5. Final evaluation, once (§5.5).

### 5.1 Idea 1: language-grounded final-mask predictor (core, ~1–1.5 weeks)

- **Why deterministic (reviewed 2026-11-11):**
  - IoU and the downstream pipeline reward the consensus mask, not a sample: single sample 0.349, vote of 8 0.411,
    one-step 0.417, retrieval vote 0.501 (§3.1, §3.3, §3.4). BCE + Dice learns that consensus directly. Nothing
    downstream needs mask diversity, and Step 3 handles consensus masks (retrieval: 71.21 vs 72.86 CL1).
  - The diffusion objective is what hid the language signal: per-step noise swamps the small region where two
    counterfactual masks differ (§3.12). Per-pixel BCE has no injected noise, so the 537 pairs give a direct gradient.
  - A generative model reproduces the label distribution, bad labels included; a deterministic one averages them out.
  - Text enters a trainable, early-fusion BEiT-3 that sees only the instruction, not frozen CLIP / T5 (§3.8).
  - Step 1 already reaches 0.715 with this architecture and loss, and a run takes hours rather than days.
- **What a deterministic model doesn't fix:** the data rarely needs the text (§3.5), so a BCE model will also take
  the image / `M_i` shortcut unless the pairs are oversampled and the language test is a gate. And higher IoU hasn't
  meant more success (one-step, IoU-DPO), partly through larger hedged masks.
- **Model:** start from the Step 1 EVF-SAM checkpoint (0.715 on `M_i`).
  - `M_i` enters through SAM's dense mask-prompt input. This needs new code: Step 1 passes `masks=None` and
    `multimask_output=False` (`sge_goal/grounding/learned_ier/ier_model.py`, `forward`).
  - **Single mask output first.** SAM's three-mask output (train only the best of three, pick with the predicted-IoU
    head) is an ablation, added only if single-output errors are clearly bimodal (where the arm stops, which block is
    stacked on). If used, report IoU with the head's pick, never the oracle pick: best-of-three with the answer is
    optimistic, and the head is a new place to fail.
  - Ablation: predict `M_f` from image + text only, no `M_i`, to measure how much `M_i` leaks the answer.
- **Loss:**
  - BCE + Dice, as in Step 1.
  - The 537 counterfactual pairs (§3.9) as extra rows: same image and `M_i`, other instruction, other mask.
    **Oversample them to ~10–20% of each batch**; at their natural 537 / 22k share they would be swamped.
  - Train on learned `M_i` (what inference sees), mixed with ground-truth and damaged `M_i`.
  - Optional, training only: a 34-way task classifier on the fused text token. It uses the CALVIN task table in
    training, which must be stated.
- **Threshold and area:** choose the output threshold on validation for precision, not IoU alone (§1: precision ≥ 0.7
  loses almost nothing). Report the predicted / true mask area ratio next to every IoU; one-step and IoU-DPO raised
  IoU by growing the mask (area 0.114 → 0.138–0.149) with no success gain.
- **Go/no-go pilot (~1 day, before the full build):** fine-tune the Step 1 checkpoint on `M_f` with the oversampled
  pairs and `M_i` as a mask prompt, single output. Continue only if validation IoU is heading past ~0.45 and the
  opposite-instruction agreement (`diag_language.py`) has clearly dropped from 0.975. Otherwise audit the labels first.
- **Candidates for Idea 3:** a deterministic model still gives several masks: a few thresholds, the three-mask head,
  or Step 3 seeds on one mask.
- **Instruction embedding:** EVF-SAM's BEiT-3 image-text encoder, trainable, instruction only (no fixed paragraph).
  Not frozen CLIP / T5 (§3.8). A learned task-ID embedding only as an "oracle task" ablation.
- **Label audit** (some ground-truth masks cover most of the desk, e.g. test rows 801 and 1051; same-task masks
  agree only ~0.7). Checks, cheapest first:
  1. Area: far above the task's usual size, or below ~30 px.
  2. Agreement with the real change: compare `M_i ∪ M_f` with the pixels that changed between `I_o` and `I_e`.
  3. Neighbour agreement: against the vote of same-task near scenes (`tune_retrieval.py` machinery). Down-weight,
     don't delete.
  4. Cross-fitted model disagreement: folds split by episode.
  - Repair flagged rows by re-segmenting the changed region with SAM, or drop them.
  - Validate with rollouts: a cleaned ground-truth `M_f` should beat the uncleaned one on `va_val`-style contexts.
  - Never clean test labels for the headline number.
- **Learning curve:** train on 25 / 50 / 100% of the train tuples. Only if IoU still rises at 100% is new data
  (§5.4) worth setting up.
- **Bars:**

  | Check | Bar |
  |---|---|
  | Validation IoU, 966 rows, learned `M_i` | above retrieval's 0.501, with predicted / true area ≈ 1 |
  | Opposite-instruction agreement (`diag_language.py`), checked at every validation, not only at the end | below 0.7 |
  | Held-out counterfactual pairs (115) | cf hit well above 0.5 |
  | Held-out wordings and held-out object-direction combinations | close to the seen-wording score |
  | `va_val` rollouts, 600 paired | above Ref 64.2, CI excluding 0 |
  | 1087 test rows, once, frozen GR-MG | at or above retrieval's 71.21 CL1, with no task table |

  If the IoU bar fails, stop and look at the labels before trying anything else.
- **Unseen-instruction evaluation** (all 1087 test instructions appear verbatim in training):
  1. Unseen wordings: hold out ~20% of the 299 distinct wordings per task from training; or paraphrase test
     instructions and give the paraphrase to the mask model only (original text for Step 3 and the policy).
  2. Same scene, different instruction: the 115 held-out counterfactual pairs.
  3. Unseen combinations: leave out one object-direction combination (e.g. "push blue block left") and test on it.
  4. New tasks or scenes: out of scope; state as a limitation.

### 5.2 Idea 2: adapt the policy to generated goals (~1–2 weeks)

With real goal frames the frozen policy reaches only 73.51 CL1, so the policy is the larger cap. Training code:
`downstream/calvin/gr_mg/policy/training`.

- **2A, supervised:** generate goals for the 5,124 `d_train` demos with our pipeline; fine-tune GR-MG on a mix of
  real and generated goals. No rollouts needed for labels.
- **2B, success-filtered self-imitation:** roll out with generated goals, keep the successes, add them to the
  training data, repeat. 233 rollouts/h at ~64% success ≈ 150 new successful trajectories per hour.
- **Ablation:** condition the policy on the mask alone, no goal image. If it holds, Step 3 can be skipped at
  inference.
- **Controls:** the same fine-tuning on the Ref pipeline's goals; a text-only policy with the same budget; start
  states disjoint from the 214 test start frames. State that this uses simulator interaction the paper didn't.

### 5.3 Idea 3: success critic that picks the goal (~1 week, can overlap)

- Train a small classifier `(I_o, T, mask or goal) → P(success)` on logged rollouts (the 2,400 pilot rollouts and
  the `va_val` runs).
- At inference, generate several candidates (the three SAM masks × a few Step 3 seeds) and keep the top-ranked one.
  No gradient goes through a generator.
- Limit: 13% of outcomes flip, which caps the critic's accuracy. Test offline on held-out rollouts first.

**RL across policy and goal generator.** Use: 2B, the critic, and hindsight relabelling (a rollout's actual end
frame + CALVIN's task oracle gives a reachable `(I_o, T, I_e)` tuple; its masks need the authors' pipeline). Avoid:
policy gradients or DPO through FLUX, a VLM-score reward, and on-policy RL of the full GR-MG on the shared A6000.

### 5.4 New data with the authors' pipeline (only if the learning curve says so)

- **What exists** (checked 2026-11-11, sibling folder `../Data-Processing-Optimisations/`, read on request): XMem code
  and weights (`XMem/saves/XMem.pth`, `XMem-s012.pth`), SAM code and `sam_vit_h_4b8939.pth`, `loftr_src/` and
  `loftr_weights/`, `evf_sam_model/`, a `Test_Data/` set with XMem output. `YxZhang/evf-sam` is in the HF cache.
- **Missing:** the `lgie_dp` conda env (`environment.yml` is there); BLIP-2 (`Salesforce/blip2-flan-t5-xl`) is not
  cached.
- **Open:** that folder's `data_processing_v3.py` differs from `data_pipeline/data_processing_v3.py` here. Find out
  which produced the released masks before generating anything.
- **When needed:** symlink `XMem/`, `segment-anything/`, `sam_vit_h_4b8939.pth` and `loftr_weights/` into
  `data_pipeline/` (not copied, ~3.3 GB); outputs go under `run/`.
- **Best use: GR-MG same-start rollouts** (the paper author's suggestion). Run several instructions on the same
  object from one start state, using `--conditioning text_only` (black goal, 59.0 CL1 in the paper).
  - **Why:** exact pairs that exist no other way, and goals the policy can reach.
  - **Cost:** 233 rollouts/h measured (8 shards), so ~17 h for 1,000 scenes × 4 instructions, an upper limit of about
    2,100 pairs at 59% success. Plus pipeline time, not yet measured.
  - **Masks must come from the authors' pipeline** (`data_pipeline/data_processing_v3.py`), not the simulator, to match
    training labels. It isn't runnable yet (see "Missing" above).
  - **Changes needed:** save every frame; keep running after success, since the pipeline picks `I_e` at release; one
    shared `M_i` per start state.
  - **Check first with ~60 rollouts** (about 20 scenes × instruction, its opposite, the same instruction again): the
    tuple survival rate, whether paired rollouts get the same `I_o`, and whether opposites differ more than repeats.
  - **Pipeline settings:** don't upload to Hugging Face (its default); put all new rows in train, not its hash split.
  - **Limits:** environment D only; skewed to what the policy does well (push-left 0.38–0.50 even with true goals).
  - **Full videos if needed for real demos:** re-stream `ducido/calvin_task_D_D_scale_100_lerobo_format`, or test
    re-rendering from the per-frame states in `run/calvin/d_train`.
- **Different-object pairs,** with shared `M_i = M_i^a ∪ M_i^b`, to reach articulated tasks (52 of the 110-row gap).
  They teach which task, not which direction, and each row's own `M_i` would leak the answer.

### 5.5 Final evaluation

The best `M_f` predictor on all 1087 test rows, once (CL1–5), cluster bootstrap over start frames vs
`sge_goal_union_ier`, `nnmf`, `nnmf2` and `gtmf`. Select only on HF validation and `va_val`. CL2–5 are products of
CL1 successes, not closed-loop rollouts (§1); say so if reported.

**Second benchmark.** The paper also covers BridgeDataV2 and LIBERO. Running only the language test (§3.5) on one of
them would show the diagnosis isn't CALVIN-specific. Only the `calvin` checkpoints are under `run/ckpts/`.

**Not recommended:**
- adding IoU-DPO to counterfactual DPO: no success gain, may reward hedging, adds no language signal, and its large
  gradients (norm ~72 against a clip of 1.0) could crowd out the new loss;
- original-image dropout: the model needs the image to locate things;
- counterfactual losers from a completely different scene: the image alone rejects them, so language isn't needed;
- RL as the main method: 2,400 rollouts gave 76 Step 2 pairs, with 13% label flips;
- more plain supervised or success-DPO fine-tuning of FLUX Step 2 (both flat), or one-step as the baseline (§3.4);
- more counterfactual Flow-DPO in the §3.10 form (β 300, one noise draw per term): it can't fit 16 pairs (§3.11);
- guidance alone as the fix for language: it amplifies the text effect without direction (§3.12).
- more fine-tuning of FLUX Step 2 in any form: six negative results (§3.14);
- the Phase II proposal's iterative RL as written (`SGE_Goal_Phase_II_Proposal-2.pdf`): three of its four reward
  terms are maximised by not editing, its VLM score is weak on direction, and it predicts both masks at every
  iteration, which multiplies the `M_f` bottleneck;
- training FLUX from scratch, or a fresh LoRA with the released recipe: 22k tuples, and the data rarely forces the
  model to read the text (§3.5).

**Compute (measured on the A6000):** 1.05 s/sample, 29.9 GB peak, 6.4 h per epoch of 22k. 22 epochs ≈ 6 days. A requested
RTX Pro 6000 is assumed ~2.5× faster (the proposal's assumption, not measured): 22 epochs ≈ 2.5–3 days.

---

## 6. Files from the final-mask work (all on `main` since 2026-11-07)

| File | Purpose |
|---|---|
| `run/final_mask/run_diag.sh`, `make_folders.py`, `analyze_fer_diag.py` | GT-`M_f` oracle eval + Step 2 sampling diagnostics (committed) |
| `run/final_mask/nn_baseline.py`, `run_nn_eval.sh` | First retrieval `M_f` + its eval, 66.33 (committed) |
| `sge_goal/final_mask/sample_step2.py` | Step 2 × K samples per train tuple, IoU-scored; resumable |
| `sge_goal/final_mask/modal_sample_step2.py` | Same on Modal (app `sge-final-mask`, volume `sge-variant-a`) |
| `sge_goal/final_mask/train_flux_lora_lowmem.py` | Variant A trainer with a lower startup memory peak |
| `run/final_mask/run_sample_step2.sh` | Local 2,000 × 4 sampling → `run/final_mask/step2_samples/` (gitignored) |
| `run/final_mask/build_iou_pairs.py` → `iou_pairs.json` | IoU-ranked DPO pairs |
| `run/final_mask/run_dpo_step2.sh` | IoU Flow-DPO on Step 2 (env: NAME, LR, EPOCHS, VAL_EVERY) |
| `run/final_mask/tune_retrieval.py` → `retrieval_tuning.json` | Retrieval tuning; `--write-test-folder` |
| `run/final_mask/run_nn2_eval.sh` | Tuned retrieval → Step 3 → 1087-row eval |
| `run/final_mask/training/` | DPO and dropout checkpoints and metrics |
| `run/final_mask/diag_step2_cause.py`, `diag_step2_controls.py` → `step2_cause.json`, `step2_controls.json` | Change one input at a time (§3.1) |
| `run/final_mask/score_step2_ckpts.py` | Paired IoU on the 710 rows not used for selection; `--ref` reuses saved per-row scores |
| `run/final_mask/predict_onestep.py`, `run_onestep_val.sh`, `analyze_onestep_val.py` → `onestep_val/` | One-step masks; `analyze_onestep_val.py --variant --dir` compares any variant with Ref |
| `run/final_mask/run_iou_dpo_val.sh` → `ioudpo_val/` | IoU-DPO held-out IoU + `va_val` rollouts |
| `run/final_mask/diag_language.py` → `language_test.json` | Language test; `--checkpoint-dir`, `--black-mi` |
| `sge_goal/final_mask/train_step2_midrop.py` | Step 2 training with `M_i` dropout (`--mi-drop`, `--mi-damage`) |
| `run/final_mask/run_midrop_step2.sh` → `midrop_val/` | Dropout training + language tests + held-out IoU |
| `run/final_mask/diag_text_embed.py` → `text_embed_test.json` | Prompt-format check on the frozen text encoders (§3.8) |
| `run/final_mask/build_cf_pairs.py` → `cf_pairs.json`; `sheet_cf_pairs.py` → `cf_pairs_sheets/` | Counterfactual pairs + image sheets (§3.9) |
| `sge_goal/final_mask/train_step2_cfdpo.py` | Counterfactual trainer: DPO (default) or `--sft-cf` [`--diff-weight`]; `--n-train-pairs`, `--no-anchor`, `--skip-held`, `--eval-only` |
| `run/final_mask/run_cfdpo_step2.sh` → `training/cfdpo_step2/`, `cfdpo_val/` | Full counterfactual DPO + language test + held-out IoU (§3.10) |
| `run/final_mask/run_cfdpo_overfit.sh` | 16-pair overfit tests (env: NAME, INIT, LR, BETA, CLIP, STEPS, NPAIRS, VAL_EVERY, EXTRA, PY) (§3.11) |
| `run/final_mask/run_cfsft_weighted.sh` | Weighted supervised overfit + sampled masks (env: NAME, DW, STEPS, INIT, PY) (§3.13) |
| `run/final_mask/run_cfsft_resume_chain.sh` | Resumes the two §3.13 overfits from update 600, one after the other, then samples masks |
| `run/final_mask/run_cfsft_step2.sh` → `training/cfsft_step2/`, `cfdpo_val/cfsft_step2/`, `cf_sample/cfsft_step2_held115.json` | Counterfactual supervised training on 537 pairs + sampled masks + language test + held-out IoU (env: NAME, LR, MAX_STEPS, VAL_EVERY, DW, PY) (§5 item 2) |
| `run/final_mask/sample_cf_pairs.py` → `cf_sample/` | Sampled masks on pairs under both instructions; `--setting name=G:C` for guidance (§3.12) |
| `run/calvin/fetch_d_val.sh`, `extract_d_val.py` → `run/calvin/d_val/` (gitignored) | CALVIN-D validation h5 (all frames) + 64×64 frame cache (§0) |
| `run/calvin/build_mapping_v2.py` → `run/eval_inputs/hf_calvin_mapping_v2.json`; `build_chains_v2.py` → `chain_skeletons_v2.json` | Rebuilt HF-test → CALVIN mapping and chains (§0) |
| `run/calvin/oracle_check_v2.py` → `oracle_check_v2.{txt,json}`; `mapping_v2_checks.txt` | Task-oracle and distance checks of the v2 mapping |
| `run/calvin/run_eval_v2.sh` → `run/eval_v2/` | v2 re-eval (env `METHODS`, `AGG_METHODS`, `MAX_JOBS`, `MEM_MIN`); `cl1_breakdown_v2.txt` |
| `run/final_mask/split_clean_ambiguous.py`, `ambiguous_*`, `count_ambiguous_train.py` | Clean vs colour-free ambiguous rows (test and train) |
| `run/final_mask/predict_mf.py`, `run_mf_{pilot,val,eval}.sh`; `sge_goal/final_mask/train_mf_predictor.py` | The `M_f` predictor (§4, §5.1) |
| `run/final_mask/colour_rule/` (`rule.py`, `calib.py`, `apply_test.py`, `rules.py`, `run_all_colours.sh`, `rules_compare.txt`) | Test-time colour rule and rule comparison (§0.1) |
| `run/final_mask/run_pid_v2_{oracle,rule,colour}.sh`, `run_pid_named.sh` | Colour-named `push_into_drawer` runs with the predictor (§0.1, §4) |
| `run/eval_v2/cl5_diag/cl5_diag.py`, `sheet.py` | CL5 gap diagnosis, unique-window CL-n, bootstrap; cluster image sheets (§0.3) |
| `run/final_mask/far_mask/` (`far_recall.py`, `probs.py`, `sweep_val.py`, `union_val.py`, `copy_mi.py`, `run_mask_oracle.sh`, `label_noise.py`) | Our failing clusters: far recall, threshold and `M_i` unions on validation, oracle masks, `M_i` copying (§0.4) |
| `run/final_mask/run_pid_v2_rule_mi.sh` | Ours with the colour also given to EVF-SAM `M_i`, to match Ref (§0.2) |
| `run/final_mask/colour_retrain/` (`named.py`, `relabel.py`, `sheet.py`, `train_named.py`, `run_mf_colour.sh`, `check_a.py`, `run_check_b.sh`, `run_after_training.sh`) | Colour-named retraining of the predictor (§0.5) |
| `run/report_failure_cases/` (`data.py`, `pick_examples.py`, `pick_colour.py`, `pick_ambiguous.py`, `mask_shape.py`, `build_report.py` → `report.pdf`) | Report for discussion (2026-12-04): success rates, ours vs ground-truth `M_f` vs FLUX failure cases, how `M_f` is predicted |
| `run/final_mask/run_ref_v2_rule.sh` | Colour-named Ref (EVF-SAM `M_i` + FLUX Step 2 + Step 3) + full Ref v2 re-eval (§0.2) |
| `run/final_mask/fetch_flux_then_pid.sh` | Re-download FLUX.1-Kontext-dev (needs HF login), then rerun the oracle |
| `run/final_mask/make_mask_examples.py` → `mask_examples/` | Figure sheets of masks and goals |
| `run/final_mask/env_sgegen_pip_freeze.txt` | Packages of the `sgegen` env (Python 3.11, torch 2.8.0+cu128, diffusers 0.36.0, peft 0.18.1) |

`.gitignore` gained `run/final_mask/step2_samples/`. LoRA weights (`*.safetensors`, `*.pt`) are gitignored: `training/*/` keep
only `args.json` and `metrics.jsonl` in git.

Pair counts, mask-vs-success and label-noise figures came from session scratch scripts that are not kept; the numbers
are recorded above.

---

## 7. Conventions and environment

- **Storage:** all outputs, data, logs and checkpoints go under `run/` in this repo, never outside it.
  Don't read the sibling folders of `SGE-Goal-Cleaned/`; `~/calvin`, conda envs and caches are fine.
- **Edits:** don't modify tracked files; add new ones.
- **Long jobs:** run detached (`setsid nohup … > log 2>&1 < /dev/null &`), because of VS Code Remote-SSH.
  To stop one, find its PIDs with `ps aux | grep <script>`. Avoid `pgrep -f`/`pkill -f` with a pattern that
  also appears in your own command line.
- **GPU:** one shared 49 GB A6000; other users take 18–38 GB, and a job can still crash if memory is taken after the
  check, so retry on failure. Measured needs:

  | Job | GPU memory |
  |---|---|
  | Step 2/3 inference (`--low-vram`) | ~25 GB |
  | FLUX LoRA DPO | ~29.5 GB |
  | Rollouts | ~2.5 GB per shard |

  Scripts wait for free memory before starting.
- **Python envs:** `~/.conda/envs/sgegen` (generation, training), `~/.conda/envs/gate0` (CALVIN eval).
- **Eval:** `bash run/run_eval_full.sh 8 <out_dir> 0 1087 <folder under run/CALVIN-EVALS>`, then
  `downstream/calvin/gr_mg/evaluate/aggregate_chain_success.py` with `run/eval_inputs/chain_skeletons.json`.
- **Modal:**
  - free tier; every single run must cost < $30;
  - measure with a short run and get approval before any full run;
  - H100 ≈ $3.95/h; volume `sge-variant-a`; secret `huggingface-secret`.
  - Never print the HF token.
- **Git:**
  - commit only when asked; work branch `followup/learned-mask-variant-a`, merged into `main` and pushed on
    2026-11-07 (a fresh clone of `main` has all code and results above);
  - identity `git -c user.name="SaFFireGHOST" -c user.email="Koushik.Mupparapu@iiitb.ac.in"`;
  - messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

### 7.1 Setting up on another server

Git carries code, small results and metrics, not data or weights. Needed under the repo:

| What | Where | How |
|---|---|---|
| HF CALVIN tuples | `run/calvin/hf_dataset/data/{train,validation,test}-*.parquet` | `huggingface-cli download RiddhiCh/Calvin-Dataset-Final --repo-type dataset --local-dir run/calvin/hf_dataset`. Row order must match: `cf_pairs.json` stores row indices, and `train_step2_cfdpo.py` / `sample_cf_pairs.py` assert the ids |
| Learned `M_i` predictions | `run/calvin/hf_dataset/pred_ier/{train,validation}.parquet` (95 MB) | Copy from the old server (not on HF). Validation is used by `val_mask_iou` / `score_step2_ckpts.py`; regenerating needs the EVF checkpoint (`SaFFire/sge-goal`, private) and `run/predict_ier.sh` |
| Released LoRAs | `run/ckpts/sge-goal-checkpoints/flux1-kontext-dev/calvin/{step2_final_mask,step3_goal_image}` | `huggingface-cli download RiddhiCh/SGE-Goal --include "flux1-kontext-dev/calvin/*" --local-dir run/ckpts/sge-goal-checkpoints` |
| midrop LoRA (init of §3.10–3.12) | `run/final_mask/training/midrop_step2/last/pytorch_lora_weights.safetensors` (104 MB) | Copy from the old server; else use `INIT=<released step2_final_mask dir>` and re-run the midrop baseline in `sample_cf_pairs.py` |
| FLUX.1-Kontext-dev base | HF cache | Gated model: an HF token with access |
| Python env | any | `run/final_mask/env_sgegen_pip_freeze.txt`; scripts use `$PY` (default the old `sgegen` path, else `python` on `PATH`) |

Old-server paths: repo `/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main`, env `~/.conda/envs/sgegen`. Older run scripts
(before §3.8) hard-code these and need editing elsewhere.

