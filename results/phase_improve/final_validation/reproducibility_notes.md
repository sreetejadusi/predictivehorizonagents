# Reproducibility Notes & Artifact Provenance

**Sprint:** Phase Improve — Final Validation Sprint  
**Target Paper Submission:** 7-Day Sprint  
**Repository:** `https://github.com/sreetejadusi/predictivehorizonagents`  
**Branch:** `main`  
**Git HEAD Commit:** `e3f2a7c` (and subsequent validation commits)  

---

## 1. Environment and Hardware Specification

All compute-heavy model inference is designed and verified to run on standard cloud GPU infrastructure (Kaggle P100 / T4) to ensure exact zero-cost reproducibility:

| Parameter | Specification | Notes |
|---|---|---|
| **Platform** | Kaggle Cloud Notebooks (Linux x86_64) | Standard free-tier GPU accelerator |
| **GPU Hardware** | NVIDIA Tesla T4 (15.0 GB VRAM) | Also verified on Tesla P100 (16.0 GB VRAM) |
| **Host Python** | Python 3.10.x – 3.13.x | Standard Kaggle environment runtime |
| **PyTorch** | `torch >= 2.1.0` (tested on `2.11.0+cu128`) | CUDA 12.x backend |
| **Transformers** | `transformers >= 4.36.0` (tested on `5.16.1`) | Hugging Face Transformers |
| **Quantization** | `bitsandbytes >= 0.41.0` (tested on `0.43.0`) | 4-bit NormalFloat (NF4) with double quantization |
| **Target Model** | `Qwen/Qwen2.5-7B-Instruct` | Open-weights 7.6B parameter model |

---

## 2. Benchmark Suite and Matched Evaluation Design

- **Task Count:** 12 tasks selected from `tasks/` directory, spanning all 6 core categories at difficulty 1 and 2:
  - `api_workflows_lvl1_01`, `api_workflows_lvl2_01`
  - `file_manipulation_lvl1_01`, `file_manipulation_lvl1_02`, `file_manipulation_lvl2_01`
  - `data_processing_lvl1_01`, `data_processing_lvl2_01`
  - `programming_debugging_lvl1_01`, `programming_debugging_lvl2_01`
  - `composite_lvl1_01`, `composite_lvl2_01`
  - `multi_step_analysis_lvl1_01`
- **Random Seeds:** `[42, 123, 999]`
- **Conditions:**
  - `unassisted` (`BASE_0_NO_INT`)
  - `supervised_improved` (`POL_IMPROVED_RISK_GATED`)
  - `fixed_step` (`BASE_1_FIXED_STEP3`)
  - `reactive_rule` (`BASE_2_REACTIVE`)
- **Total Matched Cohort:** $12 \text{ tasks} \times 3 \text{ seeds} = 36 \text{ instances}$.
- **Total Episodes:** $36 \times 4 = 144 \text{ episodes}$.

---

## 3. Step-by-Step Execution Instructions

### Local Dry-Run Verification (Fast Smoke Test)
Run the complete workflow using `MockAgentModel` on CPU without downloading weights or requiring GPU:
```bash
python3 scripts/run_kaggle_final_validation.py \
  --dry-run-model \
  --mode validation \
  --seeds 42 \
  --conditions unassisted,supervised_improved \
  --no-git-sync
```

Run the complete automated unit test suite:
```bash
python3 -m unittest discover tests
```

### Full Live Inference on Kaggle GPU
1. In a Kaggle notebook with **GPU T4 x2** or **GPU P100** enabled and **Internet ON**:
2. Add the Kaggle Secret `GITHUB_TOKEN` under **Add-ons -> Secrets**.
3. Execute the pre-configured notebook cells in `notebooks/kaggle_final_validation_execution.ipynb`:
   - Cell 1: Environment Preflight Audit
   - Cell 2: Git Credentials & Repository Clone
   - Cell 3: Live Benchmark Execution (`scripts/run_kaggle_final_validation.py`)
   - Cell 4: Statistical Report Generation (`scripts/evaluate_final_validation.py`)
4. Results are automatically committed and pushed to GitHub in real-time after every single step and completed trajectory.

---

## 4. Crash Recovery & Idempotence

The harness uses disk-level checkpointing and Git synchronization:
- If a Kaggle session disconnects, restarting the script immediately resumes execution from the exact task, seed, and condition that was interrupted.
- Already completed trajectories are verified against the environment evaluator and loaded without incurring redundant GPU inference.
