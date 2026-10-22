# Phase Improve — Stage 1: Kaggle Setup and Configuration Guide

**Date:** 2026-10-22  
**Target Environment:** Kaggle Notebooks (GPU Accelerator)  
**Target Model:** `Qwen/Qwen2.5-7B-Instruct`  
**Execution Strategy:** Real-time per-step GitHub commit/push + crash recovery and idempotent resume.

---

## 1. Prerequisites and Kaggle Account Settings

To execute genuine GPU inference on Kaggle:
1. **Verified Kaggle Account:** Kaggle requires phone number verification to enable GPU accelerators and internet connectivity.
2. **Weekly Quota:** Free accounts receive **30 hours per week** of GPU compute (NVIDIA Tesla T4 x 2 or P100). Stage 1 pilot execution consumes approximately **10–15 minutes** of GPU time.
3. **Session Timeout:** Kaggle interactive sessions time out after **12 hours** of total runtime or **40 minutes** of idle inactivity.
4. **GitHub Personal Access Token (PAT):** Required for Kaggle to push commits and trajectory JSONs back to GitHub.
   - Go to GitHub -> Settings -> Developer Settings -> Personal Access Tokens -> Tokens (classic).
   - Generate token with `repo` scope.
   - On Kaggle: In your notebook menu, click **Add-ons -> Secrets** -> add key `GITHUB_TOKEN` with your token value.

---

## 2. Notebook Configuration Steps

1. Navigate to [Kaggle](https://www.kaggle.com/) and click **"+ Create"** -> **"New Notebook"**.
2. In the right-hand **Notebook Settings** sidebar:
   - **Accelerator:** Select **GPU T4 x 2** (preferred) or **GPU P100**.
   - **Language:** Python.
   - **Internet:** Toggle to **ON** (Required to download `Qwen/Qwen2.5-7B-Instruct` weights from Hugging Face and to push to GitHub).
   - **Environment:** Pin to latest environment.

---

## 3. Transferring the Repository to Kaggle

In your notebook cell:
```bash
!git clone https://github.com/sreetejadusi/predictivehorizonagents.git
%cd predictivehorizonagents
!git status
```

---

## 4. Environment & Dependency Installation

Run the dependency installation cell:
```bash
!pip install -q transformers accelerate bitsandbytes
```
*Note: PyTorch with CUDA support is pre-installed in Kaggle GPU environments.*

---

## 5. Execution Workflow with Git Sync and Crash Recovery

### Step 5.1: Run Environment Preflight & Dry Run
Verify the GPU, code imports, and controller wiring without downloading weights:
```bash
!python scripts/run_kaggle_stage1.py --mode dry_run
```
Expected output:
```text
Environment Preflight Audit:
  - cuda_available: True
  - gpu_name: Tesla T4 (or Tesla P100)
  - gpu_memory_gb: 15.78
Dry run verification passed. Environment, controller, git sync, and workspace ready.
```

### Step 5.2: Execute End-to-End Pilot (Unassisted vs Supervised)
Run both conditions with genuine `Qwen/Qwen2.5-7B-Instruct` inference:
```bash
!python scripts/run_kaggle_stage1.py --mode all --precision 4bit --budget 10 --git_sync
```
This script automatically:
1. Loads `GITHUB_TOKEN` from Kaggle Secrets and configures git remote for authenticated pushing.
2. Downloads and loads `Qwen/Qwen2.5-7B-Instruct` in 4-bit NF4 precision (~4.5 GB VRAM).
3. Executes the **Unassisted Baseline** (`BASE_0_NO_INT`) and **Supervised Agent** (`POL_ADAPT_RISK_GATED`).
4. **Step-Level Git Push:** Commits and pushes after every individual action step to GitHub.
5. **Crash Recovery & Resume:** If disconnected or interrupted, re-running the command scans `results/phase_improve/stage1/` on disk, detects completed tasks, and resumes unfinished tasks immediately.
6. Compiles structured metrics into `results/phase_improve/stage1/live_inference_results.json`.
7. Packages all results into `/kaggle/working/kaggle_stage1_results.tar.gz`.

---

## 6. Accessing Results

Because the harness commits and pushes to GitHub in real time, results can be viewed immediately:
1. **GitHub Repository:** Commits appear automatically on `main` under `results/phase_improve/stage1/`.
2. **Local Pull:** Run `git pull origin main` on your local development machine.
3. **Optional Kaggle Tarball:** Download `kaggle_stage1_results.tar.gz` from the Kaggle Output panel.

---

## 7. Troubleshooting Common Kaggle Issues

| Issue / Error | Cause | Remediation |
| :--- | :--- | :--- |
| `OutOfMemoryError: CUDA out of memory` | Model loaded in 16-bit or context exceeded | Ensure `--precision 4bit` is set. 4-bit NF4 uses only ~4.5 GB of the 16 GB VRAM. |
| `ConnectionError / 403 Forbidden` from Hugging Face | Internet is turned OFF in notebook | In right sidebar, set **Internet -> ON**. |
| `GPU device not found` | Notebook started without accelerator | In right sidebar, set **Accelerator -> GPU T4 x 2**. |
| `Git push failed: Authentication failed` | Missing or invalid `GITHUB_TOKEN` | Verify token in Kaggle Secrets under **Add-ons -> Secrets** with `repo` scope. |
| `Push rejected (non-fast-forward)` | Concurrent remote changes | GitSyncManager automatically performs `git pull --rebase origin main` and retries up to 3 times. |
| Session disconnected or interrupted | Timeout or browser closure | Simply restart or reconnect notebook and re-run execution cell; tasks already completed are skipped. |
