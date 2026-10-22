# Phase Improve — Stage 1: Environment & Runtime Audit

**Date:** 2026-10-22  
**Status:** Completed  
**Scope:** Comparative audit of local development testbed versus target Kaggle GPU execution runtime for `Qwen/Qwen2.5-7B-Instruct`.

---

## 1. Executive Summary

This audit establishes the execution boundaries and hardware requirements for running genuine `Qwen/Qwen2.5-7B-Instruct` inference within Research #1. In strict adherence to project policy:
- **Kaggle GPU** is the designated target environment for all real-model inference and compute-heavy experiments.
- **Local development** is restricted to lightweight testing, configuration validation, controller unit testing, and artifact packaging. Heavy inference is explicitly prohibited locally.

---

## 2. Hardware and Runtime Platform Comparison

| Dimension | Local Development Environment | Target Kaggle GPU Runtime |
| :--- | :--- | :--- |
| **Operating System** | macOS 27.0.1 (Darwin 27.0.0, arm64) | Ubuntu Linux 22.04 LTS (x86_64) |
| **Processor / Architecture** | Apple M4 (10 cores, ARMv9-A) | Intel Xeon / AMD EPYC (2–4 vCPUs) |
| **System RAM** | 16 GB Unified Memory | 30 GB System RAM |
| **Dedicated Accelerator** | Integrated Apple M4 GPU (Metal) | **NVIDIA Tesla T4 (or P100)** |
| **Dedicated VRAM** | Shared Unified Architecture | **16 GB GDDR6 / HBM2** |
| **CUDA / Driver Support** | None (Apple Metal only) | **CUDA 12.x / Driver 535+** |
| **Python Version** | Python 3.14.6 | Python 3.10.x / 3.11.x |
| **PyTorch Status** | Not Installed (`ModuleNotFoundError`) | **Pre-installed (`torch` + CUDA support)** |
| **Deep Learning Stack** | Standard Library & NumPy only | `torch`, `transformers`, `accelerate`, `bitsandbytes` |
| **Role in Research #1** | Lightweight verification & development | **Genuine model inference & benchmark trials** |

---

## 3. Target Model Profile: `Qwen/Qwen2.5-7B-Instruct`

- **Repository Identifier:** `Qwen/Qwen2.5-7B-Instruct` (Hugging Face Hub)
- **Total Parameters:** 7.61 Billion
- **Architecture:** Causal Language Model with Grouped Query Attention (GQA, 28 query heads, 4 KV heads)
- **Hidden Dimension:** 3,584 (28 transformer layers)
- **Vocabulary Size:** 152,064 tokens (Qwen2 BPE tokenizer)
- **Native Context Window:** 32,768 tokens (extensible to 131,072)
- **License / Access:** Apache 2.0 (Open weights, no gated access required)

### Memory Footprint & Quantization Analysis

| Precision / Quantization | Model Weight Footprint | KV Cache @ 4k Context | Total VRAM Requirement | Viability on Kaggle 16GB GPU |
| :--- | :---: | :---: | :---: | :--- |
| **Full 16-bit (`fp16` / `bf16`)** | ~15.2 GB | ~0.8 GB | ~16.0 GB | **High Risk of OOM** (At the absolute physical boundary of 16 GB T4) |
| **4-bit NF4 (`bitsandbytes`)** | **~4.5 GB** | **~0.8 GB** | **~5.5 GB** | **OPTIMAL (Safe, leaving ~10.5 GB VRAM headroom)** |
| **8-bit (`int8`)** | ~7.6 GB | ~0.8 GB | ~8.5 GB | **Viable** (Fits safely, slightly slower than 4-bit) |

**Decision:** The default runtime configuration for Kaggle uses **4-bit NF4 quantization** via `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")`. This loads the entire 7B parameter model in ~4.5 GB of GPU memory, leaving over 10 GB of VRAM for long trajectories, multi-step history, and KV caching without memory thrashing.

---

## 4. Root-Cause Analysis of Historical Execution Blockers

In Phases 4 through 7, live foundation-model inference was recorded as `BLOCKED_ENVIRONMENT_CONSTRAINTS`. Our audit identified three specific structural causes:

1. **Top-Level `import torch` Dependency:**  
   `experiments/model_bridge.py` originally executed `import torch` and `from transformers import ...` at the file's top level. On the local macOS environment (Python 3.14.6 without pre-compiled PyTorch wheels), any script importing `experiments.model_bridge` immediately crashed with `ModuleNotFoundError: No module named 'torch'`.
2. **Hardcoded CUDA `BitsAndBytesConfig`:**  
   The model loader hardcoded `BitsAndBytesConfig(load_in_4bit=True)` without error checking. While bitsandbytes works on Linux CUDA environments, it fails on macOS arm64 where CUDA is absent.
3. **Absence of Unified End-to-End Kaggle Runner:**  
   Phase 4 had `scripts/run_phase4_khanal.py` for literature replication, but the closed-loop supervisory controller (`RiskGatedSupervisoryController`) developed in Phase 7 was never wired into a dedicated Kaggle execution script capable of running matched unassisted vs supervised trials.

---

## 5. Remediation and Code Improvements Implemented

To resolve these blockers cleanly without altering frozen research baselines:

1. **Lazy & Resilient Model Loading (`experiments/model_bridge.py`):**  
   - Moved `torch` and `transformers` imports inside `AgentModel.load()` and `AgentModel.generate()`.
   - Made `BitsAndBytesConfig` conditional: if running on CUDA with bitsandbytes, 4-bit NF4 quantization is enabled; otherwise, it gracefully falls back to standard precision.
   - Enhanced `parse_action()` to robustly handle thinking tags (`<think>...</think>`), markdown blocks, and alternative JSON schemas.
   - The module now imports seamlessly in all environments, enabling local unit tests to pass while providing GPU inference on Kaggle.
2. **Initial Workspace State Population (`experiments/runner.py`):**  
   - Updated `ExperimentRunner.run()` to automatically extract and write `task.get("initial_workspace_state", {}).get("files", {})` into the temporary workspace upon reset.
   - This ensures canonical tasks with predefined file trees are populated before agent execution begins.
3. **Dedicated Kaggle Execution Harness (`scripts/run_kaggle_stage1.py`):**  
   - Created a CLI script supporting `--mode [all|unassisted|supervised|dry_run]`, `--precision [4bit|16bit]`, and `--budget`.
   - Includes automatic environment detection (`check_kaggle_environment`), structured metric collection, and artifact packaging (`kaggle_stage1_results.tar.gz`).
4. **Interactive Kaggle Notebook (`notebooks/kaggle_stage1_qwen_execution.ipynb`):**  
   - Pre-formatted notebook ready to run in Kaggle with zero manual coding.
