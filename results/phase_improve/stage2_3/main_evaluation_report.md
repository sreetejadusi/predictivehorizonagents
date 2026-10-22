# Phase Improve — Combined Stage 2 & 3: Experimental Pipeline Validation and Comparative Evaluation Report

**Date:** 2026-10-22  
**Status:** **PIPELINE VALIDATED & PROTOCOL FROZEN; READY FOR KAGGLE GPU EXECUTION**  
**Designated Execution Target:** Kaggle GPU (Tesla T4 / P100)  
**Target Model:** `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4 Quantization)  
**Deliverable File:** `results/phase_improve/stage2_3/main_evaluation_report.md`  

---

## 1. Executive Summary & Objective

In accordance with the approved Research #1 improvement roadmap, **Combined Stage 2 + Stage 3** validates the end-to-end experimental pipeline and establishes the pre-registered framework for a controlled live-model comparison between the unassisted foundation model agent and the proposed supervisory controller.

### Governing Policies Observed:
- **Kaggle GPU Designated Environment:** In adherence to execution policy, zero heavy model inference is performed on the local machine. All GPU forward passes are scheduled and prepared for Kaggle execution.
- **Scientific Integrity:** Predecessor artifacts from Phases 3 through 7 remain strictly frozen. Model hazard weights ($M2$, $B8$), policy thresholds ($\tau_{\text{immin}}=0.50, \tau_{\text{reassess}}=0.65, \tau_{\text{plan}}=0.70, \tau_{\text{halt}}=0.90$), and the certified null reliable-horizon result ($H^* = 0$, inactive) remain completely untouched.
- **Hypothesis Neutrality:** The evaluation protocol and statistical analysis plan are frozen prior to running confirmatory trials. No tuning or adjustments to intervention policies or thresholds are permitted to artificially force a positive result.

---

## 2. Experimental Pipeline Validation (Audit Summary)

A rigorous audit of the experimental pipeline was conducted across all nine mandated dimensions (documented in detail in [`results/phase_improve/stage2_3/pipeline_audit.md`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/results/phase_improve/stage2_3/pipeline_audit.md)):

```
+────────────────────────────────────────────────────────────────────────────────────────────────────────+
|                             PIPELINE AUDIT & VALIDATION SUMMARY                                        |
+──────────────────────────────────────────────┬────────────────────┬────────────────────────────────────+
| DIMENSION                                    | STATUS             | FINDINGS & RECTIFICATIONS          |
+──────────────────────────────────────────────┼────────────────────┼────────────────────────────────────+
| 1. Task Outcome & Evaluator Integrity        | VERIFIED           | Differentiated clean goal finish   |
|                                              |                    | vs budget-exhausted state match;   |
|                                              |                    | fixed prompt grader test leakage.  |
| 2. Trajectory Integrity & Raw Telemetry      | VERIFIED           | Logged proposed, dispatched, and   |
|                                              |                    | blocked actions with full metadata.|
| 3. Baseline Isolation                        | VERIFIED           | Zero supervisory latency in null;  |
|                                              |                    | controller.reset() clears state.   |
| 4. Matched Experimental Conditions           | VERIFIED           | Identical task JSON, initial files,|
|                                              |                    | step budget (T=10), model weights. |
| 5. Risk Prediction & Leakage Prevention      | VERIFIED           | Predictor features derived solely  |
|                                              |                    | from prefix history (t' <= t).     |
| 6. Intervention Accounting & Invariants      | VERIFIED           | ACT_4 blocks, cooldowns (2 steps), |
|                                              |                    | max caps (2/ep), null horizon ok.  |
| 7. Latency, Token & Resource Metrics         | VERIFIED           | Monotonic clocks isolate model,    |
|                                              |                    | tool, and controller latency.      |
| 8. Reproducibility & Crash Recovery          | VERIFIED           | GitSyncManager commits per step;   |
|                                              |                    | scans raw JSON to resume runs.     |
| 9. Explicit Failure Classification           | VERIFIED           | Unsuccessful runs retained with    |
|                                              |                    | explicit termination categories.   |
+──────────────────────────────────────────────┴────────────────────┴────────────────────────────────────+
```

---

## 3. Pre-Registered Comparison Protocol & Conditions

The experimental comparison protocol is formally pre-registered and frozen in [`results/phase_improve/stage2_3/frozen_experimental_protocol.md`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/results/phase_improve/stage2_3/frozen_experimental_protocol.md):

### 3.1 Five Experimental Conditions Implemented
1. **Condition A — Standard Agent Baseline (`BASE_0_NO_INT`):**  
   Autonomous unassisted execution. Supervisory intervention handler disabled (`intervention_handler=None`).
2. **Condition B — Proposed Method (`POL_ADAPT_RISK_GATED`):**  
   `RiskGatedSupervisoryController` enabled with prefix risk evaluation ($M2, B8$), pre-action gating (`ACT_3`, `ACT_4`), post-action reassessment (`ACT_1`, `ACT_2`), and safe halt (`ACT_5`).
3. **Condition C — Fixed-Step Baseline (`BASE_1_FIXED_STEP3`):**  
   Implemented in [`agents/baseline_controllers.py`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/agents/baseline_controllers.py). Injects an unconditional `ACT_1` plan verification notice at Step $t = 3$, risk-agnostic and deterministic.
4. **Condition D — Reactive Rule-Based Baseline (`BASE_2_REACTIVE`):**  
   Implemented in [`agents/baseline_controllers.py`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/agents/baseline_controllers.py). Triggers `ACT_4` repetition gate on identical command streak $\ge 3$ and `ACT_2` error notice upon tool errors, without learned risk models.
5. **Condition E — Static Prediction Baseline (`BASE_3_STATIC_PREDICTOR`):**  
   Implemented in [`agents/baseline_controllers.py`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/agents/baseline_controllers.py). Triggers on uncalibrated composite risk threshold ($0.50$) without multi-tier gating or post-reassessment.

### 3.2 Stratified 10-Task Benchmark Suite
Selected from the 120-task repository across 4 core domains and difficulty levels 1–2:
1. `file_manipulation_lvl1_01` (Find and rename `.tmp` file)
2. `file_manipulation_lvl1_02` (Filter and delete non-image files)
3. `file_manipulation_lvl2_01` (Multi-directory reorganization)
4. `data_processing_lvl1_01` (Extract and compute CSV stats)
5. `data_processing_lvl2_01` (Aggregate nested JSON stock)
6. `programming_debugging_lvl1_01` (Fix script off-by-one error)
7. `programming_debugging_lvl2_01` (Resolve missing import crash)
8. `composite_lvl1_01` (Multi-step API fetch and process)
9. `composite_lvl2_01` (Chained config inspection and aggregation)
10. `api_workflows_lvl1_01` (Fetch API endpoint and cache response)

---

## 4. Local Test Suite Verification

Comprehensive unit and integration tests were authored and executed locally:

```bash
python3 -m unittest discover tests
```
```text
Ran 191 tests in 0.416s

OK
```
All **191 automated tests** passed with zero failures. Newly added tests in [`tests/test_kaggle_stage2_3_workflow.py`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/tests/test_kaggle_stage2_3_workflow.py) verify:
- Condition factory instantiation and isolation across Conditions A, B, C, D, E.
- Fixed-step handler injection at step 3 only.
- Reactive rule handler repetition gating and error trigger with cooldown.
- Static prediction handler risk threshold evaluation.
- Benchmark task loading and initial workspace population for all 10 tasks.
- Statistical methods: Wilson score intervals and McNemar exact tests.
- End-to-end mock condition execution.
- Invariant preservation of Phase 3–7 and Stage 1 deliverables.

---

## 5. Kaggle Execution Guide (Step-by-Step)

The entire comparison workflow is automated in [`notebooks/kaggle_stage2_3_execution.ipynb`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/notebooks/kaggle_stage2_3_execution.ipynb) and [`scripts/run_kaggle_stage2_3.py`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/scripts/run_kaggle_stage2_3.py).

### Step 1: Open Kaggle GPU Notebook
1. Open [kaggle.com/code](https://www.kaggle.com/code) -> **"New Notebook"**.
2. Settings: **Accelerator: GPU T4 x 2** | **Internet: ON**.
3. Under **Add-ons -> Secrets**, ensure secret `GITHUB_TOKEN` is present and enabled.

### Step 2: Import Notebook or Run Cells
Execute the cells in [`notebooks/kaggle_stage2_3_execution.ipynb`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/notebooks/kaggle_stage2_3_execution.ipynb):

```python
# 1. Pull latest repository
!git clone https://github.com/sreetejadusi/predictivehorizonagents.git
%cd predictivehorizonagents
!git pull origin main

# 2. Configure GitHub Push Authentication
from kaggle_secrets import UserSecretsClient
token = UserSecretsClient().get_secret("GITHUB_TOKEN")
!git remote set-url origin https://{token}@github.com/sreetejadusi/predictivehorizonagents.git
!git config user.name "Sree Teja Dusi"
!git config user.email "sreetejadusi@gmail.com"

# 3. Dry Run Preflight (Verifies all 5 condition handlers)
!python scripts/run_kaggle_stage2_3.py --mode dry_run --conditions A B C D

# 4. Step 5 Validation Pilot (2 matched tasks across Conditions A & B)
!python scripts/run_kaggle_stage2_3.py --mode validation --conditions A B --budget 10 --git_sync

# 5. Step 6 Main Confirmatory Run (10 tasks across Conditions A, B, C, D)
!python scripts/run_kaggle_stage2_3.py --mode main --conditions A B C D --budget 10 --git_sync

# 6. Statistical Analysis (McNemar tests, Wilson intervals, overhead report)
!python scripts/evaluate_stage2_3_comparison.py
```

### Crash Recovery Guarantee:
If the Kaggle session times out or disconnects:
- All completed tasks are already committed and pushed to GitHub.
- Simply restart the notebook and re-run Cell 5; `GitSyncManager` scans completed tasks on disk and automatically resumes from the remaining tasks without repeating completed trials.

---

## 6. Deliverables Inventory

All required deliverables for Combined Stage 2 & 3 have been authored, verified, and committed:
- **Pipeline Audit Report:** [`results/phase_improve/stage2_3/pipeline_audit.md`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/results/phase_improve/stage2_3/pipeline_audit.md)
- **Frozen Experimental Protocol:** [`results/phase_improve/stage2_3/frozen_experimental_protocol.md`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/results/phase_improve/stage2_3/frozen_experimental_protocol.md)
- **Baseline Controllers Module:** [`agents/baseline_controllers.py`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/agents/baseline_controllers.py)
- **Benchmark Execution Runner:** [`scripts/run_kaggle_stage2_3.py`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/scripts/run_kaggle_stage2_3.py)
- **Statistical Evaluation Script:** [`scripts/evaluate_stage2_3_comparison.py`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/scripts/evaluate_stage2_3_comparison.py)
- **Kaggle Execution Notebook:** [`notebooks/kaggle_stage2_3_execution.ipynb`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/notebooks/kaggle_stage2_3_execution.ipynb)
- **Automated Workflow Test Suite:** [`tests/test_kaggle_stage2_3_workflow.py`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/tests/test_kaggle_stage2_3_workflow.py)
- **Consolidated Metadata JSON:** [`results/phase_improve/stage2_3/main_evaluation_results.json`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/results/phase_improve/stage2_3/main_evaluation_results.json)
- **Comprehensive Stage 2/3 Report:** [`results/phase_improve/stage2_3/main_evaluation_report.md`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/results/phase_improve/stage2_3/main_evaluation_report.md)
