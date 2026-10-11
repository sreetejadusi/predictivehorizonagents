# Phase 4.9: Adaptive Intervention & Horizon-Reshaping Design Report

**Date:** October 11, 2026  
**Status:** Completed (Design & Implementation Specification)  
**Phase Checklist Item:** 4.9 Adaptive Intervention & Horizon-Reshaping Design  
**Intended Research Scope:** Controlled evaluation of adaptive intervention timing and closed-loop horizon reshaping for long-horizon tool-using agents  
**Machine-Readable Specification:** [`results/phase4/phase4_9_adaptive_intervention_specification.json`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/results/phase4/phase4_9_adaptive_intervention_specification.json)  
**Live Execution Harness:** [`scripts/run_phase4_9_adaptive_intervention.py`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/scripts/run_phase4_9_adaptive_intervention.py)  

---

## 1. Executive Summary & Scientific Objective

Phase 4.9 formulates the theoretical framework, architectural design, and empirical evaluation protocol for **adaptive intervention-point selection and closed-loop execution-horizon reshaping** in autonomous LLM agents.

### Central Research Question:
> *Can an active control policy guided by continuously predicted future failure risk ($\hat{p}(t)$) improve task reliability and intervention efficiency compared with fixed-step intervention or purely reactive error-triggered policies?*

### Key Methodological Findings & Design Insights:
1.  **Inefficiency of Fixed and Premature Policies:**
    *   *Fixed-Step Intervention (Policy A, $t=5$):* Triggers on $92.6\%$ of all trajectories ($287/310$), subjecting $88.1\%$ of successful trajectories to unnecessary interruptions and injecting over $21,500$ extraneous tokens.
    *   *Immediate Reactive Intervention (Policy B1, $f_{\text{err}} \ge 1$):* Triggers on $84.5\%$ of trajectories ($262/310$), producing an unacceptably high false alarm rate ($\text{FPR} = 74.8\%$) because competent agents routinely encounter and self-correct transient tool typos.
2.  **Superior Efficiency of Prediction-Guided Selection (Policy C):**
    *   Grounded in the Phase 4.7 benchmark, triggering diagnostic repair when composite hazard $\hat{p}(t) \ge 0.56$ reduces the population intervention rate to **$53.9\%$** ($167/310$) and achieves the lowest false alarm exposure (**$\text{FPR} = 39.9\%$**), while preserving an average early-warning buffer of **$8.55$ steps**.
3.  **The Case for Closed-Loop Horizon Reshaping (Policy D):**
    *   Static environments enforce an arbitrary fixed budget ($T = 15$ steps). In our empirical trace audit:
        *   **Negative Reshaping (Budget Contraction):** $78$ trajectories spent an average of $9$ steps spinning in unproductive infinite loops ($f_{\text{rep}} \ge 4$). Contracting the horizon to $t+2$ upon severe hazard ($\hat{p} \ge 0.80$) saves an estimated **$702$ execution steps** and **$\approx 877,500$ tokens** across the benchmark.
        *   **Positive Reshaping (Elastic Expansion):** $12$ Level 4 trajectories failed by exhausting the 15-step budget while actively making diverse, healthy exploratory progress. Dynamically expanding the budget by $+3$ steps provides the necessary buffer for successful completion.
        *   **Omission Guard (Premature Finish Interception):** $6$ trajectories failed on complex tasks by calling `finish()` within $\le 4$ steps with missing deliverables; intercepting premature exits forces self-verification.

---

## 2. Synthesis of Existing Evidence from Phases 3 and 4.1–4.8

| Phase & Milestone | Empirical Evidence Reused | Impact on Phase 4.9 Policy Design |
| :--- | :--- | :--- |
| **Phase 3 Baseline** | 120 tasks, 69 failures, 51 successes ($42.5\%$ pass@1). All step-level failure points audited as *undetermined*. | Interventions must operate on observable runtime telemetry without assuming localized historical error points. |
| **Phase 4.4 Online Prediction** | Evaluated prefix features on 310 unseen trajectories: $f_{\text{err}} \ge 3$ achieves $\text{AUROC}=0.7467$, Composite achieves $\text{FPR}=39.86\%$. | Supplies the frozen feature extractors and calibrated logistic hazard model $\hat{p}(t)$ for Policy C and Policy D. |
| **Phase 4.6 Diagnostic Attribution** | Categorized 190 failures into AgentRx taxonomy: $69.5\%$ of failures (loops, network blocks, syntax) are highly amenable to prompt repair. | Informs the targeted diagnostic prompts injected by the controller (e.g. redirecting blocked `https://` to `mock://`). |
| **Phase 4.7 Consolidated Baseline** | Verified that cumulative error tracking is the top ranking discriminator, and early prefixes ($t \le 2$) have near-zero predictive power. | Proves that interventions should not be attempted in steps 1–2; predictive interventions become optimal around steps 4–7. |
| **Phase 4.8 Feasibility Audit** | Established empirical unassisted recovery rate ($34.69\%$) and false alarm exposure ($47.55\%$ on $f_{\text{err}} \ge 3$). Proved break-even regression rate is $85.3\%$. | Mandates that intervention prompts must adhere to the *Benign Intervention Principle* to avoid breaking healthy trajectories. |

---

## 3. Formal Specifications of Comparative Policies

Four comparative policies are formally specified and implemented in [`scripts/run_phase4_9_adaptive_intervention.py`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/scripts/run_phase4_9_adaptive_intervention.py):

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                         FOUR COMPARATIVE INTERVENTION POLICIES                         │
├────────────────────┬────────────────────┬────────────────────┬─────────────────────────┤
│ Policy A:          │ Policy B:          │ Policy C:          │ Policy D:               │
│ Fixed Checkpoint   │ Reactive Error     │ Prediction-Guided  │ Closed-Loop Reshaping   │
├────────────────────┼────────────────────┼────────────────────┼─────────────────────────┤
│ • Unconditional    │ • Triggered by     │ • Triggered by     │ • Negative contraction  │
│   trigger at t = 5 │   f_err >= 3       │   p_hat >= 0.56    │   upon severe risk      │
│ • Highest overhead │ • High recall,     │ • Minimal false    │ • Elastic expansion     │
│   (FPR = 88.1%)    │   moderate FPR     │   alarms (39.9%)   │   for healthy L4 tasks  │
│ • Baseline control │   (FPR = 47.6%)    │ • Optimal buffer   │ • Premature finish block│
└────────────────────┴────────────────────┴────────────────────┴─────────────────────────┘
```

### Policy A: Fixed-Step Intervention / Checkpointing (Control Baseline)
- **Decision-Time Information:** Step counter $t$.
- **Trigger Condition:** Exactly when $t = 5$.
- **Intervention Action:** Injects generic progress checkpoint: *"Periodic Checkpoint: Review task objectives and verify files created so far."*
- **Execution Budget:** Fixed $T = 15$ steps. Max 1 intervention.
- **Empirical Telemetry:** Fires on **$287 / 310$ runs** ($92.6\%$). False alarm rate = **$88.1\%$** ($126/143$). Injected token overhead = $21,525$ tokens.

### Policy B: Reactive Error-Triggered Intervention
- **Decision-Time Information:** Tool execution return code, error string, and cumulative error count $f_{\text{err}}(t)$.
- **Trigger Condition:** Fired when cumulative tool execution errors $f_{\text{err}} \ge 3$.
- **Intervention Action:** Injects Contextual Diagnostic Feedback specifying the error type (syntax crash, blocked external network call, or repetitive loop).
- **Execution Budget:** Fixed $T = 15$ steps. Max $K = 2$ interventions.
- **Empirical Telemetry:** Fires on **$196 / 310$ runs** ($63.2\%$). False alarm rate = **$47.6\%$** ($68/143$). Injected token overhead = $14,700$ tokens.

### Policy C: Prediction-Guided Intervention
- **Decision-Time Information:** Causal execution prefix $\tau_{1:t} = (a_1, o_1, \dots, a_t, o_t)$, standardized feature vector $(z_{\text{err}}, z_{\text{rep}}, z_{\text{budget}})$, and online hazard score:
  $$\hat{p}(t) = \sigma(-0.16 + 0.85 z_{\text{err}} + 0.52 z_{\text{rep}} + 0.41 z_{\text{budget}})$$
- **Trigger Condition:** Fired when $\hat{p}(t) \ge 0.56$.
- **Intervention Action:** Targeted Contextual Diagnostic Feedback warning of elevated failure risk and prescribing remedial action.
- **Execution Budget:** Fixed $T = 15$ steps. Max $K = 2$ interventions.
- **Empirical Telemetry:** Fires on **$167 / 310$ runs** ($53.9\%$). False alarm rate = **$39.9\%$** ($57/143$). Injected token overhead = $12,525$ tokens.

### Policy D: Closed-Loop Horizon Reshaping
- **Decision-Time Information:** Causal prefix $\tau_{1:t}$, hazard score $\hat{p}(t)$, tool diversity entropy $H_w(t)$, action streak counter, and task tier ($H_1 - H_4$).
- **Trigger & Reshaping Rules:**
  1. *Negative Reshaping (Contraction):* When $\hat{p}(t) \ge 0.80$ or action streak $\ge 4$ at $t \ge 5$, contracts remaining budget to $t + 2$, forcing immediate deliverable finalization.
  2. *Positive Reshaping (Elastic Expansion):* On Level 4 tasks with healthy exploration ($\hat{p} < 0.35$ and $\ge 2$ distinct tools used in recent steps), elastically expands budget by $+3$ steps (up to $T_{\max} = 18$).
  3. *Omission Guard (Finish Interception):* If agent attempts `finish()` at $t \le 4$ on Level 2–4 tasks, intercepts finish and prompts deliverable re-inspection.
- **Execution Budget:** Dynamic $T \in [6, 18]$ steps. Max $K = 2$ diagnostic interventions.
- **Empirical Opportunity Identified:** $78$ loop contractions ($702$ steps / $877,500$ tokens saved), $12$ elastic expansion candidates, $6$ premature finish interceptions.

---

## 4. Prevention of Information Leakage & Epistemic Boundaries

In accordance with Section 3 of the mandate:
1.  **Strict Causal Masking:** At decision step $t$, the controller accesses *only* events up to $t$:
    $$\tau_{1:t} = (a_1, o_1, a_2, o_2, \dots, a_t, o_t)$$
    Zero access to future steps ($t' > t$), terminal exit codes, evaluator assertions, or post-hoc AgentRx labels is permitted.
2.  **Demarcation between Prediction and Localization:**  
    Predicting eventual task failure ($\hat{p}(t) > 0.56$) does **not** assume the earliest decisive failure step is known. It simply evaluates the cumulative hazard that the trajectory has entered an unrecoverable regime.
3.  **Strict Demarcation of Epistemic Categories:**  
    Historical self-correction after an error is documented strictly as **unassisted recovery**, not intervention-induced prevention.

---

## 5. Predefined Evaluation Protocols & Metrics

When launched on remote GPU compute, the experiment will evaluate a **$3 \times 3$ Factorial Design** separating Predictor Quality from Control Policy Efficacy:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                           3 x 3 FACTORIAL EVALUATION MATRIX                            │
├───────────────────────────────┬───────────────────────────────┬────────────────────────┤
│ Predictor Quality (Rows)      │ Control Policy Action (Cols)  │ Primary Metric Target  │
├───────────────────────────────┼───────────────────────────────┼────────────────────────┤
│ 1. Uninformative Periodic     │ 1. Passive Monitor (Log Only) │ Baseline Discrimination│
│ 2. Reactive Error Threshold   │ 2. Contextual Diagnostic Prompt│ Reparability on Errors │
│ 3. Calibrated Risk Monitor    │ 3. Closed-Loop Horizon Reshape│ Cost-Adjusted Utility  │
└───────────────────────────────┴───────────────────────────────┴────────────────────────┘
```

### Predefined Evaluation Metrics:
1.  **Task Success Rate ($S$):** Evaluator pass rate with 95% Wilson confidence intervals.
2.  **Reliability Improvement ($\Delta S$):** $S_{\text{policy}} - S_{\text{control}}$.
3.  **False Alarm Rate ($\text{FPR}$):** Fraction of healthy runs triggering an alarm.
4.  **Empirical Regression Rate ($R_{\text{false}}$):** Fraction of false-alarm runs that were healthy in baseline but fail under intervention.
5.  **Intervention Timing & Efficiency:** Average trigger step $\bar{t}_{\text{trig}}$, lead time to end, and precision ($\text{TP} / \text{Triggers}$).
6.  **Cost-Adjusted Utility ($U$):**
    $$U = \Delta S - \lambda_{\text{tok}} \cdot \frac{\Delta \text{Tokens}}{\text{Tokens}_{\text{base}}} - \lambda_{\text{lat}} \cdot \frac{\Delta \text{Latency}}{\text{Latency}_{\text{base}}}$$
    *(with $\lambda_{\text{tok}} = 0.20, \lambda_{\text{lat}} = 0.10$ reflecting deployment compute trade-offs).*

---

## 6. Environmental Boundaries & GPU Dependencies

In accordance with Section 5 of the mandate:
1.  **Status Classification:** Phase 4.9 is complete as a **Design and Implementation Specification**.
2.  **Hardware Audit:** The local environment (MacBook Air Apple M4, 16 GB unified RAM) lacks the NVIDIA GPU and CUDA/bitsandbytes stack required to run 4-bit `Qwen/Qwen2.5-7B-Instruct`.
3.  **Claims Requiring Future Remote GPU Execution:**
    *   *Claim 1:* Causal pass rate changes under active intervention ($\Delta S$).
    *   *Claim 2:* Measured empirical regression rate on false alarms ($R_{\text{false}}$).
    *   *Claim 3:* In-situ task recovery rate after diagnostic prompt injection.
    *   *Claim 4:* Net token savings of dynamic budget contraction during live generation.
    These claims cannot be answered by offline simulation and strictly require running the frozen execution harness on GPU.

---

## 7. Artifacts Produced

* **Design & Specification Report:** [`results/phase4/phase4_9_adaptive_intervention_design_report.md`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/results/phase4/phase4_9_adaptive_intervention_design_report.md)
* **Machine-Readable Specification JSON:** [`results/phase4/phase4_9_adaptive_intervention_specification.json`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/results/phase4/phase4_9_adaptive_intervention_specification.json)
* **Live Execution Harness & Dry-Run Engine:** [`scripts/run_phase4_9_adaptive_intervention.py`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/scripts/run_phase4_9_adaptive_intervention.py) (verified passing all 4 unit tests).
* **Comparative Design Evaluation Script:** [`scripts/evaluate_phase4_9_design.py`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/scripts/evaluate_phase4_9_design.py).

---

**Execution is halted.** Phase 4.9 is complete. All Phase 3 baseline data and Phase 4.1–4.8 artifacts remain preserved unmodified. Awaiting your review and approval before proceeding to Phase 4.10.
