# Comprehensive Prior Work Comparison Matrix

**Document Version:** 1.0.0  
**Phase:** Phase Improve — Final Validation Sprint  
**Target Paper:** Autonomous Agent Reliability & Supervisory Control  

---

## 1. Feature Comparison Matrix

The following table systematically benchmarks the **Predictive Horizon Supervisory Controller** against leading paradigm classes in the autonomous agent literature:

| Feature / Dimension | Proposed Supervisory Controller | ReAct (Yao et al., 2022) | Reflexion (Shinn et al., 2023) | SWE-agent / ACI (Yang et al., 2024) | Agent-FLAN (Chen et al., 2024) | Reactive Rule / Retry |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Supervision Modality** | External Dynamic Controller | Internal Prompt In-Context | External Episodic Reflection | Interface-Level Command Syntax | Static Model Weights | External Rule Engine |
| **Intervention Timing** | **Intra-Episode (Step-wise)** | Continuous In-Context | Post-Episode (After Full Failure) | Step-wise Syntax Filter | Offline Training | Post-Step (Post-Error Only) |
| **Risk Modeling** | **Calibrated Predictive Risk ($R \ge \tau$)** | None (Self-generated) | None (Binary Evaluator) | None | None | None |
| **Deliverable Guarding** | **Active Artifact State Assertions** | None | None | Exit-Code Checks | None | None |
| **Repetition Suppression** | **Online Windowed Deduplication** | None | Memory Buffer | None | None | Post-hoc Count Filter |
| **Failure Cost** | **Low (In-flight Recovery)** | High (Cascades to End) | High (Discards Entire Trajectory) | Moderate (Syntax Retry) | High (Cascades) | Moderate (Error Retry) |
| **Model Invariance** | **Model-Agnostic (Zero-Shot)** | Model-Agnostic | Model-Agnostic | Model-Agnostic | Fine-Tuned Checkpoint Only | Model-Agnostic |
| **Lookahead Horizon Characterization** | **Formally Evaluated & Documented ($H^*=0$)** | Unstudied | Unstudied | Unstudied | Unstudied | Unstudied |
| **Computational Overhead** | **Negligible (<0.01s controller latency)** | Zero (Internal) | High (Full Re-runs) | Low | Zero (At inference) | Low |

---

## 2. In-Depth Comparative Dimensions

### 2.1 Intra-Episode Intervention vs. Episodic Re-execution
- **Reflexion (Shinn et al., 2023)** requires an episode to terminate, invokes an evaluator, and then forces the agent to re-execute the task from step 0. In benchmarks like HumanEval or static math problems, re-running is cheap. In interactive digital workspaces (file systems, databases, APIs), re-running is either:
  1. **Destructive:** Actions like deleting a directory or submitting a transaction cannot be rolled back.
  2. **Expensive:** Discards valid intermediate work completed in steps $1 \dots t-1$.
- **Proposed Controller:** Intervenes at step $t$ while the workspace is active, redirecting the agent with targeted diagnostic guidance and preserving all completed work.

### 2.2 External Supervisory Gating vs. Internal In-Context Reasoning
- **ReAct (Yao et al., 2022)** relies on the premise that an agent can self-correct by generating `Thought:` strings. However, recent empirical work on sycophancy and error blindness shows that LLMs suffer from "confirmation bias" in multi-step reasoning: once an incorrect premise enters the context window, the model repeatedly generates rationalizations supporting that premise.
- **Proposed Controller:** Breaks this confirmation bias by placing the supervisory check outside the model's autoregressive loop. When risk exceeds $\tau = 0.40$ or an invalid termination is attempted, the supervisor injects factual, objective constraints that force the model to inspect its environment.

### 2.3 Semantic Deliverable Verification vs. Interface Syntax Checking
- **SWE-agent (Yang et al., 2024)** introduced the Agent-Computer Interface (ACI), providing shell commands that enforce formatting constraints (e.g. line limits, exact regex matches). ACI prevents syntax crashes, but cannot detect semantic non-completion: an agent can issue commands with perfect syntax, conclude "I have fixed the issue", and call `finish` while the bug remains present.
- **Proposed Controller:** Implements **deliverable integrity checks** (`check_task_deliverables`) that inspect the actual workspace before allowing a `finish` call. If target files are missing, empty, or unmodified from their initial broken state, the controller blocks the premature termination and instructs the agent on the exact deliverable requirement.

---

## 3. Methodological Rigor & Negative Results Reporting

A major gap in current autonomous agent literature is the suppression of negative or unvalidated architectural components. In contrast, our paper explicitly documents:
1. **The Reliable Horizon Paradox:** While theoretical predictive control assumes multi-step lookahead ($H \ge 3$), empirical validation on real LLM trajectories demonstrates that prediction uncertainty bifurcates so rapidly that multi-step horizon estimators collapse ($H^*=0$).
2. **Transparent Baselines:** We directly compare our controller against matched unassisted execution, periodic intervention (every 3 steps), and reactive retry rules, demonstrating exactly where predictive gating provides value and where simple heuristics fail.
