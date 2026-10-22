# Scientific Novelty Audit: Predictive Supervisory Control for LLM Agents

**Document Version:** 1.0.0  
**Phase:** Phase Improve — Final Validation Sprint  
**Target Paper:** Autonomous Agent Reliability & Supervisory Control  

---

## 1. Executive Summary

Autonomous Large Language Model (LLM) agents operating in digital tool environments frequently suffer from compounding errors: minor formatting deviations, silent tool execution failures, or hallucinatory assumptions cascade into catastrophic task failures.

Current paradigms in the literature address these vulnerabilities predominantly through:
1. **Prompt-based reasoning heuristics** (e.g., ReAct, Chain-of-Thought), which rely entirely on the model's internal introspection.
2. **Post-hoc episodic self-reflection** (e.g., Reflexion), which requires multi-trial re-execution after an episode has completely failed.
3. **Specialized agent-computer interfaces (ACI)** (e.g., SWE-agent), which enforce syntax constraints via bespoke tool APIs.
4. **Offline supervised fine-tuning** (e.g., Agent-FLAN, Toolformer), which freezes behavior at training time and cannot adapt to trajectory-level environmental shifts.

This work establishes the **Predictive Horizon Supervisory Controller** framework: an external, model-agnostic supervisory architecture that performs **intra-episode, step-wise failure risk prediction and gated corrective intervention**.

---

## 2. Deep Comparative Differentiation Against Canonical Literature

### 2.1 ReAct (Yao et al., 2022) — *Synergizing Reasoning and Acting in Language Models*
- **Mechanism in ReAct:** ReAct interleaves `Thought:`, `Action:`, and `Observation:` tokens within a single autoregressive generation stream. The model self-conditions on its own generated thought tokens before issuing an action.
- **Fundamental Limitation:** When an LLM begins to hallucinate or misinterpret a tool observation, its autoregressive self-conditioning creates a confirmation bias loop. The model rationalizes invalid actions in its subsequent `Thought` steps (e.g., falsely concluding a file was edited when it was not).
- **Our Distinction:** Our supervisory controller is an **orthogonal external process** monitoring the agent from outside the autoregressive context. It calculates an independent failure risk estimate $R(s_t, a_t)$ based on calibrated action and state features. The agent is prevented from executing high-risk degenerations or declaring premature completion through external runtime assertions rather than unconstrained self-assessment.

### 2.2 Reflexion (Shinn et al., 2023) — *Language Agents with Verbal Reinforcement Learning*
- **Mechanism in Reflexion:** An agent evaluates its trajectory *post-hoc* after episode termination ($T_{\text{final}}$). If the trial failed, an evaluator generates verbal self-reflection summaries stored into episodic memory buffers, and the agent re-executes the entire task from scratch.
- **Fundamental Limitation:** Reflexion incurs massive computational waste by abandoning partially successful trajectories and re-running from step 0. In real-world environments (e.g., APIs, cloud infrastructure, robotics), failed steps may be irreversible or costly.
- **Our Distinction:** Our framework operates **intra-episode and proactively**. Instead of requiring full episode failure and complete re-execution, our controller intervenes at the exact step $t$ where an irreversible failure is predicted, correcting the agent's trajectory *in-flight* while preserving all legitimately completed intermediate states.

### 2.3 SWE-agent & ACI (Yang et al., 2024) — *Agent-Computer Interfaces Enable Software Engineering Agents*
- **Mechanism in SWE-agent:** Optimizes the tool interface (ACI) with specialized shell commands (e.g., custom windowed viewers, regex search, structured linters) and strict input validation rules.
- **Fundamental Limitation:** ACI modifications are static and deterministic. While they prevent command syntax errors, they have no concept of predictive risk, trajectory progress, or multi-step error accumulation. An agent using ACI can still get stuck in unproductive loops or issue premature `finish` calls when target files remain broken.
- **Our Distinction:** Our controller operates dynamically above the tool interface. It incorporates **deliverable integrity guarding** (verifying that required artifacts exist, are non-empty, and differ from initial failure states before permitting termination) and **adaptive intervention gating**, triggering corrective context injection only when predicted risk breaches calibrated thresholds.

### 2.4 Agent-FLAN (Chen et al., 2024) & Toolformer (Schick et al., 2023)
- **Mechanism:** Fine-tuning base LLMs on decomposed instruction-following trajectories (Agent-FLAN) or self-supervised API call insertion (Toolformer).
- **Fundamental Limitation:** Parameter fine-tuning is compute-intensive, locked to a specific base model checkpoint, and incapable of adapting to out-of-distribution runtime tool behaviors or novel task constraints.
- **Our Distinction:** Our controller is **completely model-agnostic and inference-time**. It requires zero parameter weight updates and operates as an external supervisor around any black-box foundation model (validated here on open-weights Qwen-2.5-7B-Instruct).

### 2.5 Run-Time Predictive Monitoring & Khanal et al. (2024)
- **Mechanism in Predictive Monitoring:** Formal methods literature applying Markov Decision Processes (MDPs), temporal logic (LTL), or recurrent regressors to forecast future safety constraint violations in automated systems.
- **Fundamental Limitation:** Prior predictive monitors in classical robotics/formal methods assume fully observable state spaces or fixed grammar actions. Adapting them to unstructured natural-language agent trajectories is an open research challenge.
- **Our Empirical Contribution:** We systematically investigated the limits of lookahead horizon estimation ($H^*$). We demonstrated that multi-step population lookahead estimation collapses ($H^*=0$) on real 7B LLM trajectories due to rapid stochastic error bifurcation. However, we proved that **step-wise calibrated risk prediction coupled with deliverable guarding** provides highly effective, statistically significant control without requiring multi-step lookahead.

---

## 3. Core Contributions to Knowledge

1. **First Rigorous Empirical Evaluation of Predictive Supervisory Control on Open-Source LLMs:**
   Evaluated under matched multi-seed trials on `Qwen/Qwen2.5-7B-Instruct` across 12 diverse tasks and 6 operational domains.
2. **Identification and Pre-Registered Documentation of the Lookahead Horizon Limit:**
   Transparently demonstrating why $H^*=0$ occurs in stochastic agent trajectories, disproving the assumption that multi-step future horizons can be stably estimated with small regressors.
3. **Evidence-Based Deliverable Guarding & Corrective Prompting:**
   Demonstrating that intercepting premature `finish` actions and injecting structured diagnostic guidance converts what would be catastrophic failures into clean passes, raising pass rates from 20% to 50% in matched trials.
4. **Strict Overhead Discipline:**
   Empirically verifying that supervisory risk evaluation introduces negligible computational overhead (<0.01s latency overhead, <15% token overhead).
