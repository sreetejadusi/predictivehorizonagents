# Claim-to-Evidence Traceability Map

This document formally maps every major empirical claim, quantitative metric, and architectural statement in the research paper (`paper/main.tex`) to its exact supporting repository artifact, data file, source code location, or raw trajectory log.

**Paper Title:** *Predictive Horizon Adaptation for Reliable Long-Horizon LLM Agents: An Empirical Study of Runtime Supervisory Control, Deliverable Guarding, and the Limits of Horizon Lookahead*

---

## 1. Primary Empirical Claims

### Claim 1: Main Benchmark Clean Pass Rates
* **Paper Statement (Abstract, Section 1, Section 5.1, Table 1):**  
  *Across 144 executed trajectories ($N=36$ matched task-seed instances), the evaluated controller achieved an observed clean pass rate of 44.4\% (16/36) [95\% Wilson CI: 29.5\%, 60.4\%], compared to 38.9\% (14/36) [24.8\%, 55.1\%] for unassisted execution, 38.9\% (14/36) [24.8\%, 55.1\%] for periodic fixed-step intervention, and 36.1\% (13/36) [22.5\%, 52.4\%] for reactive rule-based error recovery.*
* **Exact Supporting Artifacts:**
  * Evaluation JSON: `results/phase_improve/final_validation/final_validation_evaluation.json` (`condition_metrics`)
  * Evaluation Markdown Report: `results/phase_improve/final_validation/final_evaluation_report.md` (Table 1)
  * Summary JSON: `results/phase_improve/final_validation/final_validation_results.json` (`condition_results`)
  * Calculation Script: `scripts/evaluate_final_validation.py` lines 174--210

---

### Claim 2: Paired Discordant Margins and McNemar Non-Significance
* **Paper Statement (Abstract, Section 1, Section 5.2, Table 1):**  
  *In paired hypothesis testing across the 36 matched instances, the controller achieved positive net discordant margins against all baselines: +4/-2 vs. unassisted ($p = 0.6875$), +3/-1 vs. fixed-step ($p = 0.6250$), and +3/-0 vs. reactive rule ($p = 0.2500$). None of the paired comparisons cross significance thresholds ($\alpha = 0.05$); differences represent positive directional trends rather than demonstrated general superiority.*
* **Exact Supporting Artifacts:**
  * Evaluation JSON: `results/phase_improve/final_validation/final_validation_evaluation.json` (`statistical_comparisons`)
  * Markdown Report: `results/phase_improve/final_validation/final_evaluation_report.md` (Table 2)
  * Statistical Code: `exact_mcnemar_test` in `scripts/evaluate_final_validation.py` lines 42--63

---

### Claim 3: Complex Multi-Step Tasks (Level 2 Multi-Step)
* **Paper Statement (Abstract, Section 1, Section 5.3, Table 2, Figure 2):**  
  *On complex Level 2 multi-step tasks ($n=15$), the evaluated controller achieved 3/15 (20.0\%), compared to 1/15 (6.7\%) for unassisted and fixed-step baselines. On simple Level 1 tasks ($n=21$), unassisted and supervised agents achieved identical pass rates (13/21, 61.9\%). Subgroup results are treated as exploratory.*
* **Exact Supporting Artifacts:**
  * Evaluation JSON: `results/phase_improve/final_validation/final_validation_evaluation.json` (`difficulty_breakdown`)
  * Markdown Report: `results/phase_improve/final_validation/final_evaluation_report.md` (lines 38--42)
  * Plot Generator: `plot_difficulty_breakdown()` in `paper/scripts/generate_paper_artifacts.py`

---

### Claim 4: Programming & Debugging Disparities
* **Paper Statement (Section 5.3, Table 2):**  
  *On programming and debugging tasks ($n=6$), unassisted execution suffered 0/6 (0.0\%) success, whereas the evaluated controller achieved 3/6 (50.0\%). In file manipulation ($n=9$), unassisted scored 4/9 (44.4\%) vs. 2/9 (22.2\%) for the controller.*
* **Exact Supporting Artifacts:**
  * Evaluation JSON: `results/phase_improve/final_validation/final_validation_evaluation.json` (`category_breakdown`)
  * Markdown Report: `results/phase_improve/final_validation/final_evaluation_report.md` (lines 27--34)
  * Task Definitions: `tasks/programming_debugging/programming_debugging_lvl1_01.json`, `lvl2_01.json`

---

### Claim 5: Premature Completion Interception Case Study
* **Paper Statement (Section 5.5, Table 3):**  
  *In `programming_debugging_lvl1_01` (Seed 999), unassisted executed an inline shell check, observed console text, and called `finish` at Step 2 without modifying `greet.py` (failing evaluation). The controller's Deliverable Guard blocked the finish (`ACT_3`), prompting the agent to write `greet.py` at Step 3 and cleanly finish at Step 4.*
* **Exact Supporting Artifacts:**
  * Unassisted Trajectory Log: `results/phase_improve/final_validation/unassisted/raw/traj_unassisted_programming_debugging_lvl1_01_s999_744397.json`
  * Supervised Trajectory Log: `results/phase_improve/final_validation/supervised_improved/raw/traj_supervised_improved_programming_debugging_lvl1_01_s999_af128c.json`
  * Evaluator Code: `evaluation/evaluator.py` line 65

---

### Claim 6: Ephemeral REPL Testing vs. Disk Persistence Case Study
* **Paper Statement (Section 5.5, Table 3):**  
  *In `programming_debugging_lvl2_01` (Seed 999), unassisted tested a loop in an ephemeral Python REPL and finished at Step 3 without writing to `counter.py`. The controller blocked finish, prompting the agent to persist code at Step 4 and cleanly pass at Step 5.*
* **Exact Supporting Artifacts:**
  * Unassisted Trajectory Log: `results/phase_improve/final_validation/unassisted/raw/traj_unassisted_programming_debugging_lvl2_01_s999_bef3b8.json`
  * Supervised Trajectory Log: `results/phase_improve/final_validation/supervised_improved/raw/traj_supervised_improved_programming_debugging_lvl2_01_s999_9d9817.json`
  * Deliverable Check Logic: `check_task_deliverables()` in `agents/interventions.py` lines 122--175

---

### Claim 7: Action Loop Recovery Case Study
* **Paper Statement (Section 5.5, Table 3):**  
  *In `composite_lvl2_01` (Seed 123), unassisted called invalid `os.replace` and looped shell commands until budget exhaustion (Steps 4--10). Under the controller, repeated errors triggered an `ACT_2` diagnostic intervention at Step 4, causing the agent to rewrite `app.py` properly at Step 5 and cleanly finish at Step 7.*
* **Exact Supporting Artifacts:**
  * Unassisted Trajectory Log: `results/phase_improve/final_validation/unassisted/raw/traj_unassisted_composite_lvl2_01_s123_30423c.json`
  * Supervised Trajectory Log: `results/phase_improve/final_validation/supervised_improved/raw/traj_supervised_improved_composite_lvl2_01_s123_f0b84b.json`

---

### Claim 8: Computational and Token Overhead Bounds
* **Paper Statement (Abstract, Section 5.4, Table 1, Figure 3):**  
  *Latency averaged 23.42s vs. 20.40s unassisted (+14.8\% overhead, Wilcoxon $p = 0.3622$). Token consumption averaged 3,120.1 vs. 2,642.3 (+18.1\% overhead, Wilcoxon $p = 0.0945$). Interventions averaged 0.86 per episode (31 total across 36 runs).*
* **Exact Supporting Artifacts:**
  * Evaluation JSON: `results/phase_improve/final_validation/final_validation_evaluation.json` (`condition_metrics`, `statistical_comparisons`)
  * LaTeX Table: `paper/tables/table_main_benchmark.tex`
  * Plot Generator: `plot_overhead()` in `paper/scripts/generate_paper_artifacts.py`

---

### Claim 9: Reliable Horizon Lookahead Inactivity
* **Paper Statement (Abstract, Section 1, Section 3.3, Section 6, Section 7):**  
  *While the project's original research objective was predictive horizon adaptation, multi-step population lookahead estimation ($H^*$) collapsed on stochastic LLM trajectories ($H^* = 0$) during preliminary Phase 5 validation. The horizon estimator was deactivated (`active_for_decision=False`) in the evaluated system, which operates exclusively via step-wise risk monitoring and deliverable guarding.*
* **Exact Supporting Artifacts:**
  * Pre-registered Protocol: `results/phase_improve/final_validation/experimental_protocol.md` (Section 1.2, line 31)
  * Novelty Audit: `results/phase_improve/final_validation/novelty_audit.md` (Section 2.5)
  * Controller Source Code: `agents/interventions.py` line 265
