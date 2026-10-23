# Claim-to-Evidence Traceability Map

This document formally maps every major empirical claim, quantitative metric, and architectural statement in the paper (`paper/main.tex`) to its exact supporting repository artifact, data file, source code location, or raw trajectory log.

---

## 1. Primary Empirical Claims

### Claim 1: Main Benchmark Clean Pass Rates
* **Paper Statement (Abstract, Section 1, Section 5.1, Table 1):**  
  *The proposed supervisory controller achieved an observed clean pass rate of 44.4\% (16/36) [95\% Wilson CI: 29.5\%, 60.4\%], compared to 38.9\% (14/36) [24.8\%, 55.1\%] for unassisted execution, 38.9\% (14/36) [24.8\%, 55.1\%] for periodic fixed-step intervention, and 36.1\% (13/36) [22.5\%, 52.4\%] for reactive rule-based error recovery.*
* **Exact Supporting Artifacts:**
  * File: `results/phase_improve/final_validation/final_validation_evaluation.json` (`condition_metrics`)
  * File: `results/phase_improve/final_validation/final_evaluation_report.md` (Table 1, lines 8--13)
  * File: `results/phase_improve/final_validation/final_validation_results.json` (`condition_results`)
  * Verification Code: `scripts/evaluate_final_validation.py` lines 174--210

---

### Claim 2: Paired Discordant Margins and McNemar Significance
* **Paper Statement (Abstract, Section 1, Section 5.2, Table 1):**  
  *In paired hypothesis testing across the 36 matched instances, the controller achieved positive net discordant margins against all baselines: +4/-2 vs. unassisted ($p = 0.6875$), +3/-1 vs. fixed-step ($p = 0.6250$), and +3/-0 vs. reactive rule ($p = 0.2500$). Differences represent positive directional trends rather than statistically significant superiority.*
* **Exact Supporting Artifacts:**
  * File: `results/phase_improve/final_validation/final_validation_evaluation.json` (`statistical_comparisons`)
  * File: `results/phase_improve/final_validation/final_evaluation_report.md` (Table 2, lines 19--23)
  * Python Verification: `exact_mcnemar_test` in `scripts/evaluate_final_validation.py` lines 42--63

---

### Claim 3: Performance on Complex Tasks (Level 2 Multi-Step)
* **Paper Statement (Abstract, Section 1, Section 5.3, Table 2, Figure 3):**  
  *On complex Level 2 multi-step tasks ($n=15$), the proposed controller achieved 3/15 (20.0\%), a $3\times$ improvement over the unassisted baseline (1/15, 6.7\%) and fixed-step baseline (1/15, 6.7\%). On simple Level 1 tasks ($n=21$), both unassisted and proposed methods achieved identical pass rates (13/21, 61.9\%). *
* **Exact Supporting Artifacts:**
  * File: `results/phase_improve/final_validation/final_validation_evaluation.json` (`difficulty_breakdown`)
  * File: `results/phase_improve/final_validation/final_evaluation_report.md` (lines 38--42)
  * Plot Generation: `plot_difficulty_breakdown()` in `paper/scripts/generate_paper_artifacts.py`

---

### Claim 4: Domain Disparities in Programming & Debugging
* **Paper Statement (Section 5.3, Table 2):**  
  *On programming and debugging tasks ($n=6$), the unassisted baseline suffered complete failure (0/6, 0.0\%), whereas the proposed supervisory controller achieved 3/6 (50.0\%). In file manipulation ($n=9$), unassisted scored 4/9 (44.4\%) vs. 2/9 (22.2\%) for the controller.*
* **Exact Supporting Artifacts:**
  * File: `results/phase_improve/final_validation/final_validation_evaluation.json` (`category_breakdown`)
  * File: `results/phase_improve/final_validation/final_evaluation_report.md` (lines 27--34)
  * Raw Task Definitions: `tasks/programming_debugging/programming_debugging_lvl1_01.json`, `lvl2_01.json`

---

### Claim 5: Premature Completion Interception in Trajectory Logs
* **Paper Statement (Section 5.5, Table 3):**  
  *In `programming_debugging_lvl1_01` (Seed 999), unassisted executed an inline shell check, hallucinated completion, and called `finish` at Step 2 without editing `greet.py` (failing evaluation). The controller's Deliverable Guard blocked the finish (`ACT_3`), prompting the agent to write `greet.py` at Step 3 and cleanly finish at Step 4.*
* **Exact Supporting Artifacts:**
  * Unassisted Trajectory Log: `results/phase_improve/final_validation/unassisted/raw/traj_unassisted_programming_debugging_lvl1_01_s999_744397.json`
  * Supervised Trajectory Log: `results/phase_improve/final_validation/supervised_improved/raw/traj_supervised_improved_programming_debugging_lvl1_01_s999_af128c.json`
  * Evaluator Code: `evaluation/evaluator.py` line 65

---

### Claim 6: In-Memory REPL Testing vs. Disk Persistence
* **Paper Statement (Section 5.5, Table 3):**  
  *In `programming_debugging_lvl2_01` (Seed 999), unassisted tested a loop in ephemeral Python REPL and finished at Step 3 without writing to `counter.py`. The controller blocked finish, agent persisted code at Step 4, and cleanly passed at Step 5.*
* **Exact Supporting Artifacts:**
  * Unassisted Trajectory Log: `results/phase_improve/final_validation/unassisted/raw/traj_unassisted_programming_debugging_lvl2_01_s999_bef3b8.json`
  * Supervised Trajectory Log: `results/phase_improve/final_validation/supervised_improved/raw/traj_supervised_improved_programming_debugging_lvl2_01_s999_9d9817.json`
  * Deliverable Check Logic: `check_task_deliverables()` in `agents/interventions.py` lines 122--175

---

### Claim 7: Action Loop Recovery
* **Paper Statement (Section 5.5, Table 3):**  
  *In `composite_lvl2_01` (Seed 123), unassisted called invalid `os.replace` and looped shell commands until budget exhaustion (Steps 4--10). Under the controller, repeated errors triggered an `ACT_2` diagnostic intervention at Step 4, causing the agent to rewrite `app.py` properly at Step 5 and cleanly finish at Step 7.*
* **Exact Supporting Artifacts:**
  * Unassisted Trajectory Log: `results/phase_improve/final_validation/unassisted/raw/traj_unassisted_composite_lvl2_01_s123_30423c.json`
  * Supervised Trajectory Log: `results/phase_improve/final_validation/supervised_improved/raw/traj_supervised_improved_composite_lvl2_01_s123_f0b84b.json`

---

### Claim 8: Computational and Token Overhead Bounds
* **Paper Statement (Abstract, Section 5.4, Table 1, Figure 4):**  
  *Latency averaged 23.42s vs. 20.40s unassisted (+14.8\% overhead, Wilcoxon $p = 0.3622$). Token consumption averaged 3,120.1 vs. 2,642.3 (+18.1\% overhead, Wilcoxon $p = 0.0945$). Interventions averaged 0.86 per episode (31 total across 36 runs).*
* **Exact Supporting Artifacts:**
  * File: `results/phase_improve/final_validation/final_validation_evaluation.json` (`condition_metrics`, `statistical_comparisons`)
  * File: `results/phase_improve/final_validation/table_main_results.tex`
  * Plot Generation: `plot_overhead()` in `paper/scripts/generate_paper_artifacts.py`

---

### Claim 9: Reliable Horizon Lookahead Inactivity
* **Paper Statement (Section 3.4, Section 6, Section 7):**  
  *Multi-step lookahead horizon estimation was empirically deactivated ($H^* = 0$) due to rapid stochastic error bifurcation observed during Phase 5 validation. The controller operates purely on step-wise risk gating and deliverable guarding.*
* **Exact Supporting Artifacts:**
  * Registration Protocol: `results/phase_improve/final_validation/experimental_protocol.md` (Section 1.2, line 31)
  * Historical Investigation: `results/phase_improve/final_validation/novelty_audit.md` (Section 2.5)
  * Controller Source: `agents/interventions.py` line 265
