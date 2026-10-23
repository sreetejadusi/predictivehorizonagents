# Research Paper Source & Compilation Guide

This directory contains the complete LaTeX source, publication-quality figures, and modular tables for the research paper:

> **Runtime Supervisory Control for Tool-Using Language Agents: An Empirical Evaluation of Deliverable Verification and Selective Intervention**  
> *Author:* Sree Teja Dusi

---

## 1. Directory Structure

```
paper/
├── main.tex                            # Complete research paper source (single-column article)
├── references.bib                      # Complete BibTeX bibliography (14 citations)
├── README.md                           # Compilation instructions & metadata (this file)
├── figures/                            # Vector PDF & high-resolution PNG figures
│   ├── fig_architecture.pdf/.png       # Controller architecture schematic (enlarged & legible)
│   ├── fig_main_results.pdf/.png       # Clean pass & state match rates with 95% Wilson CIs
│   ├── fig_difficulty_breakdown.pdf/.png# Performance breakdown by task complexity (Level 1 vs Level 2)
│   └── fig_overhead.pdf/.png           # Execution latency and token consumption profile
└── tables/                             # Formatted LaTeX tables fitting standard text margins
    ├── table_main_benchmark.tex        # Table 1: Primary benchmark task performance metrics
    ├── table_paired_statistics.tex     # Table 2: Paired McNemar & Wilcoxon statistical testing
    ├── table_subgroups.tex             # Table 3: Performance stratified by complexity and domain
    └── table_intervention_examples.tex # Table 4: Trajectory case studies and recovery traces
```

---

## 2. Compilation Instructions

### Using `latexmk` (Recommended)
```bash
cd paper
latexmk -pdf main.tex
```

### Using standard `pdflatex` and `bibtex`
```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

### Compiling on Overleaf
1. Create a new Overleaf project.
2. Upload the `paper/` directory contents (or zip `paper/` and upload).
3. Ensure the compiler is set to **pdfLaTeX** and compile `main.tex`.

---

## 3. Key Experimental Dataset Summary

* **Target Model:** `Qwen/Qwen2.5-7B-Instruct` (BitsAndBytes 4-bit NF4 quantized)
* **Compute Environment:** Cloud NVIDIA Tesla T4 GPU (15.0 GB VRAM)
* **Matched Cohort Size:** 144 executed trajectories across 36 strictly matched task-seed instances (12 benchmark tasks across 6 domains $\times$ 3 random seeds: 42, 123, 999)
* **Benchmark Results:**
  * **Evaluated Controller:** **16/36 (44.4%)** clean passes (95% Wilson CI: [29.5%, 60.4%]), State match: **17/36 (47.2%)**
  * **Unassisted Baseline:** **14/36 (38.9%)** clean passes, State match: **14/36 (38.9%)**
  * **Fixed-Step Baseline:** **14/36 (38.9%)** clean passes, State match: **16/36 (44.4%)**
  * **Reactive-Rule Baseline:** **13/36 (36.1%)** clean passes, State match: **15/36 (41.7%)**
* **Paired Statistical Comparisons:**
  * vs. Unassisted: $+4 / -2$ discordant wins (Net: $+2$), exact two-sided McNemar $p = 0.6875$
  * vs. Fixed-Step: $+3 / -1$ discordant wins (Net: $+2$), exact two-sided McNemar $p = 0.6250$
  * vs. Reactive-Rule: $+3 / -0$ discordant wins (Net: $+3$), exact two-sided McNemar $p = 0.2500$
  * Differences are directional trends; non-significant under Holm-Bonferroni correction ($\alpha = 0.05$).
* **Exploratory Subgroups:**
  * Level 2 Multi-Step Tasks: **3/15 (20.0%)** vs. **1/15 (6.7%)** unassisted ($3\times$ gain)
  * Programming \& Debugging: **3/6 (50.0%)** vs. **0/6 (0.0%)** unassisted
* **Overhead Profile:**
  * Latency: $23.42$s vs. $20.40$s (+14.8%, Wilcoxon $p = 0.3622$)
  * Tokens: $3,120.1$ vs. $2,642.3$ (+18.1%, Wilcoxon $p = 0.0945$)
  * Average interventions: **0.86 per episode** (31 interventions across 36 runs)
