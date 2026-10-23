# Research Paper Source & Compilation Guide

This directory contains the complete LaTeX source, figures, tables, and verification artifacts for the research paper:

> **Predictive Supervisory Control for Autonomous Tool-Using Language Agents: Architecture, Deliverable Guarding, and Empirical Evaluation**  
> *Author:* Sree Teja Dusi

---

## 1. Directory Structure

```
paper/
├── main.tex                         # Complete research paper source
├── references.bib                   # Complete, verified BibTeX bibliography
├── claim_evidence_map.md            # Traceability mapping all claims to data
├── verification_report.md           # Pre-submission verification & numerical audit
├── README.md                        # Compilation instructions (this file)
├── figures/                         # Publication-quality vector PDF & high-res PNG plots
│   ├── fig_architecture.pdf/.png    # System architecture schematic
│   ├── fig_main_results.pdf/.png    # Clean pass & state match rates with Wilson CIs
│   ├── fig_difficulty_breakdown.pdf # Level 1 vs Level 2 performance comparison
│   └── fig_overhead.pdf/.png        # Latency and token consumption profile
├── tables/                          # Modular LaTeX tables included in main.tex
│   ├── table_main_benchmark.tex     # Primary empirical comparison & McNemar tests
│   ├── table_subgroups.tex          # Performance by task complexity & domain
│   └── table_intervention_examples.tex # Real trajectory interventions & recovery
└── scripts/
    └── generate_paper_artifacts.py  # Standalone generator reproducing all figures & tables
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
2. Upload the contents of the `paper/` folder (or zip the folder and upload).
3. Set the compiler to **pdfLaTeX** and compile.

---

## 3. Regenerating Figures and Tables from Raw Trajectory Data

All figures and tables in `figures/` and `tables/` are generated directly from the verified evaluation data in `results/phase_improve/final_validation/`:

```bash
python3 paper/scripts/generate_paper_artifacts.py
```

Prerequisites:
```bash
pip install matplotlib numpy
```

---

## 4. Key Experimental Dataset Summary

* **Model:** `Qwen/Qwen2.5-7B-Instruct` (BitsAndBytes 4-bit NF4 quantized)
* **Compute:** Cloud NVIDIA Tesla T4 GPU (15 GB VRAM)
* **Cohort Size:** 144 executed trajectories across 36 strictly matched task-seed instances
* **Benchmark Results:**
  * Proposed Improved Controller: **16/36 (44.4%)** clean passes (95% Wilson CI: [29.5%, 60.4%])
  * Unassisted Baseline: **14/36 (38.9%)** clean passes
  * Fixed-Step Baseline: **14/36 (38.9%)** clean passes
  * Reactive-Rule Baseline: **13/36 (36.1%)** clean passes
  * Paired Discordant Wins: **+4/-2** vs. unassisted, **+3/-1** vs. fixed-step, **+3/-0** vs. reactive-rule
  * Level 2 Multi-Step Tasks: **3/15 (20.0%)** vs. **1/15 (6.7%)** unassisted ($3\times$ gain)
  * Programming & Debugging: **3/6 (50.0%)** vs. **0/6 (0.0%)** unassisted
