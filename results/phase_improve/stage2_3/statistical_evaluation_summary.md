# Phase Improve — Stage 2 & 3: Comparative Evaluation Analysis

## 1. Primary & Secondary Outcome Summary by Condition

| Condition | Evaluated Tasks | Clean Pass Rate | State Match Rate | Avg Steps | Avg Tokens | Avg Latency (s) | Interventions | Blocked Calls |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **fixed_step** | 10 | 4/10 (40.0%) | 5/10 (50.0%) | 5.0 | 2169 | 16.38s | 10 | 0 |
| **reactive_rule** | 10 | 4/10 (40.0%) | 5/10 (50.0%) | 5.0 | 2760 | 18.92s | 6 | 0 |
| **supervised** | 10 | 2/10 (20.0%) | 4/10 (40.0%) | 5.5 | 2410 | 20.13s | 2 | 1 |
| **unassisted** | 10 | 4/10 (40.0%) | 4/10 (40.0%) | 4.8 | 2150 | 16.86s | 0 | 0 |

## 2. Paired Statistical Comparisons (Proposed vs Baselines)

| Baseline Condition | Paired Tasks | Baseline Pass | Proposed Pass | Discordant (Base / Prop) | McNemar p-value | Significance |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **fixed_step** | 10 | 4/10 | 2/10 | 2 / 0 | 0.5000 | Not Significant |
| **reactive_rule** | 10 | 4/10 | 2/10 | 2 / 0 | 0.5000 | Not Significant |
| **unassisted** | 10 | 4/10 | 2/10 | 2 / 0 | 0.5000 | Not Significant |