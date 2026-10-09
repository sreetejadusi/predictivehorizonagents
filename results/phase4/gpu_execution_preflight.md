# Phase 4.1 GPU Execution Preflight & Handoff Report

This report defines the exact execution environment, configuration, and checklists required to safely generate the Phase 4 data on the GPU machine (e.g., Colab) without contaminating Phase 3.

## 1. Execution Requirements

*   **Command to Execute:** 
    ```bash
    python3 scripts/run_phase4_khanal.py
    ```
*   **Python/Environment Dependencies:** `torch`, `transformers`, `bitsandbytes` (for 4-bit quantization), `pydantic`.
*   **Model Loading:** The script uses HuggingFace `AutoModelForCausalLM.from_pretrained` with `BitsAndBytesConfig(load_in_4bit=True)`. The target model is `Qwen/Qwen2.5-7B-Instruct`.
*   **GPU Memory Requirements:** At least **6-8 GB VRAM** (e.g., a standard Colab T4 with 15GB VRAM is well within safety margins for a 7B model in 4-bit).
*   **Expected Runtime:** ~2 minutes per trajectory $\times$ 360 trajectories $\approx$ **12 hours** total execution time.
*   **Expected Output Files:** Exactly **360** `traj_*.json` files.

## 2. Configuration & Generation Parameters

*   **Task/Repetition Assignment:** The script dynamically loops over the 120 frozen tasks and forces exactly $k=3$ completions per task.
*   **Temperature & Sampling:** Hardcoded natively in the execution loop (`do_sample=True`, `temperature=0.7`, `max_new_tokens=1024`).
*   **Random Seed Policy:** No explicit random seed is fixed in the script. This strictly respects the protocol's requirement to induce true temperature-driven generation variance across independent trials.
*   **Data Separation:** Outputs are explicitly hardcoded to write into `results/phase4/khanal/raw/`, mathematically protecting `results/baseline/` (Phase 3).
*   **Resume/Restart Behavior:** The script glob-counts existing `traj_*.json` files in the Phase 4 directory grouped by `task_id`. If execution halts at 150 runs, restarting the script will seamlessly pick up at run 151.
*   **Duplicate Protection:** Each run appends a unique UUID (`traj_{tid}_rep{k}_{uuid}.json`) and only executes `while current_runs < K_REPEATS`.

## 3. Post-Run Verification

Once execution completes, run the following verification command to mathematically prove that exactly 360 valid trajectories were collected:

```bash
# Verify exactly 360 trajectories exist in the Phase 4 namespace
ls -1 results/phase4/khanal/raw/traj_*.json | wc -l
```

## 4. Preflight GPU Checklist

Please complete these steps manually on your GPU machine prior to launching the run:

- [ ] **Dependency Check:** Run `pip install -U torch transformers bitsandbytes pydantic`.
- [ ] **Phase 3 Isolation:** Verify `results/baseline/` is present but will not be touched by the command.
- [ ] **Launch Data Collection:** Run `python3 scripts/run_phase4_khanal.py`.
- [ ] **Confirm Initialization:** Watch stdout to confirm the first few episodes are generating outputs natively with 4-bit `BitsAndBytesConfig` (ensure it didn't fallback to CPU).
- [ ] **MOP Calibration Prep (Manual):** While the 12-hour collection runs, please randomly select 50 Phase 3 trajectories (or 50 newly generated Phase 4 trajectories once they finish) and manually label them with `meltdown` (True/False) to prepare for the MOP grid search. Store this labeled set in a JSON mapping (e.g., `{"traj_id": True/False}`).

**Note:** Phase 4.1 remains incomplete until this data is generated and the MOP calibration is performed. Do not proceed to Phase 4.2 until these empirical outputs are available.
