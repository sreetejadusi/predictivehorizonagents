# Phase Improve — Stage 1: Quick Run Instructions for Kaggle (with Real-Time Git Push & Resume)

Follow these instructions to execute genuine `Qwen/Qwen2.5-7B-Instruct` inference on Kaggle.

Every step and trajectory completion is automatically committed and pushed back to the GitHub repository. If execution is interrupted or times out, re-running the command automatically resumes without repeating finished tasks.

---

## 4-Step Execution Workflow

### Step 1: Configure Kaggle Notebook Settings & GitHub Token
1. Open [kaggle.com/code](https://www.kaggle.com/code) and click **"New Notebook"**.
2. In the right-hand **Notebook Settings** sidebar:
   - **Accelerator:** Set to **GPU T4 x 2** (or **GPU P100**).
   - **Internet:** Toggle to **ON**.
3. In the top navigation menu, go to **Add-ons -> Secrets**:
   - Add Secret: `GITHUB_TOKEN`
   - Value: Your GitHub Personal Access Token (classic or fine-grained with `repo` read/write permissions).
   - *This allows Kaggle to push commits and trajectory logs directly to `https://github.com/sreetejadusi/predictivehorizonagents`.*

---

### Step 2: Import the Notebook or Paste Setup Cells
Import [`notebooks/kaggle_stage1_qwen_execution.ipynb`](file:///Users/sreetejadusi/Documents/Research/predictive-horizon-agents/notebooks/kaggle_stage1_qwen_execution.ipynb) directly using **File -> Import Notebook**, or execute the following notebook cells:

#### Cell 1: Environment & Dependency Setup
```bash
!pip install -q transformers accelerate bitsandbytes
!nvidia-smi
```

#### Cell 2: Clone or Pull Latest Repository
```python
import os, sys

REPO_NAME = "predictivehorizonagents"
REPO_URL = "https://github.com/sreetejadusi/predictivehorizonagents.git"

if os.path.exists(REPO_NAME):
    %cd {REPO_NAME}
    !git pull origin main
else:
    !git clone {REPO_URL}
    %cd {REPO_NAME}

sys.path.insert(0, os.getcwd())
print(f"Working directory: {os.getcwd()}")
!git status
```

#### Cell 3: Configure Git Credentials with GitHub Token
```python
import os
from kaggle_secrets import UserSecretsClient

try:
    github_token = UserSecretsClient().get_secret("GITHUB_TOKEN")
    os.environ["GITHUB_TOKEN"] = github_token
    !git config user.name "Sree Teja Dusi"
    !git config user.email "sreetejadusi@gmail.com"
    !git remote set-url origin https://{github_token}@github.com/sreetejadusi/predictivehorizonagents.git
    print("Git authenticated push configured successfully.")
except Exception as e:
    print(f"Warning: Kaggle Secret 'GITHUB_TOKEN' not found ({e}). Set GITHUB_TOKEN manually if push is needed.")
```

#### Cell 4: Run Preflight Dry Run
```bash
!python scripts/run_kaggle_stage1.py --mode dry_run
```

#### Cell 5: Execute Live Runs with Real-Time Git Push & Resume
```bash
!python scripts/run_kaggle_stage1.py --mode all --precision 4bit --budget 10 --git_sync
```

---

## 3. Crash Recovery and Resuming Interrupted Runs

If your Kaggle session terminates unexpectedly, runs out of memory, or exceeds the interactive session limit:

1. **Re-open or restart the Kaggle notebook.**
2. Re-run Cell 1, Cell 2 (which does `git pull origin main` to pull latest state), Cell 3, and Cell 5.
3. The harness automatically checks existing evaluated trajectories on disk/repo:
   ```text
   [Unassisted Baseline] [RESUMED] Task 1/2: 'file_manipulation_lvl1_01' already completed. Skipping.
   [Unassisted Baseline] Running Task 2/2: 'file_manipulation_lvl1_02'...
   ```
4. Only unfinished tasks are executed, completely avoiding redundant GPU compute and model inference.

---

## 4. Verifying Results Locally

Because results are committed and pushed after every step and trajectory, you can track progress directly in your local repository:

```bash
git pull origin main
git log -n 10 --oneline
ls -lh results/phase_improve/stage1/unassisted/raw/
ls -lh results/phase_improve/stage1/supervised/raw/
cat results/phase_improve/stage1/live_inference_results.json
```

Additionally, `/kaggle/working/kaggle_stage1_results.tar.gz` is generated as an optional downloadable backup from the Kaggle Output tab.
