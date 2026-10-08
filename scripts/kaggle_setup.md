# Kaggle Execution Guide for Phase 4.1

## 1. Setup in Kaggle Notebook
Create a new Notebook on Kaggle, select **GPU (P100 or T4x2)**, and turn on the Internet.
Run the following commands in the first cell to clone the repository and install dependencies:

```bash
!git clone <YOUR_REPOSITORY_URL> repo
%cd repo
!pip install -U torch transformers bitsandbytes pydantic
```
*(Note: Replace `<YOUR_REPOSITORY_URL>` with your actual git repository URL. If you are uploading a ZIP instead, just unzip it and `%cd` into the folder).*

## 2. Running the Data Collection
In the next cell, execute the script:
```bash
!python scripts/run_phase4_khanal.py
```

### Crash Recovery & Resuming
The script is natively designed for Kaggle's ephemeral environment:
*   Every successfully completed trajectory is immediately written to disk (`results/phase4/khanal/raw/traj_*.json`).
*   If your Kaggle session times out, disconnects, or crashes, **do not delete the `results/` folder**. 
*   Simply re-run the `!python scripts/run_phase4_khanal.py` cell. The script will automatically scan the `raw/` directory, count the completed runs for each task, and seamlessly resume from where it left off.

## 3. Saving & Downloading the Results
Kaggle makes it difficult to download folders with hundreds of files. When the script finishes (or if you want to download a partial run), zip the results directory by running this in a new cell:

```bash
!tar -czvf /kaggle/working/phase4_khanal_results.tar.gz results/phase4/khanal/
```
You can then easily download `phase4_khanal_results.tar.gz` from the Kaggle right-hand "Output" sidebar.
