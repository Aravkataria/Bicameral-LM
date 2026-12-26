"""
Kaggle Account A Runner (~90-95 min on GPU T4 x2)
Runs: oracle7b (~15m) + lsplit05b (~25m) + n100_7b (~50-55m)
Output: /kaggle/working/results_account_A/batch2_all_results_bundle.zip
Requires kaggle_master_batch2.py in /kaggle/working/
"""
import subprocess, sys

cmd = [
    sys.executable, "/kaggle/working/kaggle_master_batch2.py",
    "--stages", "oracle7b", "lsplit05b", "n100_7b",
    "--output_dir", "/kaggle/working/results_account_A",
]
print("Running Account A (~90-95 min):", " ".join(cmd), flush=True)
raise SystemExit(subprocess.call(cmd))
