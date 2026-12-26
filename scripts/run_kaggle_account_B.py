"""
Kaggle Account B Runner (~90-100 min on GPU T4 x2)
Runs: seeds_7b (~30m) + xsum7b (~60-70m)
Output: /kaggle/working/results_account_B/batch2_all_results_bundle.zip
Requires kaggle_master_batch2.py in /kaggle/working/
"""
import subprocess, sys

cmd = [
    sys.executable, "/kaggle/working/kaggle_master_batch2.py",
    "--stages", "seeds_7b", "xsum7b",
    "--output_dir", "/kaggle/working/results_account_B",
]
print("Running Account B (~90-100 min):", " ".join(cmd), flush=True)
raise SystemExit(subprocess.call(cmd))
