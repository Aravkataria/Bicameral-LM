"""
================================================================================
Bicameral-LM: Comprehensive Compute & Selection Accounting (Reviewer A7)
================================================================================
Calculates:
  1. Total drafts generated (n_attempted)
  2. Total admitted training samples (n_train)
  3. Cumulative inference tokens generated per arm across 5 seeds
  4. Relative compute multiplier compared to unconstrained baseline
Outputs:
  - results/compute_budget_accounting.json
  - results/compute_accounting_table.tex
================================================================================
"""

import os
import sys
import glob
import json
import pandas as pd
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
CSV_PATH = os.path.join(RESULTS_DIR, "rigorous_500vault_multiseed_results.csv")
OUTPUT_JSON = os.path.join(RESULTS_DIR, "compute_budget_accounting.json")
OUTPUT_TEX = os.path.join(RESULTS_DIR, "compute_accounting_table.tex")


def compute_accounting():
    print("=" * 80)
    print("COMPUTING RIGOROUS COMPUTE & SELECTION BUDGET ACCOUNTING (REVIEWER A7)")
    print("=" * 80)

    df = pd.read_csv(CSV_PATH)
    # Only generations 1 to 5 involve generation/training
    trained_df = df[df["generation"] > 0]

    arms = [
        "Baseline_Unconstrained",
        "Random_Drop",
        "Length_Control",
        "Best_of_K_Likelihood",
        "True_Bicameral_LM",
        "Oracle_Filter",
        "Gold_Mix"
    ]

    accounting = {}
    baseline_tokens = None

    for arm in arms:
        sub = trained_df[trained_df["arm"] == arm]
        if sub.empty:
            continue

        total_attempted = int(sub["n_attempted"].sum())
        total_admitted = int(sub["n_train"].sum())
        overall_pass_rate = float(total_admitted / total_attempted) * 100.0 if total_attempted > 0 else 0.0

        # Estimate inference tokens: total_attempted * mean_admitted_words * 1.3 (CSV proxy)
        mean_len = float(sub["mean_length"].mean())
        est_tokens = int(round(total_attempted * mean_len * 1.3))

        # Optional exact JSONL log check across seeds 41-45 (when available)
        jsonl_files = sorted(glob.glob(os.path.join(RESULTS_DIR, f"generations_seed*_{arm}.jsonl")))
        jsonl_drafts = 0
        jsonl_words = 0
        for jf in jsonl_files:
            with open(jf, "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        rec = json.loads(line.strip())
                        jsonl_drafts += 1
                        jsonl_words += int(rec.get("length", len(str(rec.get("candidate", "")).split())))

        if arm == "Baseline_Unconstrained":
            baseline_tokens = est_tokens

        accounting[arm] = {
            "total_drafts_attempted": total_attempted,
            "total_drafts_admitted": total_admitted,
            "overall_pass_rate_pct": round(overall_pass_rate, 2),
            "mean_draft_words": round(mean_len, 2),
            "estimated_inference_tokens": est_tokens,
            "proxy_formula": "total_drafts_attempted * mean_admitted_words * 1.3",
            "jsonl_logged_drafts": jsonl_drafts,
            "jsonl_logged_words": jsonl_words,
            "jsonl_estimated_tokens": int(round(jsonl_words * 1.3)) if jsonl_drafts > 0 else None,
        }

    for arm in accounting:
        accounting[arm]["compute_multiplier_vs_baseline"] = round(accounting[arm]["estimated_inference_tokens"] / baseline_tokens, 2) if (baseline_tokens and baseline_tokens > 0) else 1.0

    print(f"{'Experimental Arm':<26}{'Attempted':<12}{'Admitted':<12}{'Pass Rate':<12}{'Mean Words':<12}{'Est Tokens':<14}{'Compute Mult'}")
    print("-" * 100)
    for arm, stats in accounting.items():
        print(f"{arm:<26}{stats['total_drafts_attempted']:<12}{stats['total_drafts_admitted']:<12}{stats['overall_pass_rate_pct']:<11.1f}%{stats['mean_draft_words']:<12.1f}{stats['estimated_inference_tokens']:<14}{stats['compute_multiplier_vs_baseline']}x")

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(accounting, f, indent=2)
    print(f"\n[Save] JSON accounting saved to {OUTPUT_JSON}")

    # Generate camera-ready LaTeX table
    tex_lines = [
        r"% Camera-ready Compute & Selection Accounting Table across 5 seeds (210 generations)",
        r"% Est. Inference Tokens uses CSV proxy: total_attempted * mean_admitted_words * 1.3",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Selection efficiency and estimated inference compute accounting across 5 independent seeds on the 500-item Vault benchmark. \textit{Est.\ Inference Tokens} follows the CSV proxy $\mathrm{Attempted} \times \overline{L}_{\mathrm{admitted}} \times 1.3$.}",
        r"\label{tab:compute_accounting}",
        r"\small",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Experimental Arm} & \textbf{Attempted} & \textbf{Admitted} & \textbf{Pass Rate} & \textbf{Est. Inference Tokens} & \textbf{Compute} \\",
        r"\midrule"
    ]

    for arm, stats in accounting.items():
        name = arm.replace("_", " ")
        att = f"{stats['total_drafts_attempted']:,}"
        adm = f"{stats['total_drafts_admitted']:,}"
        pr = f"{stats['overall_pass_rate_pct']:.1f}\\%"
        tok = f"{stats['estimated_inference_tokens']:,}"
        mult = f"{stats['compute_multiplier_vs_baseline']:.2f}$\\times$"
        tex_lines.append(rf"{name} & {att} & {adm} & {pr} & {tok} & {mult} \\")

    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}"
    ])

    with open(OUTPUT_TEX, "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines))
    print(f"[Save] LaTeX accounting table saved to {OUTPUT_TEX}")


if __name__ == "__main__":
    compute_accounting()
