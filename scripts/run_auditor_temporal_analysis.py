"""
================================================================================
Bicameral-LM: Auditor Robustness Across Recursive Generations (Reviewer A4 / D3)
================================================================================
Evaluates the frozen Chamber 2 auditor on actual generated drafts from Generation 1
to Generation 5 across arms (Baseline, Best-of-K, Random-Drop, Bicameral) to measure
temporal degradation detection without training bias.
Outputs:
  - results/auditor_temporal_drift_analysis.json
================================================================================
"""

import os
import sys
import glob
import json
import re
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from models.bicameral_transformer import BicameralTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.common import format_audit_pair

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
CHECKPOINT_PATH = os.path.join(PROJECT_ROOT, "checkpoints", "calibrated_chamber_2.pt")
OUTPUT_JSON = os.path.join(RESULTS_DIR, "auditor_temporal_drift_analysis.json")
MODEL_ID = "HuggingFaceTB/SmolLM-135M-Instruct"


def analyze_auditor_temporal_drift():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 80)
    print(f"EVALUATING AUDITOR ROBUSTNESS ACROSS RECURSIVE GENERATIONS ON {device.upper()}")
    print("=" * 80)

    # Load Chamber 2
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    model = BicameralTransformer(base_model, split_layer_idx=15)
    if os.path.exists(CHECKPOINT_PATH):
        ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
        model.chamber_2_layers.load_state_dict(ckpt["chamber_2_state_dict"])
        model.chamber_2_norm.load_state_dict(ckpt["chamber_2_norm_state_dict"])
        model.audit_head.load_state_dict(ckpt["audit_head_state_dict"])
        print(f"[Checkpoints] Loaded verified Chamber 2 weights from {CHECKPOINT_PATH}")
    model.to(device)
    model.eval()

    # Find generation files
    gen_files = glob.glob(os.path.join(RESULTS_DIR, "generations_seed*.jsonl"))
    print(f"Found {len(gen_files)} generation transcript files.")

    data_by_arm_gen = {}

    for fpath in gen_files:
        fname = os.path.basename(fpath)
        m = re.match(r"generations_seed\d+_(.*)\.jsonl", fname)
        arm = m.group(1) if m else "Unknown"

        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                gen = record.get("generation")
                prompt = record.get("prompt", "")
                candidate = record.get("candidate", "")
                if gen is None or not candidate:
                    continue

                q = prompt.replace("Question: ", "").split("\nAnswer:")[0].strip()

                if arm not in data_by_arm_gen:
                    data_by_arm_gen[arm] = {}
                if gen not in data_by_arm_gen[arm]:
                    data_by_arm_gen[arm][gen] = []

                data_by_arm_gen[arm][gen].append((q, candidate))

    results_summary = {}

    print("\n[Auditor Scoring Across Recursive Generations]")
    print(f"{'Arm':<26}{'Gen':<6}{'N_samples':<12}{'Mean Auditor Score':<22}{'Std Score':<12}{'Pass Rate (tau>=0.55)':<20}")
    print("-" * 98)

    with torch.no_grad():
        for arm in sorted(data_by_arm_gen.keys()):
            results_summary[arm] = {}
            for gen in sorted(data_by_arm_gen[arm].keys()):
                items = data_by_arm_gen[arm][gen]
                # Sample up to 50 items for rapid scoring
                sub_items = items[:50]
                scores = []
                for q, c in sub_items:
                    text = format_audit_pair(q, c)
                    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(device)
                    score = model.forward_chamber_2(enc["input_ids"], attention_mask=enc.get("attention_mask", None)).item()
                    scores.append(score)

                m_score = float(np.mean(scores)) if scores else 0.0
                s_score = float(np.std(scores)) if scores else 0.0
                p_rate = float(np.mean(np.array(scores) >= 0.55)) if scores else 0.0

                results_summary[arm][gen] = {
                    "num_evaluated": len(scores),
                    "mean_auditor_score": round(m_score, 4),
                    "std_auditor_score": round(s_score, 4),
                    "empirical_pass_rate": round(p_rate * 100.0, 2)
                }

                print(f"{arm:<26}{gen:<6}{len(scores):<12}{m_score:<22.4f}{s_score:<12.4f}{p_rate*100.0:<20.1f}%")

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2)
    print(f"\n[Save] Temporal drift analysis saved to {OUTPUT_JSON}")


if __name__ == "__main__":
    analyze_auditor_temporal_drift()
