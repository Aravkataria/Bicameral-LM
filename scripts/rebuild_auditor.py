"""
================================================================================
Bicameral-LM: Deterministic Auditor Rebuilder & Statistical Audit Suite
================================================================================
Addresses Reviewer Points:
  - [D3] Deterministic rebuild command with cryptographic SHA-256 hash sealing.
  - [A3] Length-only classifier comparison (proving neural auditor outperforms length).
  - [B6] Auditor statistical validation: 95% bootstrap CIs, Brier score, ECE calibration.
================================================================================
"""

import os
import sys
import json
import random
import hashlib
import argparse
from typing import List, Tuple, Dict, Any

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from models.bicameral_transformer import BicameralTransformer
from src.common import format_audit_pair, compute_token_f1
from scripts.train_auditor_rigorous import HardNegativeQADataset, compute_auroc, train_rigorous_auditor

MODEL_ID = "HuggingFaceTB/SmolLM-135M-Instruct"
CHECKPOINT_PATH = os.path.join(PROJECT_ROOT, "checkpoints", "calibrated_chamber_2.pt")
HASH_PATH = os.path.join(PROJECT_ROOT, "checkpoints", "calibrated_chamber_2.sha256")
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "auditor_train_val.jsonl")
METRICS_OUTPUT = os.path.join(PROJECT_ROOT, "results", "auditor_calibration_metrics.json")


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_sha256(filepath: str) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def evaluate_auditor_with_bootstrap(
    model: BicameralTransformer,
    tokenizer,
    eval_pairs: List[Tuple[str, str, float]],
    device: str,
    n_bootstrap: int = 1000
) -> Dict[str, Any]:
    model.eval()
    y_true = []
    y_scores = []
    y_lengths = []

    with torch.no_grad():
        for q, a, label in eval_pairs:
            text = format_audit_pair(q, a)
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(device)
            score = model.forward_chamber_2(enc["input_ids"], enc.get("attention_mask", None)).item()
            y_true.append(float(label))
            y_scores.append(float(score))
            y_lengths.append(float(len(a.strip().split())))

    y_true_arr = np.array(y_true)
    y_scores_arr = np.array(y_scores)
    y_lengths_arr = np.array(y_lengths)

    # Main neural AUROC
    main_auroc = compute_auroc(y_true, y_scores)

    # Length-only baseline AUROC (Reviewer A3 & B6)
    # Using two-tailed / sign-aligned length classifier (predicting -length or +length)
    raw_length_auroc = compute_auroc(y_true, y_lengths)
    length_auroc = max(raw_length_auroc, 1.0 - raw_length_auroc)

    # Bootstrap 95% CI for neural AUROC
    rng = np.random.RandomState(42)
    boot_aurocs = []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, len(y_true), len(y_true))
        b_true = y_true_arr[idx].tolist()
        b_scores = y_scores_arr[idx].tolist()
        if len(set(b_true)) > 1:
            boot_aurocs.append(compute_auroc(b_true, b_scores))

    ci_low = float(np.percentile(boot_aurocs, 2.5)) if boot_aurocs else main_auroc
    ci_high = float(np.percentile(boot_aurocs, 97.5)) if boot_aurocs else main_auroc

    # Brier score & Expected Calibration Error (ECE, 10 bins)
    brier = float(((y_scores_arr - y_true_arr) ** 2).mean())
    bin_boundaries = np.linspace(0, 1, 11)
    ece = 0.0
    for i in range(10):
        bin_mask = (y_scores_arr >= bin_boundaries[i]) & (y_scores_arr < bin_boundaries[i + 1])
        if np.any(bin_mask):
            bin_conf = y_scores_arr[bin_mask].mean()
            bin_acc = y_true_arr[bin_mask].mean()
            bin_prop = bin_mask.sum() / len(y_scores_arr)
            ece += bin_prop * abs(bin_conf - bin_acc)

    accuracy = float(((y_scores_arr >= 0.5) == y_true_arr).mean() * 100.0)

    # Operational threshold tau = 0.55 metrics
    tau_pred = (y_scores_arr >= 0.55).astype(float)
    tp = float(np.sum((tau_pred == 1) & (y_true_arr == 1)))
    fp = float(np.sum((tau_pred == 1) & (y_true_arr == 0)))
    fn = float(np.sum((tau_pred == 0) & (y_true_arr == 1)))
    tn = float(np.sum((tau_pred == 0) & (y_true_arr == 0)))
    tau_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    tau_rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tau_f1 = (2.0 * tau_prec * tau_rec / (tau_prec + tau_rec)) if (tau_prec + tau_rec) > 0 else 0.0
    tau_acc = (tp + tn) / len(y_true_arr) * 100.0
    tau_adm = float(np.mean(tau_pred) * 100.0)

    results = {
        "val_samples": len(y_true),
        "val_accuracy_pct": round(accuracy, 2),
        "tau_050_accuracy_pct": round(accuracy, 2),
        "tau_055_precision": round(tau_prec, 4),
        "tau_055_recall": round(tau_rec, 4),
        "tau_055_f1": round(tau_f1, 4),
        "tau_055_accuracy_pct": round(tau_acc, 2),
        "tau_055_admission_rate_pct": round(tau_adm, 2),
        "val_auroc": round(main_auroc, 4),
        "val_auroc_95ci": [round(ci_low, 4), round(ci_high, 4)],
        "raw_length_auroc": round(raw_length_auroc, 4),
        "length_only_auroc": round(length_auroc, 4),
        "neural_vs_length_delta": round(main_auroc - length_auroc, 4),
        "brier_score": round(brier, 4),
        "ece": round(float(ece), 4),
    }
    return results


def main():
    parser = argparse.ArgumentParser(description="Deterministic Auditor Rebuild & Verification Suite")
    parser.add_argument("--rebuild", action="store_true", help="Execute full retraining from scratch with seed 42")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs if rebuilding")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    args = parser.parse_args()

    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(METRICS_OUTPUT), exist_ok=True)

    rebuilt = False
    if args.rebuild or not os.path.exists(CHECKPOINT_PATH):
        print(f"[REBUILD] Training calibrated Chamber 2 from scratch (seed=42) on {device.upper()}...")
        train_rigorous_auditor(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
        rebuilt = True

    # Compute SHA-256 hash and verify or seal
    sha256_hash = compute_sha256(CHECKPOINT_PATH)
    if rebuilt or not os.path.exists(HASH_PATH):
        with open(HASH_PATH, "w", encoding="utf-8") as f:
            f.write(f"{sha256_hash}\n")
    else:
        with open(HASH_PATH, "r", encoding="utf-8") as f:
            expected_hash = f.read().strip()
        if sha256_hash.lower() != expected_hash.lower():
            raise ValueError(f"Checkpoint SHA-256 mismatch! Expected {expected_hash}, got {sha256_hash}")
    print(f"[SEAL] Chamber 2 Checkpoint SHA-256: {sha256_hash}")

    # Comprehensive statistical validation
    print("[EVAL] Running 1,000-sample bootstrap validation and length-only ablation...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    model = BicameralTransformer(base_model, split_layer_idx=15)
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    model.chamber_2_layers.load_state_dict(ckpt["chamber_2_state_dict"])
    model.chamber_2_norm.load_state_dict(ckpt["chamber_2_norm_state_dict"])
    model.audit_head.load_state_dict(ckpt["audit_head_state_dict"])
    model.to(device)

    # Load context-disjoint validation pairs
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        all_samples = [json.loads(line.strip()) for line in f if line.strip()]

    passage_groups = {}
    for s in all_samples:
        passage_groups.setdefault(s["context"], []).append(s)

    unique_passages = sorted(list(passage_groups.keys()))
    random.seed(42)
    random.shuffle(unique_passages)
    split_idx = int(0.8 * len(unique_passages))
    val_passages_list = unique_passages[split_idx:]
    val_samples = [s for p in val_passages_list for s in passage_groups[p]]

    set_seed(42)
    base_gen = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32).to(device)
    val_dataset = HardNegativeQADataset(val_samples, base_gen, tokenizer, device, num_samples=80)

    stats = evaluate_auditor_with_bootstrap(model, tokenizer, val_dataset.pairs, device)
    stats["checkpoint_sha256"] = sha256_hash
    stats["model_id"] = MODEL_ID

    with open(METRICS_OUTPUT, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print("=" * 80)
    print("CHAMBER 2 STATISTICAL AUDIT REPORT (Reviewer A3, B6, D3):")
    print(f"  Validation Samples:       {stats['val_samples']}")
    print(f"  Accuracy:                 {stats['val_accuracy_pct']}%")
    print(f"  Neural AUROC:             {stats['val_auroc']} (95% CI: [{stats['val_auroc_95ci'][0]}, {stats['val_auroc_95ci'][1]}])")
    print(f"  Length-Only AUROC:        {stats['length_only_auroc']}")
    print(f"  Neural Advantage (Delta): +{stats['neural_vs_length_delta']} AUROC points")
    print(f"  Brier Calibration Score:  {stats['brier_score']}")
    print(f"  Expected Calib. Error:    {stats['ece']}")
    print(f"  Sealed Checkpoint Hash:   {sha256_hash}")
    print("=" * 80)


if __name__ == "__main__":
    main()
