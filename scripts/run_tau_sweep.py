"""
================================================================================
Bicameral-LM: Threshold Tau Sweep & Pareto Frontier Analysis (Reviewer A12)
================================================================================
Evaluates the internal Chamber 2 auditor across acceptance thresholds tau in [0.1, 0.9]
to characterize the tradeoff between data admission rate and factual precision.
Outputs:
  - results/tau_sweep_metrics.json
  - paper/figures/images/fig6_tau_sweep_pareto.png (and .pdf)
================================================================================
"""

import os
import sys
import json
import random
import numpy as np
import matplotlib.pyplot as plt
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from models.bicameral_transformer import BicameralTransformer
from scripts.train_auditor_rigorous import HardNegativeQADataset
from src.common import format_audit_pair

DATA_PATH = os.path.join(PROJECT_ROOT, "data", "auditor_train_val.jsonl")
CHECKPOINT_PATH = os.path.join(PROJECT_ROOT, "checkpoints", "calibrated_chamber_2.pt")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
FIGURES_IMG_DIR = os.path.join(PROJECT_ROOT, "paper", "figures", "images")
FIGURES_PDF_DIR = os.path.join(PROJECT_ROOT, "paper", "figures", "pdf")

MODEL_ID = "HuggingFaceTB/SmolLM-135M-Instruct"


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def run_tau_sweep():
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_IMG_DIR, exist_ok=True)
    os.makedirs(FIGURES_PDF_DIR, exist_ok=True)
    print("=" * 80)
    print(f"RUNNING THRESHOLD TAU SWEEP (REVIEWER A12) ON {device.upper()}")
    print("=" * 80)

    # 1. Load tokenizer and dataset
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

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
    print(f"[Dataset] Mining validation pairs from {len(val_samples)} validation QA items...")
    base_gen = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32).to(device)
    val_dataset = HardNegativeQADataset(val_samples, base_gen, tokenizer, device, num_samples=80)
    pairs = val_dataset.pairs
    print(f"Mined {len(pairs)} balanced gold & hard-negative validation pairs.")

    # 2. Build Bicameral model & restore Chamber 2 auditor weights
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    model = BicameralTransformer(base_model, split_layer_idx=15)
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    model.chamber_2_layers.load_state_dict(ckpt["chamber_2_state_dict"])
    model.chamber_2_norm.load_state_dict(ckpt["chamber_2_norm_state_dict"])
    model.audit_head.load_state_dict(ckpt["audit_head_state_dict"])
    model.to(device)
    model.eval()
    print(f"[Checkpoints] Loaded verified Chamber 2 weights from {CHECKPOINT_PATH}")

    # 3. Score all validation pairs
    y_true = []
    y_scores = []
    print("[Inference] Scoring pairs with frozen Chamber 2...")
    with torch.no_grad():
        for q, c, label in pairs:
            text = format_audit_pair(q, c)
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(device)
            score = model.forward_chamber_2(enc["input_ids"], attention_mask=enc.get("attention_mask", None)).item()
            y_scores.append(score)
            y_true.append(label)

    y_true = np.array(y_true)
    y_scores = np.array(y_scores)

    # 4. Sweep tau from 0.10 to 0.90 in steps of 0.05
    tau_values = np.round(np.arange(0.10, 0.95, 0.05), 2)
    sweep_results = []

    print("\n[Tau Sweep Table]")
    print(f"{'Tau':<8}{'Admission Rate':<18}{'Precision':<12}{'Recall':<12}{'F1':<12}{'Accuracy':<12}")
    print("-" * 74)

    for tau in tau_values:
        y_pred = (y_scores >= tau).astype(float)
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        fn = np.sum((y_pred == 0) & (y_true == 1))
        tn = np.sum((y_pred == 0) & (y_true == 0))

        adm_rate = float(np.mean(y_pred))
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        acc = float((tp + tn) / len(y_true))

        rec_entry = {
            "tau": float(tau),
            "admission_rate_pct": round(adm_rate * 100.0, 2),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "accuracy": round(acc, 4)
        }
        sweep_results.append(rec_entry)
        print(f"{tau:<8.2f}{adm_rate*100.0:<18.1f}%{prec:<12.4f}{rec:<12.4f}{f1:<12.4f}{acc:<12.4f}")

    # Save JSON output
    out_json = os.path.join(RESULTS_DIR, "tau_sweep_metrics.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(sweep_results, f, indent=2)
    print(f"\n[Save] Metrics saved to {out_json}")

    # 5. Plot Pareto Curve
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, ax1 = plt.subplots(figsize=(8.4, 4.0), dpi=300)

    taus = [r["tau"] for r in sweep_results]
    precs = [r["precision"] for r in sweep_results]
    recs = [r["recall"] for r in sweep_results]
    adms = [r["admission_rate_pct"] for r in sweep_results]
    f1s = [r["f1"] for r in sweep_results]

    l1, = ax1.plot(taus, precs, "o-", color="#0F766E", label="Factual Precision", linewidth=2.3, markersize=6.0, markeredgecolor="white", markeredgewidth=0.8)
    l2, = ax1.plot(taus, recs, "s--", color="#2563EB", label="Factual Recall", linewidth=2.1, markersize=6.0, markeredgecolor="white", markeredgewidth=0.8)
    l3, = ax1.plot(taus, f1s, "^-.", color="#7C3AED", label="Balanced F1", linewidth=2.1, markersize=6.0, markeredgecolor="white", markeredgewidth=0.8)

    ax1.set_xlabel("Auditor Acceptance Threshold ($\\tau$)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Classification Metric", fontsize=11, fontweight="bold")
    ax1.set_ylim(0.0, 1.05)
    ax1.set_xticks(np.arange(0.1, 1.0, 0.1))
    ax1.spines["top"].set_visible(False)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.25)
    ax1.xaxis.grid(False)

    # Highlight operational threshold tau=0.55
    l_tau = ax1.axvline(0.55, color="#DC2626", linestyle=":", linewidth=2.1, label="Operational $\\tau = 0.55$")

    # Secondary axis for admission rate
    ax2 = ax1.twinx()
    l4, = ax2.plot(taus, adms, "D:", color="#D97706", label="Buffer Admission Rate (%)", linewidth=2.1, markersize=5.5, markeredgecolor="white", markeredgewidth=0.8)
    ax2.set_ylabel("Admission Rate (%)", color="#D97706", fontsize=11, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor="#D97706")
    ax2.spines["top"].set_visible(False)
    ax2.set_ylim(0, 105)
    ax2.grid(False)

    all_lines = [l1, l2, l3, l4, l_tau]
    all_labels = [l.get_label() for l in all_lines]
    ax1.legend(all_lines, all_labels, loc="lower left", frameon=True, facecolor="#ffffff", framealpha=0.96, edgecolor="#CBD5E1", fontsize=8.8, handlelength=2.2)

    plt.title("Chamber 2 Auditor: $\\tau$ Sensitivity & Pareto Trade-off", fontsize=12, fontweight="bold", pad=8)
    plt.tight_layout()

    out_png = os.path.join(FIGURES_IMG_DIR, "fig6_tau_sweep_pareto.png")
    out_pdf = os.path.join(FIGURES_PDF_DIR, "fig6_tau_sweep_pareto.pdf")
    fig.savefig(out_png.replace("\\", "/"), bbox_inches="tight", dpi=300)
    fig.savefig(out_pdf.replace("\\", "/"), bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Pareto plot saved to {out_png} and {out_pdf}")


if __name__ == "__main__":
    run_tau_sweep()
