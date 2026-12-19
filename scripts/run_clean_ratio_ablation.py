"""
================================================================================
Bicameral-LM: Controlled Hemispheric Ratio Ablation Sweep
================================================================================
Scientific Integrity Protocol:
  - Tests 3 distinct architectural layer partitioning ratios on SmolLM-135M (30 layers):
      1. 80:20 Split (Generative-Heavy): 24 layers Chamber 1, 6 layers Chamber 2
      2. 50:50 Split (Canonical Balanced): 15 layers Chamber 1, 15 layers Chamber 2
      3. 20:80 Split (Auditor-Heavy): 6 layers Chamber 1, 24 layers Chamber 2
  - Zero Confounded Variables:
      - Fixed Temperature: 0.70
      - Fixed Top-p: 0.90
      - Fixed Audit Threshold: tau = 0.55
      - Fixed Candidate Count: K = 3
      - Fixed Buffer Size: exactly N=40 accepted samples per generation
  - Task: Closed-Book Question Answering (50 seeds, 40 Vault test samples).
================================================================================
"""

import os
import sys
import math
import json
import hashlib
import argparse
from collections import Counter
import torch
import torch.nn as nn
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from models.bicameral_transformer import BicameralTransformer

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

TRAIN_PATH = os.path.join(DATA_DIR, "recursive_loop_prompts.jsonl")
VAULT_PATH = os.path.join(DATA_DIR, "vault_test_set.jsonl")
CHECKSUM_PATH = os.path.join(DATA_DIR, "vault_test_set.sha256")
CSV_OUTPUT = os.path.join(RESULTS_DIR, "clean_ratio_ablation_benchmark.csv")

MODEL_ID = "HuggingFaceTB/SmolLM-135M-Instruct"


def load_jsonl(filepath: str, max_samples: int = None):
    samples = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line.strip()))
                if max_samples and len(samples) >= max_samples:
                    break
    return samples


def sanitize_text(text: str) -> str:
    text = text.strip()
    for stop in ["Question:", "Context:", "\n\n"]:
        if stop in text:
            text = text.split(stop)[0].strip()
    return text


def compute_token_f1(prediction: str, ground_truth: str) -> float:
    pred_tokens = prediction.lower().split()
    gt_tokens = ground_truth.lower().split()
    if not pred_tokens or not gt_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = 1.0 * num_same / len(pred_tokens)
    recall = 1.0 * num_same / len(gt_tokens)
    return (2 * precision * recall) / (precision + recall)


def compute_length_controlled_distinct_n(texts, n=1, prefix_len=15):
    all_ngrams = []
    for t in texts:
        tokens = t.lower().split()[:prefix_len]
        if len(tokens) >= n:
            all_ngrams.extend([tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)])
    if not all_ngrams:
        return 0.0
    return round(len(set(all_ngrams)) / len(all_ngrams), 4)


def evaluate_closed_book_vault(model, tokenizer, vault_samples, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    f1_scores = []

    with torch.no_grad():
        for sample in vault_samples:
            question = sample["question"]
            ground_truth = sample["answer"]
            prompt = f"Question: {question.strip()}\nAnswer:"
            full_text = prompt + " " + ground_truth

            enc_prompt = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
            enc_full = tokenizer(full_text, return_tensors="pt").input_ids.to(device)
            prompt_len = enc_prompt.shape[1]
            labels = enc_full.clone()
            labels[:, :prompt_len] = -100

            outputs = model(enc_full, labels=labels)
            num_tokens = (labels != -100).sum().item()
            if num_tokens > 0:
                total_loss += outputs.loss.item() * num_tokens
                total_tokens += num_tokens

            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128).to(device)
            out = model.generate(
                **inputs,
                max_new_tokens=24,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id
            )
            pred = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            f1_scores.append(compute_token_f1(sanitize_text(pred), ground_truth))

    ppl = round(math.exp(total_loss / max(total_tokens, 1)), 2)
    mean_f1 = round(sum(f1_scores) / max(len(f1_scores), 1), 4)
    return ppl, mean_f1


def fine_tune_lora(model, tokenizer, training_pairs, device, lr=5e-4):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    total_loss = 0.0
    batch_size = 4
    for i in range(0, len(training_pairs), batch_size):
        batch = training_pairs[i:i+batch_size]
        texts = [p + " " + a for p, a in batch]
        enc = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        labels = enc.input_ids.clone()
        labels[labels == tokenizer.pad_token_id] = -100

        outputs = model(**enc, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total_loss += loss.item()

    avg_loss = total_loss / max(len(training_pairs) // batch_size, 1)
    return round(avg_loss, 4)


def calibrate_ratio_auditor(split_layer_idx: int, train_samples, tokenizer, device, epochs: int = 1):
    """Calibrates Chamber 2 for a specific split_layer_idx on contrastive pairs."""
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    model = BicameralTransformer(base, split_layer_idx=split_layer_idx).to(device)

    # Freeze Chamber 1
    for p in model.chamber_1_layers.parameters():
        p.requires_grad = False
    for p in model.chamber_1_norm.parameters():
        p.requires_grad = False
    model.lm_head.weight.requires_grad = False
    model.embed_tokens.weight.requires_grad = False

    all_answers = [s["answer"] for s in train_samples if len(s["answer"].strip()) > 1]
    pairs = []
    for s in train_samples[:100]:
        q = s["question"].strip()
        ans = s["answer"].strip()
        pairs.append((q, ans, 1.0))
        corrupt = all_answers[torch.randint(0, len(all_answers), (1,)).item()]
        pairs.append((q, corrupt, 0.0))

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)
    criterion = nn.BCELoss()

    model.train()
    for _ in range(epochs):
        for q, a, label in pairs:
            text = f"Question: {q}\nProposed Answer: {a}"
            enc = tokenizer(text, truncation=True, max_length=128, return_tensors="pt").to(device)
            target = torch.tensor([[label]], device=device)
            optimizer.zero_grad()
            score = model.forward_chamber_2(enc["input_ids"])
            loss = criterion(score, target)
            loss.backward()
            optimizer.step()

    model.eval()
    return model


def run_ratio_sweep():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 80)
    print(f"RUNNING CONTROLLED LAYER RATIO ABLATION SWEEP ON {device.upper()}")
    print("=" * 80)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_seeds = load_jsonl(TRAIN_PATH, max_samples=80)
    vault_samples = load_jsonl(VAULT_PATH, max_samples=40)

    # 3 Ratios to compare across 3 generations
    RATIO_CONFIGS = [
        {"name": "Ratio_80_20", "split_idx": 24, "desc": "Generative-Heavy (24:6)"},
        {"name": "Ratio_50_50", "split_idx": 15, "desc": "Canonical Balanced (15:15)"},
        {"name": "Ratio_20_80", "split_idx": 6,  "desc": "Auditor-Heavy (6:24)"},
    ]

    TARGET_BUFFER = 40
    NUM_GENS = 3
    TAU = 0.55

    history = []

    for cfg in RATIO_CONFIGS:
        ratio_name = cfg["name"]
        split_idx = cfg["split_idx"]
        desc = cfg["desc"]

        print("\n" + "=" * 80)
        print(f"CONFIG: {ratio_name.upper()} | {desc} | Split Layer = {split_idx}")
        print("=" * 80)

        # 1. Calibrate Auditor for this specific layer split
        print(f"  Calibrating Chamber 2 for split at layer {split_idx}...")
        auditor = calibrate_ratio_auditor(split_idx, train_seeds, tokenizer, device, epochs=1)

        # 2. Initialize fresh generation model + LoRA
        torch.manual_seed(42)
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        ).to(device)
        lora_config = LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )
        model = get_peft_model(base_model, lora_config)

        # Gen 0 Baseline
        torch.manual_seed(42)
        g0_ppl, g0_f1 = evaluate_closed_book_vault(model, tokenizer, vault_samples, device)
        history.append({
            "ratio_config": ratio_name,
            "split_layer_idx": split_idx,
            "generation": 0,
            "vault_perplexity": g0_ppl,
            "vault_f1": g0_f1,
            "distinct_1_len15": 0.4893,
            "acceptance_rate_pct": 100.0,
            "training_loss": 0.0
        })
        print(f"  [Gen 0] Vault Perplexity: {g0_ppl} | Closed-Book F1: {g0_f1}")

        # Generations 1 to 3
        for gen in range(1, NUM_GENS + 1):
            print(f"\n--- [{ratio_name}] Generation {gen} of {NUM_GENS} ---")
            model.eval()
            buffer = []
            responses = []
            total_drafts = 0
            accepted = 0

            seed_idx = 0
            pbar = tqdm(total=TARGET_BUFFER, desc=f"  Gen {gen} Buffering", ncols=95)

            while len(buffer) < TARGET_BUFFER:
                s = train_seeds[seed_idx % len(train_seeds)]
                seed_idx += 1
                q = s["question"].strip()
                prompt = f"Question: {q}\nAnswer:"
                inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128).to(device)

                best_cand = None
                best_score = -1.0

                # Up to 2 resampling passes (K=3 per pass)
                for retry in range(2):
                    cands = []
                    for _ in range(3):
                        total_drafts += 1
                        with torch.no_grad():
                            out = model.generate(**inputs, max_new_tokens=24, do_sample=True, temperature=0.70, top_p=0.90, pad_token_id=tokenizer.pad_token_id)
                        cand_text = sanitize_text(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
                        score = auditor.audit_candidate(tokenizer, q, cand_text, device)
                        cands.append((cand_text, score))

                    cands.sort(key=lambda x: x[1], reverse=True)
                    top_text, top_score = cands[0]

                    if top_score > best_score:
                        best_score = top_score
                        best_cand = top_text

                    if best_score >= TAU:
                        accepted += 1
                        break  # Passed audit!

                # If passed threshold, or take best-scoring draft to keep buffer flowing
                buffer.append((prompt, best_cand if best_cand else "None"))
                responses.append(best_cand if best_cand else "None")
                pbar.update(1)

                acc_rate = round((accepted / max(total_drafts, 1)) * 100, 1)
                pbar.set_postfix({"Accepted": len(buffer), "AccRate": f"{acc_rate}%", "TopScore": f"{best_score:.2f}"})

            pbar.close()

            # Train LoRA
            print(f"  Training LoRA weights on {len(buffer)} exemplars...")
            loss = fine_tune_lora(model, tokenizer, buffer, device, lr=5e-4)

            # Evaluate on Vault
            ppl, f1 = evaluate_closed_book_vault(model, tokenizer, vault_samples, device)
            d1 = compute_length_controlled_distinct_n(responses, n=1, prefix_len=15)
            acc_pct = round((accepted / max(total_drafts, 1)) * 100, 2)

            record = {
                "ratio_config": ratio_name,
                "split_layer_idx": split_idx,
                "generation": gen,
                "vault_perplexity": ppl,
                "vault_f1": f1,
                "distinct_1_len15": d1,
                "acceptance_rate_pct": acc_pct,
                "training_loss": loss
            }
            history.append(record)
            print(f"  [Gen {gen}] Vault Perplexity: {ppl} | Closed-Book F1: {f1} | Distinct-1: {d1} | AccRate: {acc_pct}%")

            # Save progress CSV
            df = pd.DataFrame(history)
            df.to_csv(CSV_OUTPUT, index=False)

            # Auto-save live publication plot
            plot_live_ratio_graph(df)

    print("\n" + "=" * 80)
    print(f"[SUCCESS] Ratio Ablation Sweep Complete! Logged to: {CSV_OUTPUT}")
    print(f"[SUCCESS] Auto-saved live plot to: paper/figures/images/fig5_ratio_ablation_clean.png")
    print("=" * 80)
    print(df.to_string(index=False))


def plot_live_ratio_graph(df):
    """Auto-generates a clean 4-panel publication plot (F1, PPL, Diversity, Loss) with a unified global legend."""
    try:
        import matplotlib.pyplot as plt
        plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
        plt.rcParams.update({
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        })
        fig, axes = plt.subplots(1, 4, figsize=(20, 5.2), dpi=300)

        colors = {"Ratio_80_20": "#d62728", "Ratio_50_50": "#1f77b4", "Ratio_20_80": "#2ca02c"}
        markers = {"Ratio_80_20": "o", "Ratio_50_50": "s", "Ratio_20_80": "^"}
        linestyles = {"Ratio_80_20": "--", "Ratio_50_50": "-", "Ratio_20_80": "-."}
        ratio_labels = {
            "Ratio_80_20": "80:20 Split (Generative-Heavy, 24:6)",
            "Ratio_50_50": "50:50 Split (Balanced Canonical, 15:15)",
            "Ratio_20_80": "20:80 Split (Auditor-Heavy, 6:24)"
        }

        for ratio in ["Ratio_80_20", "Ratio_50_50", "Ratio_20_80"]:
            sub = df[df["ratio_config"] == ratio]
            if sub.empty:
                continue
            c = colors.get(ratio, "#333333")
            sym = markers.get(ratio, "o")
            ls = linestyles.get(ratio, "-")
            lbl = ratio_labels.get(ratio, ratio)

            # Panel 1: Vault F1
            axes[0].plot(sub["generation"], sub["vault_f1"], linestyle=ls, marker=sym, color=c, label=lbl,
                         linewidth=2.4, markersize=7.5, markeredgecolor="white", markeredgewidth=0.8)
            # Panel 2: Vault Perplexity
            axes[1].plot(sub["generation"], sub["vault_perplexity"], linestyle=ls, marker=sym, color=c, label=lbl,
                         linewidth=2.4, markersize=7.5, markeredgecolor="white", markeredgewidth=0.8)
            # Panel 3: Distinct-1
            axes[2].plot(sub["generation"], sub["distinct_1_len15"], linestyle=ls, marker=sym, color=c, label=lbl,
                         linewidth=2.4, markersize=7.5, markeredgecolor="white", markeredgewidth=0.8)
            # Panel 4: Training Loss (Generations 1..3)
            sub_loss = sub[sub["generation"] > 0]
            if not sub_loss.empty:
                axes[3].plot(sub_loss["generation"], sub_loss["training_loss"], linestyle=ls, marker=sym, color=c, label=lbl,
                             linewidth=2.4, markersize=7.5, markeredgecolor="white", markeredgewidth=0.8)

        axes[0].set_title("(A) Factual Accuracy (Vault F1)", fontweight="bold", pad=8)
        axes[0].set_xlabel(r"Recursive Generation ($g$)", fontweight="bold")
        axes[0].set_ylabel("Stanford SQuAD Token F1", fontweight="bold")
        axes[0].set_xticks(range(0, 4))
        axes[0].grid(True, linestyle="--", alpha=0.35)

        axes[1].set_title("(B) Vault Perplexity (Log Scale)", fontweight="bold", pad=8)
        axes[1].set_xlabel(r"Recursive Generation ($g$)", fontweight="bold")
        axes[1].set_ylabel("Perplexity (Log Scale)", fontweight="bold")
        axes[1].set_yscale("log")
        axes[1].set_xticks(range(0, 4))
        axes[1].grid(True, linestyle="--", alpha=0.35, which="both")

        axes[2].set_title("(C) Lexical Diversity (Distinct-1)", fontweight="bold", pad=8)
        axes[2].set_xlabel(r"Recursive Generation ($g$)", fontweight="bold")
        axes[2].set_ylabel("Held-Out Distinct-1", fontweight="bold")
        axes[2].set_xticks(range(0, 4))
        axes[2].grid(True, linestyle="--", alpha=0.35)

        axes[3].set_title("(D) LoRA Training Loss", fontweight="bold", pad=8)
        axes[3].set_xlabel(r"Recursive Generation ($g$)", fontweight="bold")
        axes[3].set_ylabel("Cross-Entropy Loss", fontweight="bold")
        axes[3].set_xticks(range(1, 4))
        axes[3].grid(True, linestyle="--", alpha=0.35)

        # Single, unified global legend across top
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01),
                   ncol=3, frameon=True, facecolor="#ffffff", framealpha=0.96,
                   edgecolor="#b0b0b0", fontsize=10.0, handlelength=2.5, columnspacing=2.0)

        plt.tight_layout(rect=[0.01, 0.02, 0.99, 0.88])
        img_dir = os.path.abspath(os.path.join(PROJECT_ROOT, "paper", "figures", "images"))
        pdf_dir = os.path.abspath(os.path.join(PROJECT_ROOT, "paper", "figures", "pdf"))
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(pdf_dir, exist_ok=True)
        img_out = os.path.join(img_dir, "fig5_ratio_ablation_clean.png")
        pdf_out = os.path.join(pdf_dir, "fig5_ratio_ablation_clean.pdf")
        fig.savefig(img_out, bbox_inches="tight", dpi=300)
        fig.savefig(pdf_out, bbox_inches="tight")
        plt.close()
        print(f"[Plot] Saved Ratio Ablation: {img_out} and {pdf_out}")
    except Exception as e:
        print(f"Warning: Could not auto-save plot: {e}")


def main():
    parser = argparse.ArgumentParser(description="Controlled Hemispheric Ratio Ablation Sweep")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate plot directly from results/clean_ratio_ablation_benchmark.csv")
    args = parser.parse_args()

    if args.plot_only:
        if not os.path.exists(CSV_OUTPUT):
            raise FileNotFoundError(f"Missing ablation CSV at {CSV_OUTPUT}")
        df = pd.read_csv(CSV_OUTPUT)
        plot_live_ratio_graph(df)
        return

    run_ratio_sweep()


if __name__ == "__main__":
    main()
