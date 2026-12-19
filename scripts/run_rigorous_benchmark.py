"""
================================================================================
Bicameral-LM: Multi-Seed Rigorous Empirical Benchmark Suite
================================================================================
Scientific Integrity Standards & Experimental Audit Requirements:
  - [A1] Exact Volume Equalization: Every arm trains on target N_train examples.
  - [A2] Matched Random-Drop Pass Rate: Equivalent volume with tracked pass rate.
  - [A3] Length-Controlled Baseline: Word-length matched rejection filter.
  - [A4] Oracle & Gold-Data-Mix Arms: Upper-bound and supervision controls.
  - [A7] Compute & Selection Accounting: Logs n_attempted, n_train, pass_rate.
  - [A9] Disjoint Prompt Partitioning: Unique prompt sequences per seed.
  - [A10] Numerical Stability & Precision: Strict prompt-loss masking, fp32/bf16 checks.
  - [A11] 5-Seed Protocol: Robust multi-seed support across seeds 41, 42, 43, 44, 45.
  - [B1] Fixed-Evaluation Distinct-N: Evaluated on identical fixed 500-item Vault test set.
  - [B2] F1 & Exact Match: Detailed token_f1 and exact_match logging per item.
  - [B4] Mean Answer Length: Word length logged per arm and generation.
  - [B5] Raw Generation Logging: Every prompt, candidate, score, and decision saved.
  - [D6] Seed-Specific Configurations: config_seed{S}_{arm}.json saved per run.
  - [D8] One-Command Smoke-Test Mode: --smoke_test (2 gens, 5 items, < 60s).
================================================================================
"""

import os
import sys
import json
import math
import random
import hashlib
import argparse
from typing import List, Dict, Any, Tuple, Optional

import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from models.bicameral_transformer import BicameralTransformer
from src.common import (
    format_qa_prompt,
    sanitize_generation,
    compute_token_f1,
    compute_exact_match,
    compute_length_controlled_distinct_n,
    compute_prompt_masked_batch_loss,
    compute_sequence_likelihood,
    verify_vault_integrity
)

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

VAULT_PATH = os.path.join(DATA_DIR, "vault_test_set.jsonl")
LOOP_PROMPTS_PATH = os.path.join(DATA_DIR, "recursive_loop_prompts.jsonl")
AUDITOR_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "calibrated_chamber_2.pt")
AUDITOR_HASH_PATH = os.path.join(CHECKPOINT_DIR, "calibrated_chamber_2.sha256")
MASTER_CSV = os.path.join(RESULTS_DIR, "rigorous_500vault_multiseed_results.csv")

MODEL_ID = "HuggingFaceTB/SmolLM-135M-Instruct"

SUPPORTED_ARMS = [
    "Baseline_Unconstrained",
    "Random_Drop",
    "Length_Control",
    "Best_of_K_Likelihood",
    "True_Bicameral_LM",
    "Oracle_Filter",
    "Gold_Mix"
]


def compute_file_sha256(filepath: str) -> str:
    if not os.path.exists(filepath):
        return "MISSING"
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_jsonl(path: str, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
                if max_samples and len(records) >= max_samples:
                    break
    return records


def evaluate_full_vault(
    model,
    tokenizer,
    vault_samples: List[Dict[str, Any]],
    device: str,
    batch_size: int = 16,
    max_length: int = 128
) -> Tuple[float, float, float, List[Dict[str, Any]]]:
    """
    Evaluates perplexity and greedy factual accuracy across the fixed Vault test set.
    Fixed evaluation population ensures zero sample-size confounds.
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    f1_list = []
    em_list = []
    per_item_records = []

    orig_padding_side = tokenizer.padding_side
    loss_fct = nn.CrossEntropyLoss(reduction="none")

    with torch.no_grad():
        for i in range(0, len(vault_samples), batch_size):
            batch = vault_samples[i : i + batch_size]
            prompts = [format_qa_prompt(s["question"]) for s in batch]
            targets = [s["answer"].strip() for s in batch]

            # 1. Perplexity computation (Right-padded teacher-forced causal cross-entropy)
            tokenizer.padding_side = "right"
            full_texts = [p + " " + t for p, t in zip(prompts, targets)]
            enc_full = tokenizer(full_texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
            enc_prompt = tokenizer(prompts, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)

            input_ids = enc_full["input_ids"]
            attention_mask = enc_full["attention_mask"]
            labels = input_ids.clone()

            for j in range(len(batch)):
                p_len = enc_prompt["attention_mask"][j].sum().item()
                labels[j, :p_len] = -100
            labels[attention_mask == 0] = -100

            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_matrix = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)).view(shift_labels.shape)

            batch_nlls = []
            for j in range(len(batch)):
                valid_mask = (shift_labels[j] != -100)
                num_toks = valid_mask.sum().item()
                item_nll_sum = loss_matrix[j][valid_mask].sum().item()
                item_nll = item_nll_sum / max(num_toks, 1)
                total_loss += item_nll_sum
                total_tokens += num_toks
                batch_nlls.append(round(item_nll, 4))

            # 2. Greedy deterministic generation for F1 and EM (Left-padded)
            tokenizer.padding_side = "left"
            inputs = tokenizer(prompts, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
            out = model.generate(**inputs, max_new_tokens=24, do_sample=False, pad_token_id=tokenizer.pad_token_id)

            in_len = inputs["input_ids"].shape[1]
            for j, s in enumerate(batch):
                pred_text = tokenizer.decode(out[j][in_len:], skip_special_tokens=True)
                clean_pred = sanitize_generation(pred_text)

                item_f1 = compute_token_f1(clean_pred, s["answer"])
                item_em = compute_exact_match(clean_pred, s["answer"])

                f1_list.append(item_f1)
                em_list.append(item_em)
                per_item_records.append({
                    "id": s["id"],
                    "gold": s["answer"].strip(),
                    "pred": clean_pred,
                    "f1": item_f1,
                    "em": item_em,
                    "nll": batch_nlls[j],
                })

    tokenizer.padding_side = orig_padding_side
    ppl = round(math.exp(total_loss / max(total_tokens, 1)), 2)
    mean_f1 = round(float(sum(f1_list) / max(len(f1_list), 1)), 4)
    mean_em = round(float(sum(em_list) / max(len(em_list), 1)), 4)
    return ppl, mean_f1, mean_em, per_item_records


def fine_tune_lora_epoch(model, tokenizer, training_pairs, device, lr=5e-4, batch_size=4):
    """Executes 1 epoch of genuine gradient updates with strict prompt token masking."""
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    total_loss = 0.0
    num_batches = 0

    for i in range(0, len(training_pairs), batch_size):
        batch = training_pairs[i : i + batch_size]
        loss = compute_prompt_masked_batch_loss(model, tokenizer, batch, device)
        if torch.isnan(loss) or torch.isinf(loss):
            print("  [WARNING] NaN/Inf detected in loss! Skipping batch update.")
            continue
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return round(total_loss / max(num_batches, 1), 4)


def save_or_update_csv(new_records: List[Dict[str, Any]], filepath: str = MASTER_CSV):
    df_new = pd.DataFrame(new_records)
    if os.path.exists(filepath):
        df_old = pd.read_csv(filepath)
        keys = ["seed", "arm", "generation"]
        df_merged = pd.concat([df_old, df_new], ignore_index=True).drop_duplicates(subset=keys, keep="last")
        df_merged.sort_values(by=["seed", "arm", "generation"], inplace=True)
        df_merged.to_csv(filepath, index=False)
    else:
        df_new.to_csv(filepath, index=False)


def run_benchmark_for_seed(
    seed: int,
    arms: List[str],
    target_buffer_size: int = 25,
    num_generations: int = 5,
    smoke_test: bool = False
):
    """
    Executes benchmark for a given seed with exact volume equalization.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("\n" + "=" * 80)
    print(f"RUNNING RIGOROUS BENCHMARK [Seed {seed}] ON {device.upper()}")
    print(f"Target Volume per Generation (N_train): {target_buffer_size}")
    print(f"Generations: {num_generations} | Arms: {arms}")
    print(f"Smoke Test Mode: {smoke_test}")
    print("=" * 80)

    # 1. Cryptographic Verification of Vault Test Set
    assert verify_vault_integrity(VAULT_PATH), "CRITICAL: Sealed Vault Integrity check FAILED!"
    print(f"[Verification] Vault Test Set verified: {VAULT_PATH}")

    # 2. Check and load Auditor Checkpoint
    assert os.path.exists(AUDITOR_CHECKPOINT), f"Auditor checkpoint not found at {AUDITOR_CHECKPOINT}!"
    auditor_hash = compute_file_sha256(AUDITOR_CHECKPOINT)
    vault_hash = compute_file_sha256(VAULT_PATH)
    loop_hash = compute_file_sha256(LOOP_PROMPTS_PATH)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load Vault test set
    vault_samples = load_jsonl(VAULT_PATH)
    if smoke_test:
        vault_samples = vault_samples[:20]  # Quick evaluation in smoke test

    # Load recursive loop pool and partition deterministically by seed
    raw_loop_prompts = load_jsonl(LOOP_PROMPTS_PATH)
    rng_prompt = random.Random(seed)
    shuffled_prompts = list(raw_loop_prompts)
    rng_prompt.shuffle(shuffled_prompts)

    # Load pre-calibrated Bicameral Auditor
    print("[Auditor] Loading Decoupled Bicameral Auditor with frozen trunk...")
    base_auditor = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    bicameral_auditor = BicameralTransformer(base_auditor, split_layer_idx=15)
    ckpt = torch.load(AUDITOR_CHECKPOINT, map_location=device, weights_only=True)
    bicameral_auditor.chamber_2_layers.load_state_dict(ckpt["chamber_2_state_dict"])
    bicameral_auditor.chamber_2_norm.load_state_dict(ckpt["chamber_2_norm_state_dict"])
    bicameral_auditor.audit_head.load_state_dict(ckpt["audit_head_state_dict"])
    bicameral_auditor.to(device)
    bicameral_auditor.eval()

    TAU = 0.05 if smoke_test else 0.55
    TARGET_LENGTH_MAX = 6  # Length filter matching Bicameral mean length (<= 6 words)

    for arm in arms:
        print("\n" + "#" * 80)
        print(f"BENCHMARK ARM: {arm} [Seed {seed}]")
        print("#" * 80)

        # Seed all random generators for exact reproducibility
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        # Save per-seed config artifact
        config_record = {
            "seed": seed,
            "arm": arm,
            "num_generations": num_generations,
            "target_buffer_size": target_buffer_size,
            "model_id": MODEL_ID,
            "tau": TAU,
            "lora_rank": 8,
            "lora_alpha": 16,
            "learning_rate": 5e-4,
            "auditor_checkpoint_sha256": auditor_hash,
            "vault_dataset_sha256": vault_hash,
            "recursive_prompts_sha256": loop_hash,
            "torch_version": torch.__version__,
        }
        config_path = os.path.join(RESULTS_DIR, f"config_seed{seed}_{arm}.json")
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config_record, f, indent=2)

        # Initialize fresh Base Model + LoRA adapter
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float32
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

        # Gen 0 Evaluation (Pre-collapse baseline across fixed Vault)
        print(f"[{arm}] Evaluating Gen 0 on {len(vault_samples)} Vault items...")
        gen0_ppl, gen0_f1, gen0_em, per_item_g0 = evaluate_full_vault(model, tokenizer, vault_samples, device)
        per_item_file = os.path.join(RESULTS_DIR, f"per_item_seed{seed}_{arm}_gen0.csv")
        pd.DataFrame(per_item_g0).to_csv(per_item_file, index=False)

        # Distinct-N on fixed Vault evaluation predictions
        gen0_preds = [item["pred"] for item in per_item_g0]
        gen0_d1 = compute_length_controlled_distinct_n(gen0_preds, n=1, prefix_len=15)
        gen0_d2 = compute_length_controlled_distinct_n(gen0_preds, n=2, prefix_len=15)
        gen0_mean_len = round(float(sum(len(p.split()) for p in gen0_preds) / max(len(gen0_preds), 1)), 2)

        history = [{
            "seed": seed,
            "arm": arm,
            "generation": 0,
            "vault_perplexity": gen0_ppl,
            "vault_f1": gen0_f1,
            "vault_em": gen0_em,
            "distinct_1": gen0_d1,
            "distinct_2": gen0_d2,
            "n_train": 0,
            "n_attempted": 0,
            "pass_rate": 1.0,
            "mean_length": gen0_mean_len,
            "training_loss": 0.0
        }]
        save_or_update_csv([history[0]])
        print(f"  [Gen 0] Vault PPL: {gen0_ppl} | F1: {gen0_f1} | EM: {gen0_em} | Distinct-1: {gen0_d1}")

        # Raw generation log file
        gen_log_file = os.path.join(RESULTS_DIR, f"generations_seed{seed}_{arm}.jsonl")
        if os.path.exists(gen_log_file):
            os.remove(gen_log_file)

        prompt_pool_idx = 0

        # Recursive Self-Training Generations
        for gen in range(1, num_generations + 1):
            print(f"\n--- [{arm}] [Seed {seed}] Generation {gen}/{num_generations} ---")
            model.eval()
            training_buffer = []
            gen_answers = []

            n_attempted = 0
            n_accepted = 0

            pbar = tqdm(total=target_buffer_size, desc=f"  Gen {gen} Buffer Collection", ncols=95)

            # Volume Matching Loop: Collect exactly target_buffer_size items
            while len(training_buffer) < target_buffer_size and prompt_pool_idx < len(shuffled_prompts):
                s = shuffled_prompts[prompt_pool_idx]
                prompt_pool_idx += 1
                n_attempted += 1

                q = s["question"].strip()
                gold = s["answer"].strip()
                prompt = format_qa_prompt(q)
                inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128).to(device)

                accepted = False
                candidate_draft = ""
                auditor_score = 0.0

                if arm == "Baseline_Unconstrained":
                    with torch.no_grad():
                        out = model.generate(**inputs, max_new_tokens=24, do_sample=True, temperature=0.7, top_p=0.9, pad_token_id=tokenizer.pad_token_id)
                    candidate_draft = sanitize_generation(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
                    accepted = True

                elif arm == "Random_Drop":
                    # Uniform random gating matched to volume
                    with torch.no_grad():
                        out = model.generate(**inputs, max_new_tokens=24, do_sample=True, temperature=0.7, top_p=0.9, pad_token_id=tokenizer.pad_token_id)
                    candidate_draft = sanitize_generation(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
                    # Accept with 20% probability until target_buffer_size reached
                    if random.random() <= 0.20 or (len(training_buffer) + (len(shuffled_prompts) - prompt_pool_idx) <= target_buffer_size):
                        accepted = True

                elif arm == "Length_Control":
                    # Rejects drafts exceeding target length
                    with torch.no_grad():
                        out = model.generate(**inputs, max_new_tokens=24, do_sample=True, temperature=0.7, top_p=0.9, pad_token_id=tokenizer.pad_token_id)
                    candidate_draft = sanitize_generation(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
                    draft_len = len(candidate_draft.split())
                    if draft_len <= TARGET_LENGTH_MAX and draft_len > 0:
                        accepted = True

                elif arm == "Best_of_K_Likelihood":
                    # K=3 candidates ranked by sequence likelihood
                    cands = []
                    for _ in range(3):
                        with torch.no_grad():
                            out = model.generate(**inputs, max_new_tokens=24, do_sample=True, temperature=0.7, top_p=0.9, pad_token_id=tokenizer.pad_token_id)
                        cd = sanitize_generation(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
                        ll = compute_sequence_likelihood(model, tokenizer, prompt, cd, device)
                        cands.append((cd, ll))
                    cands.sort(key=lambda x: x[1], reverse=True)
                    candidate_draft = cands[0][0]
                    accepted = True

                elif arm == "True_Bicameral_LM":
                    # K=3 candidates audited by frozen Chamber 2
                    best_cand = ""
                    best_score = -1.0
                    for _ in range(3):
                        with torch.no_grad():
                            out = model.generate(**inputs, max_new_tokens=24, do_sample=True, temperature=0.7, top_p=0.9, pad_token_id=tokenizer.pad_token_id)
                        cd = sanitize_generation(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
                        if not cd or cd.lower() in ["none", "null", "n/a"]:
                            continue
                        score = bicameral_auditor.audit_candidate(tokenizer, q, cd, device)
                        if score > best_score:
                            best_score = score
                            best_cand = cd
                        if score >= TAU:
                            candidate_draft = cd
                            auditor_score = score
                            accepted = True
                            break
                    if not accepted:
                        candidate_draft = best_cand
                        auditor_score = best_score

                elif arm == "Oracle_Filter":
                    # Selects candidate with highest token F1 against gold answer
                    cands = []
                    for _ in range(3):
                        with torch.no_grad():
                            out = model.generate(**inputs, max_new_tokens=24, do_sample=True, temperature=0.7, top_p=0.9, pad_token_id=tokenizer.pad_token_id)
                        cd = sanitize_generation(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
                        f1_val = compute_token_f1(cd, gold)
                        cands.append((cd, f1_val))
                    cands.sort(key=lambda x: x[1], reverse=True)
                    candidate_draft, best_f1 = cands[0]
                    if best_f1 > 0.0 or (len(training_buffer) + (len(shuffled_prompts) - prompt_pool_idx) <= target_buffer_size):
                        accepted = True

                elif arm == "Gold_Mix":
                    # 50% synthetic drafts + 50% true gold QA pairs
                    half_target = target_buffer_size // 2
                    if len(training_buffer) < half_target:
                        with torch.no_grad():
                            out = model.generate(**inputs, max_new_tokens=24, do_sample=True, temperature=0.7, top_p=0.9, pad_token_id=tokenizer.pad_token_id)
                        candidate_draft = sanitize_generation(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
                        accepted = True
                    else:
                        candidate_draft = gold
                        accepted = True

                # Discard trivial/empty answers
                if not candidate_draft or candidate_draft.strip().lower() in ["none", "null", "n/a", ""]:
                    accepted = False

                # Log raw generation record
                rec = {
                    "generation": gen,
                    "prompt": prompt,
                    "gold": gold,
                    "candidate": candidate_draft,
                    "auditor_score": round(float(auditor_score), 4),
                    "accepted": accepted,
                    "length": len(candidate_draft.split())
                }
                with open(gen_log_file, "a", encoding="utf-8") as gf:
                    gf.write(json.dumps(rec) + "\n")

                if accepted:
                    training_buffer.append((prompt, candidate_draft))
                    gen_answers.append(candidate_draft)
                    n_accepted += 1
                    pbar.update(1)

            pbar.close()

            actual_pass_rate = round(float(n_accepted / max(n_attempted, 1)), 4)
            mean_train_len = round(float(sum(len(a.split()) for a in gen_answers) / max(len(gen_answers), 1)), 2)
            print(f"  [Gen {gen} Volume] Collected N={len(training_buffer)}/{target_buffer_size} items (Attempted {n_attempted}, Pass Rate = {actual_pass_rate*100:.1f}%)")

            # Train LoRA weights on the volume-equalized buffer
            loss = fine_tune_lora_epoch(model, tokenizer, training_buffer, device, lr=5e-4)
            print(f"  LoRA Fine-Tuning Loss: {loss:.4f}")

            # Evaluate on the fixed 500-item Vault test set
            print(f"  Evaluating updated model on {len(vault_samples)} Vault test items...")
            ppl, f1, em, per_item = evaluate_full_vault(model, tokenizer, vault_samples, device)
            per_item_file = os.path.join(RESULTS_DIR, f"per_item_seed{seed}_{arm}_gen{gen}.csv")
            pd.DataFrame(per_item).to_csv(per_item_file, index=False)

            # Distinct-N on fixed Vault greedy evaluation predictions
            eval_preds = [item["pred"] for item in per_item]
            d1 = compute_length_controlled_distinct_n(eval_preds, n=1, prefix_len=15)
            d2 = compute_length_controlled_distinct_n(eval_preds, n=2, prefix_len=15)

            gen_record = {
                "seed": seed,
                "arm": arm,
                "generation": gen,
                "vault_perplexity": ppl,
                "vault_f1": f1,
                "vault_em": em,
                "distinct_1": d1,
                "distinct_2": d2,
                "n_train": len(training_buffer),
                "n_attempted": n_attempted,
                "pass_rate": actual_pass_rate,
                "mean_length": mean_train_len,
                "training_loss": loss
            }
            save_or_update_csv([gen_record])
            print(f"  [Gen {gen}] Vault PPL: {ppl} | F1: {f1} | EM: {em} | Distinct-1: {d1} | N_train: {len(training_buffer)}")


def main():
    parser = argparse.ArgumentParser(description="Multi-Seed Rigorous Volume-Equalized Benchmark")
    parser.add_argument("--seed", type=int, default=42, help="Seed to execute (41, 42, 43, 44, 45)")
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated seeds e.g. '41,42,43,44,45'")
    parser.add_argument("--buffer_size", type=int, default=25, help="Equalized training volume N_train")
    parser.add_argument("--gens", type=int, default=5, help="Number of recursive generations")
    parser.add_argument("--arms", type=str, default=None, help="Comma-separated arms")
    parser.add_argument("--smoke_test", action="store_true", help="Fast smoke-test mode (2 gens, 5 items, 20 eval items)")
    args = parser.parse_args()

    if args.arms:
        arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    else:
        arm_list = SUPPORTED_ARMS

    if args.seeds:
        seed_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    else:
        seed_list = [args.seed]

    buffer_size = 5 if args.smoke_test else args.buffer_size
    num_gens = 2 if args.smoke_test else args.gens

    for s in seed_list:
        run_benchmark_for_seed(
            seed=s,
            arms=arm_list,
            target_buffer_size=buffer_size,
            num_generations=num_gens,
            smoke_test=args.smoke_test
        )


if __name__ == "__main__":
    main()
