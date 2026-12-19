"""
Bicameral-LM: 135M Mitigation Experiment — Dynamic Quota Relaxation
Tests whether removing forced quota pressure (evaluating fixed 75 prompts/gen
and admitting ONLY drafts that naturally pass Chamber 2 tau >= 0.55) prevents
single-token Goodhart collapse on SmolLM-135M-Instruct.
"""

import os
import sys
import json
import random
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from models.bicameral_transformer import BicameralTransformer
from src.common import (
    format_qa_prompt,
    sanitize_generation,
    compute_length_controlled_distinct_n,
    verify_vault_integrity,
)
from scripts.run_rigorous_benchmark import (
    VAULT_PATH,
    LOOP_PROMPTS_PATH,
    AUDITOR_CHECKPOINT,
    MODEL_ID,
    load_jsonl,
    evaluate_full_vault,
    fine_tune_lora_epoch,
)


def run_dynamic_quota_mitigation(seeds=(41, 42, 43, 44, 45), prompts_per_gen=75, num_generations=5, tau=0.55):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_csv = os.path.join(PROJECT_ROOT, "results", "mitigation_dynamic_quota_135m.csv")
    assert verify_vault_integrity(VAULT_PATH), "Vault integrity check failed!"

    rows = []
    completed_seeds = set()
    if os.path.exists(out_csv):
        df_existing = pd.read_csv(out_csv)
        for s_id, grp in df_existing.groupby("seed"):
            if set(grp["generation"]) >= set(range(0, num_generations + 1)):
                completed_seeds.add(int(s_id))
                rows.extend(grp.to_dict("records"))
    print(f"[Resume] Completed seeds preserved: {sorted(completed_seeds)}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    vault_samples = load_jsonl(VAULT_PATH)
    raw_loop_prompts = load_jsonl(LOOP_PROMPTS_PATH)

    base_auditor = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    bicameral_auditor = BicameralTransformer(base_auditor, split_layer_idx=15)
    ckpt = torch.load(AUDITOR_CHECKPOINT, map_location=device, weights_only=True)
    bicameral_auditor.chamber_2_layers.load_state_dict(ckpt["chamber_2_state_dict"])
    bicameral_auditor.chamber_2_norm.load_state_dict(ckpt["chamber_2_norm_state_dict"])
    bicameral_auditor.audit_head.load_state_dict(ckpt["audit_head_state_dict"])
    bicameral_auditor.to(device).eval()

    for seed in seeds:
        if seed in completed_seeds:
            print(f"[Skip] Seed {seed} already complete.")
            continue
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        shuffled_prompts = list(raw_loop_prompts)
        random.Random(seed).shuffle(shuffled_prompts)

        base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32).to(device)
        lora_cfg = LoraConfig(
            r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_model, lora_cfg)

        g0_ppl, g0_f1, g0_em, g0_items = evaluate_full_vault(model, tokenizer, vault_samples, device, batch_size=32)
        g0_preds = [x["pred"] for x in g0_items]
        rows.append({
            "seed": seed, "arm": "Dynamic_Quota_Relaxation", "generation": 0,
            "vault_perplexity": g0_ppl, "vault_f1": g0_f1, "vault_em": g0_em,
            "distinct_1": compute_length_controlled_distinct_n(g0_preds, n=1, prefix_len=15),
            "n_train": 0, "n_attempted": 0, "pass_rate": 1.0,
            "mean_length": round(sum(len(p.split()) for p in g0_preds) / max(len(g0_preds), 1), 2),
        })

        idx = 0
        for gen in range(1, num_generations + 1):
            model.eval()
            training_buffer, gen_answers = [], []
            n_attempted = 0
            for _ in range(prompts_per_gen):
                if idx >= len(shuffled_prompts):
                    break
                s = shuffled_prompts[idx]
                idx += 1
                n_attempted += 1
                q = s["question"].strip()
                prompt = format_qa_prompt(q)
                inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128).to(device)
                for _ in range(3):
                    with torch.no_grad():
                        out = model.generate(
                            **inputs, max_new_tokens=24, do_sample=True,
                            temperature=0.7, top_p=0.9, pad_token_id=tokenizer.pad_token_id,
                        )
                    cd = sanitize_generation(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
                    if not cd or cd.lower() in ["none", "null", "n/a"]:
                        continue
                    score = bicameral_auditor.audit_candidate(tokenizer, q, cd, device)
                    if score >= tau:
                        training_buffer.append((prompt, cd))
                        gen_answers.append(cd)
                        break

            if training_buffer:
                fine_tune_lora_epoch(model, tokenizer, training_buffer, device, lr=5e-4)

            ppl, f1, em, items = evaluate_full_vault(model, tokenizer, vault_samples, device, batch_size=32)
            preds = [x["pred"] for x in items]
            row = {
                "seed": seed, "arm": "Dynamic_Quota_Relaxation", "generation": gen,
                "vault_perplexity": ppl, "vault_f1": f1, "vault_em": em,
                "distinct_1": compute_length_controlled_distinct_n(preds, n=1, prefix_len=15),
                "n_train": len(training_buffer), "n_attempted": n_attempted,
                "pass_rate": round(len(training_buffer) / max(n_attempted, 1), 4),
                "mean_length": round(sum(len(a.split()) for a in gen_answers) / max(len(gen_answers), 1), 2) if gen_answers else 0.0,
            }
            rows.append(row)
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            print(f"[Seed {seed} | Gen {gen}] n_train={len(training_buffer)}/{n_attempted} PPL={ppl} F1={f1} EM={em} MeanLen={row['mean_length']}")

    df = pd.DataFrame(rows)
    print("\n=== Dynamic Quota Relaxation Summary (Gen 5) ===")
    print(df[df["generation"] == 5][["vault_perplexity", "vault_f1", "vault_em", "n_train", "mean_length"]].agg(["mean", "std"]))


if __name__ == "__main__":
    run_dynamic_quota_mitigation()
