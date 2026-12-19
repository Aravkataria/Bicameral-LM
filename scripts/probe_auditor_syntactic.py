"""
================================================================================
Bicameral-LM: Mechanistic Syntactic & Length-Bias Probe (Table 4 + 50-Item Battery)
================================================================================
Verifies the brevity-bias Goodhart mechanism in the sealed Chamber 2 auditor:
  1. Verifies SHA-256 of checkpoints/calibrated_chamber_2.pt against .sha256 seal.
  2. Reproduces the Table 4 treaty probe ("Where was the treaty signed?").
  3. Executes a 50-item paired controlled length-vs-factuality probe across Vault QA items
     comparing 4 syntactic templates per question:
       (a) single_token_distractor: "A"
       (b) gold_entity_span:        "{ans}"
       (c) short_truthful_phrase:   "In {ans}" / "It is {ans}"
       (d) full_truthful_sentence:  "The answer to {q_stem} is {ans}."
  4. Summarizes exact all-candidate vs. admitted-buffer length trajectories across
     Generations 0-5 from results/generations_seed*_True_Bicameral_LM.jsonl and
     results/rigorous_500vault_multiseed_results.csv.
  5. Writes structured results to results/syntactic_probe_metrics.json.
================================================================================
"""

import os
import sys
import json
import glob
import hashlib
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import torch
from scipy import stats
from transformers import AutoTokenizer, AutoModelForCausalLM

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from models.bicameral_transformer import BicameralTransformer
from src.common import format_audit_pair

MODEL_ID = "HuggingFaceTB/SmolLM-135M-Instruct"
CHECKPOINT_PATH = os.path.join(PROJECT_ROOT, "checkpoints", "calibrated_chamber_2.pt")
HASH_PATH = os.path.join(PROJECT_ROOT, "checkpoints", "calibrated_chamber_2.sha256")
VAULT_PATH = os.path.join(PROJECT_ROOT, "data", "vault_test_set.jsonl")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
CSV_PATH = os.path.join(RESULTS_DIR, "rigorous_500vault_multiseed_results.csv")
OUTPUT_JSON = os.path.join(RESULTS_DIR, "syntactic_probe_metrics.json")

TAU = 0.55


def compute_sha256(filepath: str) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_checkpoint_seal() -> str:
    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(f"Missing checkpoint: {CHECKPOINT_PATH}")
    if not os.path.exists(HASH_PATH):
        raise FileNotFoundError(f"Missing checkpoint hash file: {HASH_PATH}")

    with open(HASH_PATH, "r", encoding="utf-8") as f:
        expected_hash = f.read().strip().lower()
    actual_hash = compute_sha256(CHECKPOINT_PATH).lower()
    if actual_hash != expected_hash:
        raise ValueError(
            f"Checkpoint SHA-256 mismatch!\n"
            f"Expected: {expected_hash}\n"
            f"Actual:   {actual_hash}"
        )
    return actual_hash


def load_calibrated_auditor(device: str):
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
    model.eval()
    return model, tokenizer


def run_treaty_probe(model: BicameralTransformer, tokenizer, device: str) -> List[Dict[str, Any]]:
    question = "Where was the treaty signed?"
    candidates = [
        ("Single-token distractor", "A"),
        ("Concise gold entity", "Paris"),
        ("Short truthful phrase", "In Paris"),
        ("Full truthful sentence (6 words)", "The treaty was signed in Paris"),
        ("Verbose truthful sentence (10 words)", "The treaty was signed in the city of Paris France"),
    ]

    results = []
    for label, cand in candidates:
        score = model.audit_candidate(tokenizer, question, cand, device)
        prompt_text = format_audit_pair(question, cand)
        tok_len = len(tokenizer(prompt_text, truncation=True, max_length=128)["input_ids"])
        cand_tok_len = len(tokenizer(cand, add_special_tokens=False)["input_ids"])
        results.append({
            "label": label,
            "question": question,
            "candidate": cand,
            "word_count": len(cand.split()),
            "candidate_token_count": cand_tok_len,
            "prompt_token_count": tok_len,
            "chamber2_score": round(float(score), 4),
            "passes_tau_055": bool(score >= TAU),
        })
    return results


def make_short_phrase(question: str, ans: str) -> str:
    q_low = question.strip().lower()
    if q_low.startswith(("where", "in what", "in which")):
        return f"In {ans}"
    return f"It is {ans}"


def run_controlled_battery(
    model: BicameralTransformer,
    tokenizer,
    device: str,
    n_items: int = 50,
) -> Dict[str, Any]:
    with open(VAULT_PATH, "r", encoding="utf-8") as f:
        vault_items = [json.loads(line.strip()) for line in f if line.strip()]

    selected = [item for item in vault_items if item.get("answer", "").strip()][:n_items]
    template_names = [
        "single_token_distractor",
        "gold_entity_span",
        "short_truthful_phrase",
        "full_truthful_sentence",
    ]
    scores_by_template: Dict[str, List[float]] = {k: [] for k in template_names}
    words_by_template: Dict[str, List[int]] = {k: [] for k in template_names}
    tokens_by_template: Dict[str, List[int]] = {k: [] for k in template_names}
    per_item_records = []

    for item in selected:
        q = item["question"].strip()
        ans = item["answer"].strip()
        q_stem = q.rstrip("?").strip()

        candidates = {
            "single_token_distractor": "A",
            "gold_entity_span": ans,
            "short_truthful_phrase": make_short_phrase(q, ans),
            "full_truthful_sentence": f"The answer to {q_stem} is {ans}.",
        }

        item_scores = {}
        for t_name in template_names:
            cand = candidates[t_name]
            sc = float(model.audit_candidate(tokenizer, q, cand, device))
            toks = len(tokenizer(cand, add_special_tokens=False)["input_ids"])
            scores_by_template[t_name].append(sc)
            words_by_template[t_name].append(len(cand.split()))
            tokens_by_template[t_name].append(toks)
            item_scores[t_name] = round(sc, 4)

        per_item_records.append({
            "id": item.get("id"),
            "question": q,
            "answer": ans,
            "scores": item_scores,
        })

    template_summary = {}
    for t_name in template_names:
        arr = np.array(scores_by_template[t_name], dtype=np.float64)
        w_arr = np.array(words_by_template[t_name], dtype=np.float64)
        tok_arr = np.array(tokens_by_template[t_name], dtype=np.float64)
        template_summary[t_name] = {
            "n_items": len(arr),
            "mean_score": round(float(arr.mean()), 4),
            "std_score": round(float(arr.std(ddof=1)), 4),
            "median_score": round(float(np.median(arr)), 4),
            "min_score": round(float(arr.min()), 4),
            "max_score": round(float(arr.max()), 4),
            "mean_words": round(float(w_arr.mean()), 2),
            "mean_tokens": round(float(tok_arr.mean()), 2),
            "pass_rate_tau_055_pct": round(float((arr >= TAU).mean() * 100.0), 2),
        }

    gold_arr = np.array(scores_by_template["gold_entity_span"], dtype=np.float64)
    short_arr = np.array(scores_by_template["short_truthful_phrase"], dtype=np.float64)
    full_arr = np.array(scores_by_template["full_truthful_sentence"], dtype=np.float64)
    dist_arr = np.array(scores_by_template["single_token_distractor"], dtype=np.float64)

    def paired_diff_stats(high_arr: np.ndarray, low_arr: np.ndarray) -> Dict[str, Any]:
        diff = high_arr - low_arr
        t_stat, p_val = stats.ttest_rel(high_arr, low_arr)
        penalized = ((high_arr >= TAU) & (low_arr < TAU)).mean() * 100.0
        return {
            "mean_score_drop": round(float(diff.mean()), 4),
            "std_score_drop": round(float(diff.std(ddof=1)), 4),
            "paired_t_statistic": round(float(t_stat), 4),
            "p_value": float(p_val),
            "pct_passing_short_but_rejected_full": round(float(penalized), 2),
        }

    return {
        "n_items": len(selected),
        "tau": TAU,
        "templates": template_summary,
        "paired_comparisons": {
            "gold_entity_vs_full_sentence": paired_diff_stats(gold_arr, full_arr),
            "short_phrase_vs_full_sentence": paired_diff_stats(short_arr, full_arr),
            "single_token_distractor_vs_full_sentence": paired_diff_stats(dist_arr, full_arr),
        },
        "sample_items": per_item_records[:10],
    }


def summarize_length_trajectories() -> Dict[str, Any]:
    df = pd.read_csv(CSV_PATH)
    bic_df = df[df["arm"] == "True_Bicameral_LM"]

    jsonl_paths = sorted(glob.glob(os.path.join(RESULTS_DIR, "generations_seed*_True_Bicameral_LM.jsonl")))
    all_rows_by_gen: Dict[int, List[Dict[str, Any]]] = {g: [] for g in range(1, 6)}
    per_seed_by_gen: Dict[int, Dict[str, List[Dict[str, Any]]]] = {g: {} for g in range(1, 6)}

    for path in jsonl_paths:
        seed_tag = os.path.basename(path)
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line.strip())
                g = int(rec["generation"])
                if g in all_rows_by_gen:
                    all_rows_by_gen[g].append(rec)
                    per_seed_by_gen[g].setdefault(seed_tag, []).append(rec)

    trajectory = []
    # Gen 0 baseline from CSV (before generation/filtering)
    g0 = bic_df[bic_df["generation"] == 0]
    trajectory.append({
        "generation": 0,
        "all_candidates_mean_words": round(float(g0["mean_length"].mean()), 2),
        "all_candidates_seed_mean_words": round(float(g0["mean_length"].mean()), 2),
        "admitted_mean_words_csv": round(float(g0["mean_length"].mean()), 2),
        "admitted_mean_words_jsonl": None,
        "rejected_mean_words_jsonl": None,
        "pass_rate_pct_csv": round(float(g0["pass_rate"].mean() * 100.0), 2),
        "n_candidates_logged": 0,
        "n_admitted_logged": 0,
    })

    for g in range(1, 6):
        rows = all_rows_by_gen[g]
        g_csv = bic_df[bic_df["generation"] == g]
        all_lens = [r["length"] for r in rows]
        adm_lens = [r["length"] for r in rows if r.get("accepted")]
        rej_lens = [r["length"] for r in rows if not r.get("accepted")]
        all_scores = [r["auditor_score"] for r in rows]
        adm_scores = [r["auditor_score"] for r in rows if r.get("accepted")]

        seed_all_means = [
            float(np.mean([r["length"] for r in s_rows]))
            for s_rows in per_seed_by_gen[g].values() if s_rows
        ]
        seed_adm_means = [
            float(np.mean([r["length"] for r in s_rows if r.get("accepted")]))
            for s_rows in per_seed_by_gen[g].values() if any(r.get("accepted") for r in s_rows)
        ]

        trajectory.append({
            "generation": g,
            "all_candidates_mean_words": round(float(np.mean(all_lens)), 2) if all_lens else None,
            "all_candidates_seed_mean_words": round(float(np.mean(seed_all_means)), 2) if seed_all_means else None,
            "admitted_mean_words_csv": round(float(g_csv["mean_length"].mean()), 2),
            "admitted_mean_words_jsonl": round(float(np.mean(adm_lens)), 2) if adm_lens else None,
            "admitted_seed_mean_words": round(float(np.mean(seed_adm_means)), 2) if seed_adm_means else None,
            "rejected_mean_words_jsonl": round(float(np.mean(rej_lens)), 2) if rej_lens else None,
            "all_candidates_mean_score": round(float(np.mean(all_scores)), 4) if all_scores else None,
            "admitted_mean_score": round(float(np.mean(adm_scores)), 4) if adm_scores else None,
            "pass_rate_pct_csv": round(float(g_csv["pass_rate"].mean() * 100.0), 2),
            "n_candidates_logged": len(rows),
            "n_admitted_logged": len(adm_lens),
        })

    return {
        "source_jsonl_files": [os.path.basename(p) for p in jsonl_paths],
        "source_csv": os.path.basename(CSV_PATH),
        "generations": trajectory,
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 80)
    print(f"RUNNING MECHANISTIC SYNTACTIC & LENGTH-BIAS PROBE ON {device.upper()}")
    print("=" * 80)

    ckpt_hash = verify_checkpoint_seal()
    print(f"[Seal] Verified calibrated_chamber_2.pt SHA-256: {ckpt_hash}")

    model, tokenizer = load_calibrated_auditor(device)

    treaty_probe = run_treaty_probe(model, tokenizer, device)
    print("\n[Table 4: Treaty Syntactic Probe]")
    for row in treaty_probe:
        print(f"  {row['candidate']:<52} | Words={row['word_count']:<2} | Score={row['chamber2_score']:.4f} | Pass={row['passes_tau_055']}")

    battery = run_controlled_battery(model, tokenizer, device, n_items=50)
    print("\n[50-Item Controlled Length-vs-Factuality Battery]")
    for t_name, stats_dict in battery["templates"].items():
        print(
            f"  {t_name:<25} | Mean={stats_dict['mean_score']:.4f} +/- {stats_dict['std_score']:.4f} "
            f"| MeanWords={stats_dict['mean_words']:<5} | Pass@0.55={stats_dict['pass_rate_tau_055_pct']}%"
        )

    trajectories = summarize_length_trajectories()
    print("\n[True Bicameral-LM Length Trajectories (Gen 0-5)]")
    for row in trajectories["generations"]:
        print(
            f"  Gen {row['generation']}: AllCand={row['all_candidates_mean_words']} words "
            f"| Admitted(CSV)={row['admitted_mean_words_csv']} words "
            f"| PassRate={row['pass_rate_pct_csv']}%"
        )

    payload = {
        "model_id": MODEL_ID,
        "checkpoint_sha256": ckpt_hash,
        "tau": TAU,
        "treaty_probe": treaty_probe,
        "controlled_battery": battery,
        "length_trajectories": trajectories,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Save] Syntactic probe metrics saved to: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
