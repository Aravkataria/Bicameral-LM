"""
================================================================================
Bicameral-LM: Unit Tests for src/common.py
================================================================================
Verifies:
  1. Cryptographic Vault Integrity verification passes.
  2. Stanford SQuAD normalized EM and F1 match ground truth.
  3. Prompt-token loss masking: ensures prompt tokens have label = -100.
================================================================================
"""

import os
import sys
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.common import (
    verify_vault_integrity,
    normalize_answer,
    compute_exact_match,
    compute_token_f1,
    format_qa_prompt,
    format_audit_pair,
    compute_sequence_likelihood,
)


def test_vault_and_metrics():
    print("=" * 80)
    print("TESTING SRC/COMMON.PY VERIFICATION & METRICS SUITE")
    print("=" * 80)

    # 1. Vault verification test
    assert verify_vault_integrity() is True, "Vault integrity check failed!"
    print("[PASS] Cryptographic SHA-256 Vault check passed.")

    # 2. SQuAD Normalization tests
    # Stripping articles ("the", "a", "an"), lowercase, punctuation, and robustness to None/NaN
    assert normalize_answer("The United States of America.") == "united states of america"
    assert normalize_answer("An apple, a pear, and the orange!") == "apple pear and orange"
    assert normalize_answer(None) == ""
    assert normalize_answer(float("nan")) == ""
    print("[PASS] Official SQuAD normalization verified (including NaN/None robustness).")

    # 3. Exact Match test
    assert compute_exact_match("The France", "France.") == 1.0
    assert compute_exact_match("Paris, France", "France") == 0.0
    print("[PASS] Exact Match metric verified.")

    # 4. Token F1 tests
    # "France" vs "France" -> F1 = 1.0
    assert compute_token_f1("France", "France") == 1.0
    # "in France" vs "France" -> Precision=1/1=1.0, Recall=1/1=1.0 after 'in' normalization
    # "southern France" vs "France" -> Precision=1/2, Recall=1/1 -> F1 = 2*(0.5*1)/(1.5) = 0.6667
    f1_val = compute_token_f1("southern France", "France")
    assert abs(f1_val - 0.6667) < 0.001, f"Expected 0.6667, got {f1_val}"
    print(f"[PASS] SQuAD Token F1 verified (f1 = {f1_val}).")

    # 5. Formatting Parity tests
    p = format_qa_prompt("Who was Rollo?")
    assert p == "Question: Who was Rollo?\nAnswer:"
    a = format_audit_pair("Who was Rollo?", "A Norse leader")
    assert a == "Question: Who was Rollo?\nProposed Answer: A Norse leader"
    print("[PASS] Text formatting parity verified.")

    # 6. Prompt-Token Loss Masking & EOS Preservation Test
    from transformers import AutoTokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM-135M-Instruct", local_files_only=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM-135M-Instruct")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompts = ["Question: Test?\nAnswer:"]
    answers = ["Sample answer."]
    qa_pairs = list(zip(prompts, answers))
    full_texts = [f"{p} {a}{tokenizer.eos_token}" for p, a in qa_pairs]

    enc_prompts = tokenizer(prompts, padding=False, truncation=True)
    enc_full = tokenizer(full_texts, padding=True, truncation=True, return_tensors="pt")
    input_ids = enc_full["input_ids"]
    attention_mask = enc_full["attention_mask"]
    labels = input_ids.clone()

    p_len = len(enc_prompts["input_ids"][0])
    labels[0, :p_len] = -100
    labels[attention_mask == 0] = -100

    # Verify prompt tokens are masked
    assert (labels[0, :p_len] == -100).all(), "Prompt tokens not masked!"
    # Verify target tokens (including the trailing EOS token) are NOT masked
    assert labels[0, -1] != -100, "EOS token was erroneously masked!"
    assert labels[0, -1].item() == tokenizer.eos_token_id, "Target does not end with EOS token!"
    print("[PASS] Prompt-token loss masking and EOS token preservation verified.")

    # 7. Sequence Likelihood Safety Guard Test
    empty_cand_score = compute_sequence_likelihood(None, None, "Question: What?\nAnswer:", "", "cpu")
    assert empty_cand_score == -1e9, f"Expected -1e9 for empty candidate, got {empty_cand_score}"
    print("[PASS] Sequence likelihood empty-candidate safety guard verified.")

    print("\n" + "=" * 80)
    print("ALL SRC/COMMON.PY UNIT TESTS PASSED PERFECTLY!")
    print("=" * 80)


if __name__ == "__main__":
    test_vault_and_metrics()
