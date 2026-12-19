"""
================================================================================
Bicameral-LM: Central Common Research Library (src/common.py)
================================================================================
Scientific Integrity Standards:
  1. Cryptographic Vault Integrity Verification (SHA-256).
  2. Official Stanford SQuAD Answer Normalization (Articles, Punctuation, Lowercase).
  3. Standard Token F1 and Exact Match (EM) Metrics.
  4. Prompt-Token Loss Masking (Labels = -100 on prompt tokens).
  5. Strict Text Formatting Parity for Generation and Auditing.
================================================================================
"""

import os
import re
import sys
import math
import string
import hashlib
import json
from collections import Counter
from typing import List, Dict, Tuple, Optional, Any

import torch
import torch.nn as nn
from transformers import PreTrainedTokenizer

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
VAULT_PATH = os.path.join(DATA_DIR, "vault_test_set.jsonl")
CHECKSUM_PATH = os.path.join(DATA_DIR, "vault_test_set.sha256")


# ----------------------------------------------------------------------
# 1. Cryptographic Vault Integrity Verification
# ----------------------------------------------------------------------
def verify_vault_integrity(vault_path: Optional[str] = None, checksum_path: Optional[str] = None) -> bool:
    """Verifies that vault_test_set.jsonl matches its sealed SHA-256 checksum byte-for-byte."""
    v_path = vault_path or VAULT_PATH
    c_path = checksum_path or CHECKSUM_PATH
    if not os.path.exists(c_path):
        raise FileNotFoundError(f"Missing checksum file: {c_path}")
    if not os.path.exists(v_path):
        raise FileNotFoundError(f"Missing sealed vault file: {v_path}")

    with open(c_path, "r", encoding="utf-8") as f:
        expected_hash = f.read().strip()

    hasher = hashlib.sha256()
    with open(v_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    actual_hash = hasher.hexdigest()

    if actual_hash.lower() != expected_hash.lower():
        raise ValueError(
            f"CRITICAL SCIENTIFIC ERROR: Vault test set integrity violation!\n"
            f"Expected SHA-256: {expected_hash}\n"
            f"Actual SHA-256:   {actual_hash}\n"
            f"The held-out Vault has been tampered with or modified!"
        )
    return True


# ----------------------------------------------------------------------
# 2. Official Stanford SQuAD Normalization & Metrics
# ----------------------------------------------------------------------
def normalize_answer(s: Any) -> str:
    """
    Standard SQuAD text normalization:
    Lowercases text, strips punctuation, removes articles ('a', 'an', 'the'),
    and consolidates multiple whitespace characters. Robust to None, float, and NaN values.
    """
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return ""
    text_str = str(s)

    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text: str) -> str:
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(text_str))))


def compute_exact_match(prediction: str, ground_truth: str) -> float:
    """Computes binary 1.0/0.0 Exact Match between normalized prediction and ground truth."""
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def compute_token_f1(prediction: str, ground_truth: str) -> float:
    """
    Computes standard SQuAD token-level Precision, Recall, and F1 score
    on normalized strings.
    """
    pred_tokens = normalize_answer(prediction).split()
    gt_tokens = normalize_answer(ground_truth).split()

    if not pred_tokens or not gt_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = 1.0 * num_same / len(pred_tokens)
    recall = 1.0 * num_same / len(gt_tokens)
    f1 = (2.0 * precision * recall) / (precision + recall)
    return float(round(f1, 4))


def compute_length_controlled_distinct_n(texts: List[str], n: int = 1, prefix_len: int = 15) -> float:
    """
    Computes Distinct-N on fixed-length prefixes to eliminate length bias.
    Distinct-N = (Unique N-grams in prefix) / (Total N-grams in prefix)
    """
    all_ngrams = []
    for t in texts:
        tokens = normalize_answer(t).split()[:prefix_len]
        if len(tokens) >= n:
            all_ngrams.extend([tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)])
    if not all_ngrams:
        return 0.0
    return float(round(len(set(all_ngrams)) / max(len(all_ngrams), 1), 4))


# ----------------------------------------------------------------------
# 3. Text Formatting Parity Functions
# ----------------------------------------------------------------------
def format_qa_prompt(question: str) -> str:
    """Standardized deterministic closed-book prompt template."""
    return f"Question: {question.strip()}\nAnswer:"


def format_audit_pair(question: str, candidate_answer: str) -> str:
    """Standardized deterministic audit evaluation template."""
    return f"Question: {question.strip()}\nProposed Answer: {candidate_answer.strip()}"


def sanitize_generation(raw_text: str) -> str:
    """Strips stop words and prompt echoes deterministically."""
    text = raw_text.strip()
    for stop in ["Question:", "Context:", "\n\n", "Answer:"]:
        if stop in text:
            text = text.split(stop)[0].strip()
    return text


# ----------------------------------------------------------------------
# 4. Correct Prompt-Token Loss Masking for LoRA Training
# ----------------------------------------------------------------------
def compute_prompt_masked_batch_loss(
    model: nn.Module,
    tokenizer: PreTrainedTokenizer,
    qa_pairs: List[Tuple[str, str]],
    device: torch.device,
    max_length: int = 128,
) -> torch.Tensor:
    """
    Computes autoregressive cross-entropy loss with STRICT prompt-token masking.
    Labels for prompt tokens are explicitly set to -100 so gradients ONLY flow
    from generating the answer tokens. Invariant to tokenizer padding_side.
    """
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    try:
        prompts = [p for p, a in qa_pairs]
        full_texts = [f"{p} {a}{tokenizer.eos_token}" for p, a in qa_pairs]

        enc_prompts = tokenizer(prompts, padding=False, truncation=True, max_length=max_length)
        enc_full = tokenizer(
            full_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        ).to(device)

        input_ids = enc_full["input_ids"]
        attention_mask = enc_full["attention_mask"]
        labels = input_ids.clone()

        # Mask out prompt tokens and padding tokens
        for i, p_enc in enumerate(enc_prompts["input_ids"]):
            prompt_len = len(p_enc)
            labels[i, :prompt_len] = -100

        # Mask padding tokens strictly by attention mask (preserves EOS tokens in target)
        labels[attention_mask == 0] = -100

        # Attention mask ensures padding tokens do not participate in self-attention
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        return outputs.loss
    finally:
        tokenizer.padding_side = orig_padding_side


def compute_sequence_likelihood(model, tokenizer, prompt: str, candidate: str, device: str) -> float:
    """Computes mean log-likelihood of candidate tokens given prompt (for Best-of-K Likelihood arm)."""
    if not candidate or not candidate.strip():
        return -1e9

    full_text = f"{prompt} {candidate.strip()}{tokenizer.eos_token}"
    enc_prompt = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    enc_full = tokenizer(full_text, return_tensors="pt").input_ids.to(device)
    p_len = enc_prompt.shape[1]
    labels = enc_full.clone()
    labels[:, :p_len] = -100

    if (labels != -100).sum() == 0:
        return -1e9

    with torch.no_grad():
        outputs = model(enc_full, labels=labels)
        if torch.isnan(outputs.loss) or torch.isinf(outputs.loss):
            return -1e9
        # return negative cross-entropy loss (higher is more likely)
        return -float(outputs.loss.item())

