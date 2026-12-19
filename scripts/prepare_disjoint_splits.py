"""
================================================================================
Bicameral-LM: Disjoint Dataset Partitioning & Vault Cryptographic Sealing
================================================================================
Scientific Integrity Standards (P0 Priority):
  1. Strict Context-Paragraph Disjointness:
     Partitions by Wikipedia article/paragraph, NOT by question ID.
     Ensures that the Auditor, Recursive Loop, and Held-out Vault NEVER share
     the same context paragraphs or facts.
  2. Complete 500-Item Vault:
     Extracts exactly 500 held-out evaluation items from unpolluted topics.
  3. SHA-256 Cryptographic Sealing:
     Computes and saves data/vault_test_set.sha256.
  4. Automated Disjointness Assertion:
     Verifies zero set intersection across IDs and context strings.
================================================================================
"""

import os
import sys
import json
import random
import hashlib
from typing import List, Dict, Set

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_SQUAD_PATH = os.path.join(DATA_DIR, "squad_raw.json")

VAULT_OUTPUT = os.path.join(DATA_DIR, "vault_test_set.jsonl")
CHECKSUM_OUTPUT = os.path.join(DATA_DIR, "vault_test_set.sha256")
AUDITOR_DATA_OUTPUT = os.path.join(DATA_DIR, "auditor_train_val.jsonl")
LOOP_PROMPTS_OUTPUT = os.path.join(DATA_DIR, "recursive_loop_prompts.jsonl")


def partition_squad_by_article():
    print("=" * 80)
    print("PARTITIONING SQUAD INTO STRICTLY DISJOINT PASSAGE SPLITS")
    print("=" * 80)

    if not os.path.exists(RAW_SQUAD_PATH):
        raise FileNotFoundError(f"Raw SQuAD dataset missing at: {RAW_SQUAD_PATH}")

    with open(RAW_SQUAD_PATH, "r", encoding="utf-8") as f:
        squad_json = json.load(f)

    articles = squad_json["data"]
    random.seed(42)  # Deterministic seed for reproducible split
    random.shuffle(articles)

    print(f"[Dataset] Total articles loaded: {len(articles)}")

    # We partition the 35 articles into 3 disjoint buckets:
    # 1. Vault Articles (Target: ~500 QA pairs)
    # 2. Auditor Calibration Articles (Target: ~1000 QA pairs)
    # 3. Recursive Loop Articles (Target: ~1000+ QA pairs)

    vault_samples = []
    auditor_samples = []
    loop_samples = []

    vault_contexts: Set[str] = set()
    auditor_contexts: Set[str] = set()
    loop_contexts: Set[str] = set()

    vault_ids: Set[str] = set()
    auditor_ids: Set[str] = set()
    loop_ids: Set[str] = set()

    stage = "vault"

    for article in articles:
        title = article.get("title", "Unknown")
        paragraphs = article["paragraphs"]

        article_qas = []
        for p in paragraphs:
            context = p["context"].strip()
            for qa in p["qas"]:
                q_id = qa["id"]
                question = qa["question"].strip()
                answers = qa["answers"]
                if not answers:
                    continue
                ans_text = answers[0]["text"].strip()
                if not question or not ans_text:
                    continue

                item = {
                    "id": q_id,
                    "title": title,
                    "question": question,
                    "context": context,
                    "answer": ans_text,
                    "prompt": f"Question: {question}\nAnswer:"
                }
                article_qas.append(item)

        # Assign article strictly to one bucket
        if stage == "vault":
            for item in article_qas:
                vault_samples.append(item)
                vault_contexts.add(item["context"])
                vault_ids.add(item["id"])
            if len(vault_samples) >= 500:
                stage = "auditor"
        elif stage == "auditor":
            for item in article_qas:
                auditor_samples.append(item)
                auditor_contexts.add(item["context"])
                auditor_ids.add(item["id"])
            if len(auditor_samples) >= 1000:
                stage = "loop"
        elif stage == "loop":
            for item in article_qas:
                loop_samples.append(item)
                loop_contexts.add(item["context"])
                loop_ids.add(item["id"])

    # Trim Vault to exactly 500 items
    vault_samples = vault_samples[:500]
    vault_contexts = {s["context"] for s in vault_samples}
    vault_ids = {s["id"] for s in vault_samples}

    # Trim Auditor to 1000 items
    auditor_samples = auditor_samples[:1000]
    auditor_contexts = {s["context"] for s in auditor_samples}
    auditor_ids = {s["id"] for s in auditor_samples}

    # Trim Loop Prompts to 1000 items
    loop_samples = loop_samples[:1000]
    loop_contexts = {s["context"] for s in loop_samples}
    loop_ids = {s["id"] for s in loop_samples}

    # ----------------------------------------------------------------------
    # Mathematical Disjointness Verification (P0 Assertion)
    # ----------------------------------------------------------------------
    context_leak_v_a = vault_contexts.intersection(auditor_contexts)
    context_leak_v_l = vault_contexts.intersection(loop_contexts)
    context_leak_a_l = auditor_contexts.intersection(loop_contexts)

    id_leak_v_a = vault_ids.intersection(auditor_ids)
    id_leak_v_l = vault_ids.intersection(loop_ids)
    id_leak_a_l = auditor_ids.intersection(loop_ids)

    assert len(context_leak_v_a) == 0, f"LEAK DETECTED: {len(context_leak_v_a)} contexts shared between Vault & Auditor!"
    assert len(context_leak_v_l) == 0, f"LEAK DETECTED: {len(context_leak_v_l)} contexts shared between Vault & Loop!"
    assert len(context_leak_a_l) == 0, f"LEAK DETECTED: {len(context_leak_a_l)} contexts shared between Auditor & Loop!"

    assert len(id_leak_v_a) == 0, f"LEAK DETECTED: {len(id_leak_v_a)} IDs shared between Vault & Auditor!"
    assert len(id_leak_v_l) == 0, f"LEAK DETECTED: {len(id_leak_v_l)} IDs shared between Vault & Loop!"
    assert len(id_leak_a_l) == 0, f"LEAK DETECTED: {len(id_leak_a_l)} IDs shared between Auditor & Loop!"

    print("[VERIFIED] Context Paragraph Overlap across all splits: EXACTLY ZERO.")
    print("[VERIFIED] Question ID Overlap across all splits: EXACTLY ZERO.")

    # ----------------------------------------------------------------------
    # Write Disjoint Files
    # ----------------------------------------------------------------------
    # 1. Vault Test Set (500 items)
    with open(VAULT_OUTPUT, "w", encoding="utf-8") as f:
        for s in vault_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"[Vault] Saved exactly {len(vault_samples)} held-out items to: {VAULT_OUTPUT}")

    # Cryptographic Hash Sealing
    hasher = hashlib.sha256()
    with open(VAULT_OUTPUT, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    vault_sha256 = hasher.hexdigest()

    with open(CHECKSUM_OUTPUT, "w", encoding="utf-8") as f:
        f.write(vault_sha256 + "\n")
    print(f"[Vault Seal] Cryptographic SHA-256 recorded: {vault_sha256}")

    # 2. Auditor Calibration Set (1000 items)
    with open(AUDITOR_DATA_OUTPUT, "w", encoding="utf-8") as f:
        for s in auditor_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"[Auditor Data] Saved {len(auditor_samples)} disjoint items to: {AUDITOR_DATA_OUTPUT}")

    # 3. Recursive Loop Prompts (1000 items)
    with open(LOOP_PROMPTS_OUTPUT, "w", encoding="utf-8") as f:
        for s in loop_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"[Loop Prompts] Saved {len(loop_samples)} disjoint prompt seeds to: {LOOP_PROMPTS_OUTPUT}")

    print("=" * 80)
    print("DISJOINT DATASET PREPARATION COMPLETED SUCCESSFULLY WITH ZERO LEAKAGE")
    print("=" * 80)


if __name__ == "__main__":
    partition_squad_by_article()
