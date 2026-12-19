"""
================================================================================
Bicameral-LM: Dataset Disjointness & Partition Integrity Unit Test
================================================================================
Verifies:
  1. Cryptographic Vault integrity matches sealed SHA-256 hash.
  2. Exactly 500 items in vault_test_set.jsonl.
  3. Context Disjointness: Zero context paragraph overlap between:
     - Auditor Train/Val (data/auditor_train_val.jsonl)
     - Recursive Loop Prompts (data/recursive_loop_prompts.jsonl)
     - Vault Test Set (data/vault_test_set.jsonl)
  4. ID Disjointness: Zero question ID overlap across all three sets.
  5. Question Text Disjointness: Zero question text overlap across all three sets.
================================================================================
"""

import os
import sys
import json

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.common import verify_vault_integrity

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
VAULT_PATH = os.path.join(DATA_DIR, "vault_test_set.jsonl")
AUDITOR_PATH = os.path.join(DATA_DIR, "auditor_train_val.jsonl")
PROMPTS_PATH = os.path.join(DATA_DIR, "recursive_loop_prompts.jsonl")


def load_items(filepath):
    items = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line.strip()))
    return items


def test_disjointness():
    print("=" * 80)
    print("VERIFYING DATASET PARTITION DISJOINTNESS & INTEGRITY")
    print("=" * 80)

    # 1. Cryptographic Vault Check
    assert verify_vault_integrity(), "Vault checksum verification failed!"
    print("[PASS] Vault SHA-256 seal verified.")

    # 2. Load sets
    vault_items = load_items(VAULT_PATH)
    auditor_items = load_items(AUDITOR_PATH)
    prompt_items = load_items(PROMPTS_PATH)

    print(f"Loaded: Vault={len(vault_items)}, Auditor={len(auditor_items)}, Prompts={len(prompt_items)}")
    assert len(vault_items) == 500, f"Expected 500 Vault items, got {len(vault_items)}"
    print("[PASS] Vault contains exactly 500 items.")

    # 3. Context paragraph overlap
    vault_contexts = set(item["context"].strip() for item in vault_items if "context" in item)
    auditor_contexts = set(item["context"].strip() for item in auditor_items if "context" in item)
    prompt_contexts = set(item["context"].strip() for item in prompt_items if "context" in item)

    overlap_va = vault_contexts & auditor_contexts
    overlap_vp = vault_contexts & prompt_contexts
    overlap_ap = auditor_contexts & prompt_contexts

    assert len(overlap_va) == 0, f"Vault and Auditor share {len(overlap_va)} context paragraphs!"
    assert len(overlap_vp) == 0, f"Vault and Prompts share {len(overlap_vp)} context paragraphs!"
    assert len(overlap_ap) == 0, f"Auditor and Prompts share {len(overlap_ap)} context paragraphs!"
    print("[PASS] Strict zero context paragraph overlap across all 3 partitions.")

    # 4. Question ID overlap
    vault_ids = set(item["id"] for item in vault_items)
    auditor_ids = set(item["id"] for item in auditor_items)
    prompt_ids = set(item["id"] for item in prompt_items)

    id_va = vault_ids & auditor_ids
    id_vp = vault_ids & prompt_ids
    id_ap = auditor_ids & prompt_ids

    assert len(id_va) == 0, f"Vault and Auditor share {len(id_va)} question IDs!"
    assert len(id_vp) == 0, f"Vault and Prompts share {len(id_vp)} question IDs!"
    assert len(id_ap) == 0, f"Auditor and Prompts share {len(id_ap)} question IDs!"
    print("[PASS] Strict zero question ID overlap across all 3 partitions.")

    # 5. Question text overlap
    vault_qs = set(item["question"].strip().lower() for item in vault_items)
    auditor_qs = set(item["question"].strip().lower() for item in auditor_items)
    prompt_qs = set(item["question"].strip().lower() for item in prompt_items)

    q_va = vault_qs & auditor_qs
    q_vp = vault_qs & prompt_qs
    q_ap = auditor_qs & prompt_qs

    assert len(q_va) == 0, f"Vault and Auditor share {len(q_va)} question texts!"
    assert len(q_vp) == 0, f"Vault and Prompts share {len(q_vp)} question texts!"
    assert len(q_ap) == 0, f"Auditor and Prompts share {len(q_ap)} question texts!"
    print("[PASS] Strict zero question text overlap across all 3 partitions.")

    print("=" * 80)
    print("ALL DATASET DISJOINTNESS TESTS PASSED PERFECTLY!")
    print("=" * 80)


if __name__ == "__main__":
    test_disjointness()
