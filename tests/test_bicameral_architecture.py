"""
================================================================================
Bicameral-LM: Architecture & Gradient Isolation Unit Tests
================================================================================
Verifies:
  1. Instantiation and layer partitioning (15 layers + 15 layers).
  2. Chamber 1 text generation forward pass.
  3. Chamber 2 factual consistency audit forward pass.
  4. Hemispheric Firewall Isolation:
     - Gradients from Chamber 2 Audit Loss DO NOT leak into Chamber 1.
     - Gradients from Chamber 1 LM Loss DO NOT leak into Chamber 2.
================================================================================
"""

import sys
import os
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from models.bicameral_transformer import build_bicameral_model


def test_bicameral_forward_and_isolation():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 80)
    print(f"RUNNING ARCHITECTURAL VERIFICATION SUITE ON: {device.upper()}")
    print("=" * 80)

    # 1. Build Model
    try:
        model, tokenizer = build_bicameral_model(device=device)
    except Exception as e:
        import pytest
        pytest.skip(f"Base model weights unavailable for live test: {e}")
        return

    # Verify layer partitions
    assert len(model.chamber_1_layers) == 15, f"Expected 15 layers in Chamber 1, got {len(model.chamber_1_layers)}"
    assert len(model.chamber_2_layers) == 15, f"Expected 15 layers in Chamber 2, got {len(model.chamber_2_layers)}"
    print("[PASS] Layer partition check: Chamber 1 (15 layers), Chamber 2 (15 layers).")

    # 2. Chamber 1 Generation Test
    test_prompt = "Question: In what country is Normandy located?\nAnswer:"
    input_ids = tokenizer(test_prompt, return_tensors="pt").input_ids.to(device)

    print("\n[Testing Chamber 1 Generation]...")
    generated_ids = model.generate_chamber_1(input_ids, max_new_tokens=10, temperature=0.7)
    generated_text = tokenizer.decode(generated_ids[0][input_ids.shape[1]:], skip_special_tokens=True)
    print(f"  Generated Draft tokens: {generated_ids.shape}")
    print(f"  Generated Text: '{generated_text.strip()}'")
    assert generated_ids.shape[1] > input_ids.shape[1], "Chamber 1 failed to generate tokens!"
    print("[PASS] Chamber 1 generation test passed.")

    # 3. Chamber 2 Audit Test
    print("\n[Testing Chamber 2 Audit Scoring]...")
    question = "In what country is Normandy located?"
    candidate = generated_text if generated_text.strip() else "France"
    audit_score = model.audit_candidate(tokenizer, question, candidate, device)
    print(f"  Candidate: '{candidate.strip()}'")
    print(f"  Chamber 2 Audit Score: {audit_score:.4f}")
    assert 0.0 <= audit_score <= 1.0, f"Audit score {audit_score} out of valid [0, 1] range!"
    print("[PASS] Chamber 2 audit score test passed.")

    # 4. Critical Test: Hemispheric Gradient Isolation
    print("\n[Testing Hemispheric Gradient Isolation]...")

    # A) Chamber 2 Isolation: Compute loss only on Chamber 2 Audit Head
    model.zero_grad()
    dummy_input = tokenizer("Test context and hypothesis", return_tensors="pt").input_ids.to(device)
    score = model.forward_chamber_2(dummy_input)
    target = torch.tensor([[1.0]], device=device)
    loss_c2 = torch.nn.functional.binary_cross_entropy(score, target)
    loss_c2.backward()

    # Check Chamber 1 layers: NONE should have gradients
    c1_leaked_grads = 0
    for name, p in model.chamber_1_layers.named_parameters():
        if p.grad is not None and p.grad.abs().sum().item() > 0:
            c1_leaked_grads += 1

    assert c1_leaked_grads == 0, f"CRITICAL: Chamber 2 loss leaked gradients into {c1_leaked_grads} Chamber 1 parameters!"
    print(f"[PASS] Chamber 2 -> Chamber 1 Isolation: 0 gradients leaked across {len(list(model.chamber_1_layers.parameters()))} Chamber 1 tensors.")

    # B) Chamber 1 Isolation: Compute loss only on Chamber 1 LM Head
    model.zero_grad()
    logits, _ = model.forward_chamber_1(dummy_input)
    target_tokens = dummy_input.clone()
    loss_c1 = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), target_tokens.view(-1))
    loss_c1.backward()

    # Check Chamber 2 layers: NONE should have gradients
    c2_leaked_grads = 0
    for name, p in model.chamber_2_layers.named_parameters():
        if p.grad is not None and p.grad.abs().sum().item() > 0:
            c2_leaked_grads += 1

    assert c2_leaked_grads == 0, f"CRITICAL: Chamber 1 loss leaked gradients into {c2_leaked_grads} Chamber 2 parameters!"
    print(f"[PASS] Chamber 1 -> Chamber 2 Isolation: 0 gradients leaked across {len(list(model.chamber_2_layers.parameters()))} Chamber 2 tensors.")

    # 5. Reviewer [D2] Requirement: Auditor Invariance Under Generator Weight Mutation
    print("\n[Testing Chamber 2 Invariance Under Generator Weight Mutation]...")
    q_test = "In what country is Normandy located?"
    a_test = "France"

    score_before = model.audit_candidate(tokenizer, q_test, a_test, device)

    # Mutate Chamber 1 weights randomly to simulate arbitrary generator training/drift
    with torch.no_grad():
        for p in model.chamber_1_layers.parameters():
            p.add_(torch.randn_like(p) * 0.1)

    score_after = model.audit_candidate(tokenizer, q_test, a_test, device)
    diff = abs(score_before - score_after)
    print(f"  Chamber 2 Score Before Mutation: {score_before:.6f}")
    print(f"  Chamber 2 Score After Mutation:  {score_after:.6f} (Diff = {diff:.2e})")
    assert diff < 1e-6, f"Chamber 2 output changed when generator weights mutated! Diff = {diff}"
    print("[PASS] Chamber 2 Invariance verified: generator parameter mutations have zero impact on frozen auditor scores.")

    print("\n" + "=" * 80)
    print("ALL BICAMERAL ARCHITECTURAL TESTS PASSED PERFECTLY!")
    print("=" * 80)


if __name__ == "__main__":
    test_bicameral_forward_and_isolation()
