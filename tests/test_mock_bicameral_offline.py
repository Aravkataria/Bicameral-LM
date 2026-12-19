"""
================================================================================
Bicameral-LM: Lightweight Offline Unit Tests & Benchmark Compliance Suite
================================================================================
Scientific & Engineering Standards:
  1. Runs 100% offline in < 2 seconds without downloading Hugging Face weights.
  2. Verifies true hemispheric gradient isolation:
     - Chamber 1 LM loss backward pass causes ZERO gradient in Chamber 2.
     - Generator parameter mutations do NOT perturb Chamber 2 scoring.
  3. Verifies benchmark data integrity and volume matching compliance:
     - Asserts N_train == 25 across all completed generation steps.
     - Asserts 5 seeds (41, 42, 43, 44, 45) and 7 arms with zero missing values.
================================================================================
"""

import os
import sys
import copy
import pytest
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import LlamaConfig, LlamaForCausalLM

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from models.bicameral_transformer import BicameralTransformer


def build_mock_bicameral_model():
    """Instantiates a lightweight 4-layer dummy transformer (2 layers Chamber 1, 2 layers Chamber 2)."""
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=128
    )
    base_model = LlamaForCausalLM(cfg)
    bicameral = BicameralTransformer(base_model, split_layer_idx=2)
    return bicameral


class TestBicameralOffline:

    def test_mock_architecture_layer_split(self):
        """Verifies 1:1 layer partition on a 4-layer mock model."""
        model = build_mock_bicameral_model()
        assert len(model.chamber_1_layers) == 2, f"Expected 2 layers in Chamber 1, got {len(model.chamber_1_layers)}"
        assert len(model.chamber_2_layers) == 2, f"Expected 2 layers in Chamber 2, got {len(model.chamber_2_layers)}"
        assert len(model.frozen_trunk) == 2, "Expected 2 layers in frozen trunk"

    def test_gradient_firewall_isolation(self):
        """
        Verifies mathematical gradient isolation:
        Backpropagating loss through Chamber 1 leaves Chamber 2 and Frozen Trunk grads as strictly None.
        """
        model = build_mock_bicameral_model()
        model.train()

        input_ids = torch.randint(0, 256, (1, 8))
        logits, _ = model.forward_chamber_1(input_ids)
        loss = logits.sum()
        loss.backward()

        # Generator layers should receive gradients
        has_ch1_grad = any(p.grad is not None for p in model.chamber_1_layers.parameters())
        assert has_ch1_grad, "Chamber 1 should receive gradients during LM backward pass!"

        # Chamber 2 layers must have strictly NO gradients
        for name, p in model.chamber_2_layers.named_parameters():
            assert p.grad is None, f"Gradient leakage detected in Chamber 2 parameter: {name}"

        # Frozen trunk must have strictly NO gradients
        for name, p in model.frozen_trunk.named_parameters():
            assert p.grad is None, f"Gradient leakage detected in Frozen Trunk parameter: {name}"

        # Reverse Isolation: Chamber 2 loss backward -> Chamber 1 has strictly NO gradients
        model.zero_grad()
        score = model.forward_chamber_2(input_ids)
        loss_c2 = score.sum()
        loss_c2.backward()

        for name, p in model.chamber_1_layers.named_parameters():
            assert p.grad is None, f"Gradient leakage detected in Chamber 1 parameter during Chamber 2 backward pass: {name}"

    def test_auditor_score_invariance_under_generator_mutation(self):
        """
        Verifies that aggressively corrupting Chamber 1 generator weights
        causes IDENTICALLY ZERO perturbation in Chamber 2 evaluation.
        """
        model = build_mock_bicameral_model()
        model.eval()

        input_ids = torch.randint(0, 256, (1, 8))
        with torch.no_grad():
            score_before = model.forward_chamber_2(input_ids).item()

        # Mutate Chamber 1 parameters with heavy Gaussian noise
        with torch.no_grad():
            for p in model.chamber_1_layers.parameters():
                p.add_(torch.randn_like(p) * 5.0)

        with torch.no_grad():
            score_after = model.forward_chamber_2(input_ids).item()

        diff = abs(score_before - score_after)
        assert diff < 1e-6, f"Auditor invariance violated! Score shifted by {diff} after generator mutation."

    def test_benchmark_data_volume_compliance(self):
        """
        Verifies rigorous empirical compliance of the master results file:
          - Exact N_train == 25 for every generation step > 0.
          - Full 5 seeds present: [41, 42, 43, 44, 45].
          - All 7 arms present with 6 generations each (210 rows total).
          - No NaN values in critical metrics.
        """
        csv_path = os.path.join(PROJECT_ROOT, "results", "rigorous_500vault_multiseed_results.csv")
        assert os.path.exists(csv_path), f"Results CSV missing at {csv_path}"

        df = pd.read_csv(csv_path)
        assert len(df) == 210, f"Expected 210 generation rows, found {len(df)}"

        # Verify seeds
        expected_seeds = [41, 42, 43, 44, 45]
        actual_seeds = sorted(df["seed"].unique())
        assert actual_seeds == expected_seeds, f"Expected seeds {expected_seeds}, found {actual_seeds}"

        # Verify arms
        expected_arms = {
            "Baseline_Unconstrained",
            "Random_Drop",
            "Length_Control",
            "Best_of_K_Likelihood",
            "True_Bicameral_LM",
            "Oracle_Filter",
            "Gold_Mix"
        }
        actual_arms = set(df["arm"].unique())
        assert actual_arms == expected_arms, f"Expected arms {expected_arms}, found {actual_arms}"

        # Verify volume matching compliance: N_train == 25 for all generations 1..5
        trained_gens = df[df["generation"] > 0]
        invalid_volume = trained_gens[trained_gens["n_train"] != 25]
        assert len(invalid_volume) == 0, f"Found {len(invalid_volume)} runs violating N_train == 25 volume quota!"

        # Verify no NaN values in metrics
        for col in ["vault_perplexity", "vault_f1", "vault_em", "distinct_1", "pass_rate"]:
            assert df[col].notna().all(), f"Found NaN values in column {col}"


if __name__ == "__main__":
    test = TestBicameralOffline()
    test.test_mock_architecture_layer_split()
    print("[PASS] test_mock_architecture_layer_split")
    test.test_gradient_firewall_isolation()
    print("[PASS] test_gradient_firewall_isolation")
    test.test_auditor_score_invariance_under_generator_mutation()
    print("[PASS] test_auditor_score_invariance_under_generator_mutation")
    test.test_benchmark_data_volume_compliance()
    print("[PASS] test_benchmark_data_volume_compliance")
    print("\n[SUCCESS] All offline unit tests & compliance checks passed cleanly!")
