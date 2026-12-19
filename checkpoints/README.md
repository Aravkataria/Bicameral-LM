# Bicameral-LM: Chamber 2 Auditor Checkpoints

This directory houses the calibrated weights and cryptographic verification seals for Chamber 2 (the critical auditing hemisphere).

## Cryptographic Weight Verification Seal

The reference calibrated Chamber 2 weights match the following SHA-256 seal:

```text
f8e6c8487a1d6f57120bdb363eb0f9f7acfaa94635ade98c2481d3ac5eb71c48  calibrated_chamber_2.pt
```

This seal is recorded in `checkpoints/calibrated_chamber_2.sha256`.

## Local Deterministic Rebuild

Because binary model checkpoints exceed Git storage thresholds (>100MB), users can deterministically reproduce the calibrated weights from scratch using seed 42 in ~2 minutes on a consumer GPU:

```bash
# Rebuild from scratch using unified runner:
python run.py --rebuild-auditor

# Or directly:
python scripts/rebuild_auditor.py --rebuild
```

The script will calibrate Chamber 2 on the context-disjoint hard-negative QA pairs (`data/auditor_train_val.jsonl`), save `checkpoints/calibrated_chamber_2.pt`, re-verify the SHA-256 seal, and compute the 1,000-sample bootstrap validation statistics.
