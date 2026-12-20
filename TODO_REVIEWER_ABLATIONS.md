# Reviewer-Proofing Ablations & Follow-Up Tasks

> **Note:** Local planning checklist for IJCAI 2027 (#148). Do **not** push to GitHub until explicitly instructed.

---

## Already Running / Completed
- [x] **Exp B (Unfrozen / Re-Calibrated Auditor at `0.5B` on SQuAD)** — Completed (`36` rows in `results_gen/unfrozen_auditor_squad_results.csv`, 3 seeds, Gen 0–5).
- [ ] **Exp A (`GSM8K` Generalization at `0.5B` & `7.0B`)** — Running on Kaggle (`A_05b` and `A_7b`). Merge CSVs/JSON into `results_gen/` and update `paper/appendix.tex` + `paper/main.tex` once finished.

---

## Next Ablations to Work On (Ranked by ROI)

### 1. [HIGH ROI] Additional Models Around the `0.66B–0.82B` Boundary (Cross-Family Check)
- **Reviewer Point:** Current `Qwen2.5` sweep (`0.5B`, `1.5B`, `3B`, `7B`) leaves a `0.5B -> 1.5B` gap and relies mainly on `Qwen2.5` + `SmolLM`.
- **Plan:**
  - `Qwen2.5` has no `0.6B–1.0B` checkpoints, so run a **cross-family boundary check** on SQuAD (`Baseline_Unconstrained` + `True_Bicameral_LM`, 3 seeds):
    - **`Qwen/Qwen3-0.6B`** (`0.6B`, ungated; disable thinking mode for fair comparison)
    - **`allenai/OLMo-2-0425-1B-Instruct`** (`1.0B`, ungated, Llama-style layers compatible with `ZeroCopyBicameralWrapper`) — *or* **`meta-llama/Llama-3.2-1B-Instruct`** (`1.24B`, requires `HF_TOKEN`)
  - **Note:** Avoid `google/gemma-3-1b-it` (gated + dual-RoPE/sliding-window attention requires extra wrapper changes).
  - **Presentation:** Report as a **Cross-Family Boundary Check** in the Appendix (do not splice cross-family points onto the within-family `Qwen2.5` power-law fit).
- **Estimated Compute:** ~1.5–2.5 hours per model on a single Kaggle T4.

### 2. [MEDIUM-HIGH ROI] No-Firewall / Shared-Adapter Ablation (`0.5B` SQuAD)
- **Reviewer Point:** Compare the full architecture against a version without explicit gradient isolation to verify the firewall contributes to behavior rather than being an implementation detail.
- **Plan:**
  - Add a `No_Firewall_Shared_Adapter` arm at `0.5B` on SQuAD (3 seeds, Gen 0–5): remove `disable_adapter()` / `detach(h)` isolation during calibration & re-calibration so the generator and auditor share weights/gradients.
  - Compare against `Bicameral_Frozen_0.5B` and `Bicameral_Recalibrated_0.5B` (Exp B) to test whether removing isolation causes Chamber 2 representations to drift with generator collapse.
- **Estimated Compute:** ~1.5–2 hours on a single Kaggle T4.

### 3. [CHEAP / QUICK EVAL] Chamber 2 vs. Independent Semantic Correctness Metric
- **Reviewer Point:** Establish whether Chamber 2 learns meaningful correctness signals rather than acceptance-correlated patterns.
- **Context Already in Paper:** Oracle Filter (`F1 > 0`), $\Delta_{\text{AUROC}}$ (Neural vs. Length-Only), adversarial syntactic probes (`"A"`, `"The"`, entity swaps), and `GSM8K` final-number exact match.
- **Plan:**
  - Write a lightweight evaluation script (no new training) that scores held-out `Gen 0` and `Gen 5` outputs with Chamber 2 and computes AUROC / correlation against **true SQuAD F1** (and **GSM8K exact match**) across scales (`0.5B`, `1.5B`, `3B`, `7B`).

### 4. [LOW ROI AT 7B] Additional Seeds (`5+` Seeds vs. `3` Seeds)
- **Reviewer Point:** Three seeds are a starting point; five or more give tighter variability estimates for scaling and `GSM8K`.
- **Context Already in Paper:** `135M` already uses **5 seeds** (`210` checkpoints).
- **Plan:**
  - Keep **3 seeds at `7B`** unless spare Kaggle quota remains (each extra `7B` seed pair on `GSM8K` costs ~2.5–3+ hours on `T4 x2`).
  - Optionally add seeds `44, 45` at **`0.5B`** (~1–1.5 hours) if time permits.
