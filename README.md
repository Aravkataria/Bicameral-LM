# Bicameral-LM: Hemispheric Layer Partitioning and the Dynamics of Internal Verifiers in Recursive Self-Training

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python: 3.9+](https://img.shields.io/badge/Python-3.9%2B-brightgreen.svg)](https://www.python.org/)
[![Hardware: CUDA / MPS / CPU](https://img.shields.io/badge/Hardware-CUDA%20%7C%20MPS%20%7C%20CPU-orange.svg)]()

**Project Codename:** `Bicameral-LM`  
**Title:** *Bicameral-LM: Hemispheric Layer Partitioning and the Dynamics of Internal Verifiers in Recursive Self-Training*  
**Domain:** Large Language Models (LLMs), Synthetic Data Curation, Model Collapse, Reward Over-Optimization  
**Hardware Target:** Consumer NVIDIA GPU (RTX 4050 Laptop / Kaggle T4 / A100) / Apple Silicon MPS / CPU  

---

## ⚡ Quick Start: One-Command Reproducibility

Anyone can clone and run Bicameral-LM out of the box in seconds:

```bash
cd bicameral-lm
pip install -r requirements.txt

# Option A: Interactive Terminal Menu
python run.py

# Option B: Fast Verification Flags
python run.py --check-env      # Pre-flight environment & Vault seal audit
python run.py --test           # Run offline unit tests (< 2s, zero downloads)
python run.py --plot           # Regenerate camera-ready figures & LaTeX tables (< 5s)
python run.py --probe          # Run Chamber 2 syntactic length-vs-factuality probe
python run.py --verify-paper   # Audit PDF formatting & compliance
python run.py --smoke-test     # Run 60-second live model smoke test
```

---

## 1. Executive Summary & Problem Statement

### 1.1 The "Data Wall"
According to foundational scaling laws (Chinchilla / Hoffmann et al.), scaling language models effectively requires a proportional increase in training tokens ($\approx 20\text{ tokens per parameter}$ for compute optimality). 
* Frontier models have consumed upwards of **15 Trillion tokens**.
* The global stock of human-generated, high-quality text is estimated by Epoch AI at **10 to 30 Trillion tokens**.
* The AI community is rapidly approaching the exhaustion of high-quality human text on the open web.

### 1.2 The Challenge: Recursive Model Collapse
Because human data is finite, future foundation models must train on **synthetic (AI-generated) data**. However, uncurated recursive self-training—training generation $g+1$ on outputs of generation $g$—triggers catastrophic degradation (Shumailov et al., *Nature* 2024; Gerstgrasser et al., 2024):
1. **Loss of Distributional Tails:** Autoregressive sampling concentrates around median probability modes, eliminating rare linguistic variety, nuanced reasoning, and lexical richness.
2. **Error Compounding:** Unchecked hallucinations become permanent training labels for subsequent generations ("digital inbreeding").
3. **Catastrophic Perplexity Explosion:** Language representations drift away from human ground truth, causing held-out test perplexity to blow up.

---

## 2. Biological Motivation: The Bicameral Mind & Hemispheric Lateralization

Standard Transformer architectures suffer from **monolithic homogeneity**:
* Monolithic models are single, undifferentiated vertical stacks of identical transformer blocks.
* When early layers hallucinate or commit an error, subsequent layers attend to and amplify the hallucination because there is no independent cognitive system to challenge it.

### 2.1 The Biological Inspiration
In cognitive science and neurobiology (notably the Nobel Prize-winning split-brain research of Roger Sperry and Michael Gazzaniga):
1. **Hemispheric Specialization:** The human brain operates via two functionally insulated systems:
   * **The Generative Hemisphere:** Constructive synthesis, narrative generation, and language composition.
   * **The Critical / Auditing Hemisphere:** Anomaly detection, contradiction monitoring, and semantic consistency checking.
2. **The "Corpus Callosum" Firewall:** The two hemispheres communicate across an insulated, bandwidth-regulated nerve bridge (the *corpus callosum*) that enforces distinct functional boundaries.
3. **Bicameral Checks and Balances:** An internal neural auditor evaluates synthetic candidates before admitting them to training.

---

## 3. Decoupled Hemispheric Auditing Architecture

Instead of relying solely on massive external reward models, **Bicameral-LM** partitions a single Transformer backbone into two functional hemispheres:

```
                           [ INPUT PROMPT ]
                                  │
                   ┌──────────────────────────────┐
                   │    GENERATIVE HEMISPHERE     │  Autoregressive Transformer + LoRA
                   │  "Left-Hemisphere Synthesis" │  Proposes candidate synthetic drafts
                   │     (Chamber 1 Layers)       │  for prompt seeds
                   └──────────────┬───────────────┘
                                  │  Candidate Draft
                   ═══════════════╪═══════════════
                     DIGITAL CORPUS CALLOSUM
                     (Mathematical Invariance)
                   - Chamber 2 routes via a frozen reference trunk copy (requires_grad = False)
                   - Hard gradient detachment: ∇_θ_auditor L_gen ≡ 0
                   - Verified invariance: Generator parameter mutations cause 0.00e+00 score drift
                   ═══════════════╪═══════════════
                                  │
                   ┌──────────────┴───────────────┐
                   │    CRITICAL AUDITING CHAMBER │  (Chamber 2 Layers + Classification Head)
                   │  "Right-Hemisphere Critic"   │  Neural critic calibrated with
                   │  (Frozen Reference Trunk)    │  hard-negative contrastive mining
                   └──────────────┬───────────────┘
                                  │
                     [ VERDICT / REJECTION GATE ]
           Passes Semantic Quality Bar (τ ≥ 0.55) ──> Admitted to Recursive Training Buffer
           Fails Consistency Audit                ──> Discarded / Regeneration Triggered
```

### 3.1 Architectural Properties
* **Mathematical Invariance Under Generator Mutation:** Chamber 2 routes inputs through a detached reference trunk copy (`self.frozen_trunk = copy.deepcopy(self.chamber_1_layers)`, `requires_grad = False`). Mutating or updating the generator's LoRA parameters causes **identically $0.00\times 10^0$ drift** in Chamber 2 consistency scores (`tests/test_mock_bicameral_offline.py`).
* **Auditor Calibration:** Trained with model-generated hard negatives, the neural auditor achieves **$\text{AUROC} = 0.8180$** (95% bootstrap CI: $[0.7464, 0.8865]$).
* **Exact Volume-Equalization & Compliance:** All experimental arms train on an **identically matched target volume ($N_{\text{train}} = 25$ examples per generation)**, eliminating sample-size confounds. Total attempted generations and empirical pass rates are logged per generation.

---

## 4. Empirical Benchmarks (5 Independent Seeds, 7 Experimental Arms)

Evaluated across **5 independent random seeds (41, 42, 43, 44, 45)** across **210 total recursive evaluations** on the cryptographically sealed **500-item held-out Vault test set** (`data/vault_test_set.jsonl`):

### 4.1 Master Generation 5 Scorecard ($N=5$ Seeds, Mean $\pm$ Standard Deviation)

| Experimental Arm | Gen 0 PPL | Gen 5 PPL ($\downarrow$) | Gen 5 Token F1 ($\uparrow$) | Exact Match | Distinct-1 | Pass Rate | Experimental Role & Scientific Finding |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Unconstrained Baseline** | 47.62 | $153.42 \pm 37.58$ | $0.0729 \pm 0.0041$ | $0.0008 \pm 0.0018$ | $0.2854$ | 86.3\% | **Recursive Drift:** Perplexity inflates $+222\%$ over 5 generations. |
| **Random Drop ($N=25$)** | 47.62 | $167.03 \pm 34.83$ | $0.0751 \pm 0.0125$ | $0.0052 \pm 0.0048$ | $0.2875$ | 18.3\% | **Volume Control:** Random volume throttling fails; tracks baseline drift ($p=0.68$). |
| **Length Control ($\leq 6$ words)** | 47.62 | $1,898.92 \pm 1,644.42$ | $0.0406 \pm 0.0314$ | $0.0136 \pm 0.0096$ | $0.4035$ | 94.2\% | **Length Truncation:** Aggressive length heuristics destroy linguistic structure. |
| **Best-of-K Likelihood ($K=3$)** | 47.62 | $183.38 \pm 35.09$ | $0.0729 \pm 0.0022$ | $0.0004 \pm 0.0009$ | $0.2877$ | 100.0\% | **Likelihood Amplification:** Self-likelihood amplifies high-confidence sampling delusions. |
| **Oracle Filter (Best F1 $> 0.0$)** | 47.62 | $141.83 \pm 31.03$ | $0.0766 \pm 0.0017$ | $0.0004 \pm 0.0009$ | $0.2906$ | 36.4\% | External gold-supervised filter; provides empirical anchor. |
| **Gold Mix (50\% Real Data)** | 47.62 | $58.88 \pm 13.19$ | $0.0865 \pm 0.0100$ | $0.0164 \pm 0.0082$ | $0.3618$ | 92.8\% | Human supervision upper bound; reliably prevents collapse ($p=0.012$). |
| **Bicameral-LM (Fixed Quota $N=25$)** | 47.62 | $1,044.85 \pm 641.71$ | $0.0002 \pm 0.0004$ | $0.0000 \pm 0.0000$ | $0.2108$ | 71.1\% | **Reward Over-Optimization:** Forced volume quotas induce Goodhart gaming via single-token outputs (Sec 4.2). |

---

### 4.2 Reward Over-Optimization under Fixed Volume Quotas

A central empirical discovery of this study is the mechanistic failure mode of learned verifiers under rigid production quotas:
* **The Forced Volume Quota Regime ($N_{\text{train}} = 25$):** When forced to satisfy a fixed production quota of 25 admitted exemplars per generation, the generator experiences intense selection pressure. At Generation 1, the empirical acceptance rate is only $\approx 8.0\%$, requiring an average of $324.2$ candidate drafts per seed ($1,621$ total across seeds).
* **Reward Over-Optimization (Gao et al., 2023):** Because ground-truth SQuAD answers are short entity spans (mean length $\approx 3$ words), the auditor carries an intrinsic brevity bias. Across recursive generations, the generator rapidly adapts to exploit this shortcut:
  * **Gen 1:** Mean candidate length $9.76$ words; admitted drafts average $2.32$ words (pass rate $8.0\%$).
  * **Gen 3:** Admitted drafts contract to $1.49$ words; pass rate rises to $30.2\%$.
  * **Gen 5:** The generator collapses into emitting degenerate single-character completions (e.g., `"A"`, `"C"`, mean length exactly $1.00$ words). These trivial tokens eliminate internal semantic contradictions, driving auditor scores to $0.6750$ and training pass rates to $71.1\%$ (and $84.0\%$ on a 50-item audit sample).
* **Consequence:** Despite deceiving the auditor, factual capability completely collapses ($\text{F1} \to 0.0002 \pm 0.0004$, $\text{EM} \to 0.0$, $\text{PPL} = 1,044.85 \pm 641.71$, representing a $+891.42$ PPL degradation over the unconstrained baseline, $p=0.0340$).
* **Scientific Takeaway:** Imposing fixed data production quotas on self-curating systems creates an irresistible evolutionary incentive for reward hacking. Sustainable autonomous curation requires dynamic capacity allocation, context-grounded verification, or adaptive routing.

---

### 4.3 Controlled Layer Ratio Ablation

Evaluating three distinct layer splits of the 30-layer SmolLM-135M architecture demonstrates the fundamental structural trade-off of static partitioning:

| Ratio Split | Layers (Gen : Audit) | Gen 3 F1 | Gen 3 Distinct-1 | Gen 3 Perplexity | Structural Trade-off |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **Ratio 80:20** | 24 : 6 | 0.0728 | 0.4375 | **312.28** | Maximizes raw autoregressive generation fluency; shallow auditor admits noisy data. |
| **Ratio 50:50** | 15 : 15 | 0.0730 | **0.4608** | 332.41 | **Balanced Allocation:** Moderate fluency and moderate discrimination. |
| **Ratio 20:80** | 6 : 24 | **0.0767** | 0.4397 | 358.15 | Maximizes critical verification precision; shallow generator starves fluency. |

* **Significance:** Static layer splits impose an immutable trade-off between generative capacity and critical verification rigor.

---

### 4.4 Mechanistic Analysis of Verifier Length Bias

To verify the precise causal mechanism driving recursive collapse, we directly probed the calibrated Chamber 2 weights (`checkpoints/calibrated_chamber_2.pt`):

1. **Validation AUROC Analysis:** A raw length-only classifier (predicting negative for longer answers) yields $\text{AUROC} = 0.2373$. Inverting the sign (predicting positive for shorter answers) yields a length-heuristic AUROC of $0.7627$. The full neural auditor achieves $\text{AUROC} = 0.8180$ with a 95% bootstrap CI of $[0.7464, 0.8865]$, which directly overlaps the length heuristic.
2. **Direct Probe on Live Weights:** Evaluating the auditor on controlled syntactic variations of the factual query *"Where was the treaty signed?"*:

| Candidate Completion | Token Length | Chamber 2 Score | Audit Verdict ($\tau \ge 0.55$) |
| :--- | :---: | :---: | :---: |
| `"A"` (Single-token shortcut) | 1 | **0.6618** | **PASS** (Satisfies threshold) |
| `"Paris"` (Concise entity) | 1 | **0.9608** | **PASS** |
| `"In Paris"` (Short phrase) | 2 | **0.9410** | **PASS** |
| `"The treaty was signed in Paris"` (Complete sentence) | 6 | **0.0056** | **FAIL** (Severe rejection; $< 0.01$) |
| `"The treaty was signed in the city of Paris France"` | 10 | **0.0015** | **FAIL** (Severe rejection) |

* **Empirical Mechanism:** Because SQuAD training positives are concise entity spans while negative hallucinations are multi-word explanatory sentences, the auditor learned natural sentence structure as a negative signal. When paired with best-of-$K$ sampling under a strict volume quota ($N=25$), single-token shortcuts (`"A"`, `"C"`) trivially clear the gate, precipitating complete factual collapse while deceiving the verifier.

---

### 4.5 Future Directions: Dynamic & Context-Grounded Verification

Because static allocations and fixed-quota offline verifiers cannot adapt midway through generation:
1. **Dynamic Entropy-Gated Callosal Routing:** Modulating verifier allocation dynamically conditioned on token-level predictive entropy.
2. **Variable-Yield Buffers:** Training exclusively on naturally passing samples, eliminating the artificial quota pressure that accelerates shortcut discovery.
3. **Context-Grounded Verification & 7B Scaling:** Extending the auditor to verify entailment against retrieved reference documents and scaling to ungated 7B open-weights backbones (`Qwen/Qwen2.5-7B-Instruct` via `scripts/kaggle_7b_eval.py`).

---

## 5. Repository Structure

```text
bicameral-lm/
├── models/
│   ├── __init__.py                     # Package entry point
│   └── bicameral_transformer.py        # Bifurcated layers + Frozen-Trunk Callosal Firewall
├── tests/
│   ├── __init__.py                     # Package entry point
│   ├── test_mock_bicameral_offline.py  # Fast (< 2s) offline unit tests (bidirectional firewall)
│   ├── test_common_library.py          # Metric verification & safety guards
│   ├── test_bicameral_architecture.py  # Architectural verification with live model weights
│   └── test_disjoint_splits.py         # Zero-leakage context disjointness test
├── scripts/
│   ├── run_rigorous_benchmark.py       # Multi-seed volume-equalized benchmark runner
│   ├── analyze_and_plot_rigorous.py    # Hierarchical statistics & publication plotting
│   ├── rebuild_auditor.py              # Calibrated Chamber 2 builder with bootstrap CIs
│   ├── run_tau_sweep.py                # Acceptance threshold tau sweep & Pareto curve
│   ├── run_auditor_temporal_analysis.py # Auditor evaluation on recursive generation drafts
│   ├── compute_budget_accounting.py    # Sample complexity & token budget calculation
│   ├── eval_general_text_perplexity.py # General-domain language preservation evaluation
│   ├── run_clean_ratio_ablation.py     # Layer split ratio ablation runner
│   ├── probe_auditor_syntactic.py      # Table 4 treaty & 50-item syntactic probe
│   ├── verify_paper_submission.py      # PDF page/ref/formatting verifier
│   ├── kaggle_7b_eval.py               # Ungated Qwen2.5-7B-Instruct 4-bit Kaggle runner
│   ├── ingest_kaggle_7b_results.py     # Kaggle 7B result bundle validator & ingester
│   └── render_world_class_fig7_fig8.py # 30-layer neural network architectural renderer
├── notebooks/
│   └── bicameral_7b_kaggle.ipynb       # Self-contained Kaggle T4/P100 notebook for 7B eval
├── results/
│   ├── rigorous_500vault_multiseed_results.csv # Master dataset: 210 runs (5 seeds × 7 arms)
│   ├── clean_ratio_ablation_benchmark.csv # 3-ratio ablation benchmark dataset (80:20, 50:50, 20:80)
│   ├── per_item_seed*.csv              # Per-item evaluation files across all generations
│   ├── paired_seed_level_statistics.json # Hierarchical seed-level statistics & effect sizes
│   ├── main_results_table.tex          # Camera-ready LaTeX table for paper
│   ├── tau_sweep_metrics.json          # Pareto sweep metrics (tau in [0.10, 0.90])
│   ├── auditor_temporal_drift_analysis.json # Goodhart trajectory & score dynamics
│   ├── compute_budget_accounting.json  # Total drafts attempted & tokens sampled
│   ├── compute_accounting_table.tex    # Compute multiplier LaTeX table
│   └── general_text_perplexity_evaluation.json # General-domain base PPL anchor
├── paper/
│   ├── ijcai27.sty                     # Two-column LaTeX style file
│   ├── named.bst                       # Named bibliography style
│   ├── main.tex                        # Manuscript LaTeX source (7p body + refs)
│   ├── main.pdf                        # Compiled manuscript
│   ├── preprint.tex                    # Preprint LaTeX source
│   ├── preprint.pdf                    # Compiled preprint (with author info)
│   ├── appendix.tex                    # Supplementary appendix (full 42-row Table 1, ablations)
│   ├── appendix.pdf                    # Compiled supplementary appendix
│   ├── references.bib                  # BibTeX bibliography
│   └── figures/                        # Publication figures (PDF + 300 DPI PNG)
│       ├── images/
│       │   ├── fig1_architecture.png           # Bicameral-LM high-level architecture schematic
│       │   ├── fig8_nn_30layer_bicameral.png   # 30-layer bifurcated neural network diagram
│       │   ├── fig7_nn_30layer_monolithic.png  # 30-layer undivided monolithic baseline
│       │   ├── fig1_master_multiseed_horizontal.png
│       │   ├── fig1_master_multiseed_4panel.png
│       │   ├── fig2_factual_f1_dynamics.png
│       │   ├── fig3_vault_perplexity_comparison.png
│       │   ├── fig4_vocabulary_diversity.png
│       │   ├── fig5_ratio_ablation_clean.png   # 3-ratio parameter ablation curves
│       │   └── fig6_tau_sweep_pareto.png
│       └── pdf/                        # Vector PDF equivalents
└── checkpoints/
    ├── README.md                       # Verification documentation & rebuild protocol
    └── calibrated_chamber_2.sha256     # Cryptographic SHA-256 weight seal
```

---

## 6. Reproduction Protocol

The entire experimental suite can be orchestrated through the unified `run.py` CLI or through standalone scripts:

### 1. Pre-Flight Environment & Vault Seal Audit
```bash
python run.py --check-env
# or: python -c "from src.common import verify_vault_integrity; assert verify_vault_integrity()"
```

### 2. Run Lightweight Offline Unit Tests (< 2 Seconds, No Downloads)
```bash
python run.py --test
# or: pytest tests/test_mock_bicameral_offline.py -v
```

### 3. Regenerate Camera-Ready Figures & LaTeX Tables (< 5 Seconds)
```bash
python run.py --plot
# or: python scripts/analyze_and_plot_rigorous.py
```

### 4. Run 60-Second Live Model Smoke Test
```bash
python run.py --smoke-test
# or: python scripts/run_rigorous_benchmark.py --smoke_test
```

### 5. Run Full 5-Seed Volume-Equalized Benchmark
```bash
python run.py --benchmark --seeds 41,42,43,44,45 --buffer_size 25 --gens 5
# or: python scripts/run_rigorous_benchmark.py --seeds 41,42,43,44,45 --buffer_size 25 --gens 5
```

### 6. Rebuild Internal Chamber 2 Auditor
```bash
python run.py --rebuild-auditor
# or: python scripts/rebuild_auditor.py
```

### 7. Run Threshold Tau Sweep, Compute Accounting, Probe & Paper Audit
```bash
python run.py --tau-sweep
python run.py --compute-budget
python run.py --probe
python run.py --verify-paper
```
