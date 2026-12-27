"""Package IJCAI 2027 manuscript and appendix into separate self-contained Overleaf ZIPs."""

import argparse
import os
import re
import zipfile


def _extract_referenced_figures(tex_path: str) -> set[str]:
    with open(tex_path, "r", encoding="utf-8") as f:
        text = f.read()
    figs: set[str] = set()
    for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
        figs.add(m.group(1).strip())
    return figs


def _collect_figure_files(paper_dir: str, referenced_names: set[str] | None = None) -> list[tuple[str, str]]:
    fig_dir = os.path.join(paper_dir, "figures")
    image_files: list[tuple[str, str]] = []
    if not os.path.isdir(fig_dir):
        return image_files
    ref_stems = {os.path.splitext(os.path.basename(n))[0] for n in referenced_names} if referenced_names else None
    for root, _, files in os.walk(fig_dir):
        for fname in sorted(files):
            if fname.endswith((".png", ".pdf", ".jpg", ".eps")):
                stem = os.path.splitext(fname)[0]
                if ref_stems is not None and stem not in ref_stems:
                    continue
                full_p = os.path.join(root, fname)
                rel_p = os.path.relpath(full_p, paper_dir).replace("\\", "/")
                image_files.append((full_p, rel_p))
    return image_files


def package_main_overleaf(output_path: str | None = None) -> str:
    """Create a self-contained Overleaf ZIP for the main IJCAI 2027 paper."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    paper_dir = os.path.join(base_dir, "paper")
    dist_dir = os.path.join(base_dir, "dist")
    os.makedirs(dist_dir, exist_ok=True)
    if output_path is None:
        output_path = os.path.join(dist_dir, "bicameral_ijcai27_main_overleaf.zip")
    else:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    main_tex = os.path.join(paper_dir, "main.tex")
    required_files = [
        ("main.tex", main_tex),
        ("ijcai27.sty", os.path.join(paper_dir, "ijcai27.sty")),
        ("named.bst", os.path.join(paper_dir, "named.bst")),
        ("references.bib", os.path.join(paper_dir, "references.bib")),
    ]
    for _, full_p in required_files:
        if not os.path.exists(full_p):
            raise FileNotFoundError(f"Missing required manuscript file: {full_p}")

    refs = _extract_referenced_figures(main_tex)
    image_files = _collect_figure_files(paper_dir, referenced_names=refs)

    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
        added: set[str] = set()
        for arc_name, full_p in required_files:
            zf.write(full_p, arc_name)
            added.add(arc_name)
        for full_p, rel_p in image_files:
            if rel_p not in added:
                zf.write(full_p, rel_p)
                added.add(rel_p)

    print(f"[OK] Built Main Paper Overleaf ZIP: {output_path} ({os.path.getsize(output_path)} bytes, {len(added)} entries)")
    return output_path


def package_appendix_overleaf(output_path: str | None = None) -> str:
    """Create a self-contained Overleaf ZIP for the Supplementary Appendix + key anonymized resources."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    paper_dir = os.path.join(base_dir, "paper")
    dist_dir = os.path.join(base_dir, "dist")
    os.makedirs(dist_dir, exist_ok=True)
    if output_path is None:
        output_path = os.path.join(dist_dir, "bicameral_ijcai27_appendix_overleaf.zip")
    else:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    app_tex = os.path.join(paper_dir, "appendix.tex")
    required_files = [
        ("appendix.tex", app_tex),
        ("ijcai27.sty", os.path.join(paper_dir, "ijcai27.sty")),
        ("named.bst", os.path.join(paper_dir, "named.bst")),
    ]
    for _, full_p in required_files:
        if not os.path.exists(full_p):
            raise FileNotFoundError(f"Missing required appendix file: {full_p}")

    refs = _extract_referenced_figures(app_tex)
    image_files = _collect_figure_files(paper_dir, referenced_names=refs)

    resource_rel_paths = [
        "models/bicameral_transformer.py",
        "scripts/run_rigorous_benchmark.py",
        "scripts/kaggle_7b_eval.py",
        "scripts/compute_scaling_law_and_ncrit.py",
        "scripts/run_mitigation_dynamic_quota.py",
        "scripts/kaggle_generalization_ablation.py",
        "scripts/kaggle_cross_family_boundary.py",
        "scripts/kaggle_no_firewall_ablation.py",
        "scripts/kaggle_clean_gsm8k.py",
        "scripts/kaggle_chamber2_correctness_eval.py",
        "scripts/kaggle_length_matched_and_probe.py",
        "scripts/kaggle_no_firewall_above_ncrit.py",
        "scripts/kaggle_larger_buffer_check.py",
        "scripts/kaggle_length_matched_recursive.py",
        "scripts/kaggle_length_matched_recursive_fast.py",
        "scripts/exp_external_verifier.py",
        "scripts/exp_lsplit_sweep.py",
        "scripts/exp_tau_sweep_7b_lm.py",
        "scripts/exp_gsm8k_full_7b.py",
        "scripts/kaggle_master_batch2.py",
        "scripts/exp_gold_plus_bicameral_sweep.py",
        "scripts/exp_gold_bicam_ablations_A.py",
        "scripts/run_final_gpu_A.py",
        "scripts/run_final_gpu_B.py",
        "scripts/plot_reviewer_ablations.py",
        "results/rigorous_500vault_multiseed_results.csv",
        "results/paired_seed_level_statistics.json",
        "results/auditor_calibration_metrics.json",
        "results/syntactic_probe_metrics.json",
        "results/compute_budget_accounting.json",
        "results/mitigation_dynamic_quota_135m.csv",
        "results/general_text_perplexity_evaluation.json",
        "results/auditor_temporal_drift_analysis.json",
        "results/clean_ratio_ablation_benchmark.csv",
        "results_hybrid/results_qwen2_5_0_5b_instruct/rigorous_500vault_multiseed_results_7b.csv",
        "results_hybrid/results_qwen2_5_0_5b_instruct/auditor_calibration_metrics_7b.json",
        "results_1_5b/rigorous_500vault_multiseed_results_7b.csv",
        "results_1_5b/auditor_calibration_metrics_7b.json",
        "results_hybrid/results_qwen2_5_3b_instruct/rigorous_500vault_multiseed_results_7b.csv",
        "results_hybrid/results_qwen2_5_3b_instruct/auditor_calibration_metrics_7b.json",
        "results_7b/rigorous_500vault_multiseed_results_7b.csv",
        "results_7b/auditor_calibration_metrics_7b.json",
        "results_hybrid/stage1_probes/stage1_binary_search_results.json",
        "results_gen/gsm8k_generalization_results.csv",
        "results_gen/gsm8k_auditor_calibration.json",
        "results_gen/unfrozen_auditor_squad_results.csv",
        "results_gen/cross_family_boundary_results.csv",
        "results_gen/cross_family_calibration.json",
        "results_gen/no_firewall_squad_results.csv",
        "results_gen/clean_gsm8k_results_05b.csv",
        "results_gen/clean_gsm8k_calib_05b.json",
        "results_gen/clean_gsm8k_results_7b.csv",
        "results_gen/clean_gsm8k_calib_7b.json",
        "results_gen/chamber2_correctness_summary.csv",
        "results_gen/chamber2_correctness_per_item.csv",
        "results_gen/length_matched_and_probe_summary.json",
        "results_gen/length_matched_and_probe_results.csv",
        "results_gen/no_firewall_above_ncrit_results.csv",
        "results_gen/larger_buffer_N100_05b.csv",
        "results_gen/length_matched_recursive_05b.csv",
        "results_gen/length_matched_recursive_05b_summary.json",
        "results_gen/length_matched_recursive_7b.csv",
        "results_gen/length_matched_recursive_7b_summary.json",
        "results_gen/external_verifier_7b.csv",
        "results_gen/lm_recursive_7b_tau_sweep.csv",
        "results_gen/lm_recursive_7b_tau_sweep_summary.json",
        "results_gen/clean_gsm8k_extra_7b.csv",
        "results_gen/oracle7b_seed41.csv",
        "results_gen/lsplit_sweep_05b.csv",
        "results_gen/larger_buffer_N100_7b.csv",
        "results_gen/qwen7b_extra_seeds_s44_45.csv",
        "results_gen/xsum_7b_results.csv",
        "results_gen/gold_plus_bicameral_0.5b_squad.csv",
        "results_gen/gold_plus_bicameral_0.5b_squad_calib.json",
        "results_gen/gold_plus_bicameral_0.5b_gsm8k.csv",
        "results_gen/gold_plus_bicameral_0.5b_gsm8k_calib.json",
        "results_gen/gold_plus_bicameral_7b_squad.csv",
        "results_gen/gold_plus_bicameral_7b_squad_calib.json",
        "results_gen/gold_plus_bicameral_7b_gsm8k.csv",
        "results_gen/gold_plus_bicameral_7b_gsm8k_calib.json",
        "results_gen/gold_plus_bicameral_7b_xsum.csv",
        "results_gen/gold_plus_bicameral_7b_xsum_calib.json",
        "results_gen/gold_ratio_7b_squad.csv",
        "results_gen/gold_ratio_7b_squad_calib.json",
        "results_gen/gold_lm_7b_squad.csv",
        "results_gen/gold_lm_7b_squad_calib.json",
        "results_gen/no_firewall_7b_squad.csv",
        "results_gen/auditor_refresh_7b_squad.csv",
        "results_gen/long_horizon_05b_G15.csv",
        "results_gen/llama3b_lm_recursive.csv",
        "results_gen/llama3b_probe_summary.json",
        "results_gen/smollm2_17b_full.csv",
    ]

    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
        added: set[str] = set()
        for arc_name, full_p in required_files:
            zf.write(full_p, arc_name)
            added.add(arc_name)
        for full_p, rel_p in image_files:
            if rel_p not in added:
                zf.write(full_p, rel_p)
                added.add(rel_p)
        for rel_p in resource_rel_paths:
            full_p = os.path.join(base_dir, rel_p)
            if os.path.exists(full_p):
                arc_name = f"supplementary_resources/{rel_p}"
                zf.write(full_p, arc_name)
                added.add(arc_name)

    print(f"[OK] Built Appendix Overleaf ZIP: {output_path} ({os.path.getsize(output_path)} bytes, {len(added)} entries)")
    return output_path


def package_overleaf(output_path: str | None = None) -> str:
    """Legacy combined Overleaf ZIP builder (kept for compatibility & tests)."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    paper_dir = os.path.join(base_dir, "paper")
    if output_path is None:
        dist_dir = os.path.join(base_dir, "dist")
        os.makedirs(dist_dir, exist_ok=True)
        output_path = os.path.join(dist_dir, "bicameral_ijcai27_overleaf.zip")
    else:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    required_files = [
        ("main.tex", os.path.join(paper_dir, "main.tex")),
        ("ijcai27.sty", os.path.join(paper_dir, "ijcai27.sty")),
        ("named.bst", os.path.join(paper_dir, "named.bst")),
        ("references.bib", os.path.join(paper_dir, "references.bib")),
    ]
    optional_files = [
        ("appendix.tex", os.path.join(paper_dir, "appendix.tex")),
    ]

    for _, full_p in required_files:
        if not os.path.exists(full_p):
            raise FileNotFoundError(f"Missing required manuscript file: {full_p}")

    image_files = _collect_figure_files(paper_dir, referenced_names=None)

    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
        added_paths: set[str] = set()
        for arc_name, full_p in required_files:
            zf.write(full_p, arc_name)
            added_paths.add(arc_name)
        for arc_name, full_p in optional_files:
            if os.path.exists(full_p):
                zf.write(full_p, arc_name)
                added_paths.add(arc_name)
        for full_p, rel_p in image_files:
            if rel_p not in added_paths:
                zf.write(full_p, rel_p)
                added_paths.add(rel_p)

    print(
        f"[OK] Built IJCAI 2027 Overleaf ZIP: {output_path} "
        f"({os.path.getsize(output_path)} bytes, {len(added_paths)} entries)"
    )
    return output_path


_SUPPLEMENTARY_README = """# Supplementary Material (Anonymous IJCAI 2027 Submission)

This archive contains the compiled Supplementary Appendix, LaTeX source, core implementation, unit tests, and raw CSV/JSON experimental logs for **Bicameral-LM: Hemispheric Layer Partitioning and the Dynamics of Internal Verifiers in Recursive Self-Training**.

## Contents
- `appendix.pdf` — Compiled 5-page single-column Supplementary Appendix (Tables 1-5, Ratio Ablation Disclosure, Qwen2.5 0.5B-7B protocol, SHA-256 split hashes).
- `appendix.tex`, `ijcai27.sty`, `named.bst`, `figures/` — Reproducible LaTeX source for the appendix.
- `requirements.txt` — Python package dependencies.
- `code/models/bicameral_transformer.py` — Full-depth generator + frozen lower trunk + `CorpusCallosumFirewall` (`detach`) + Chamber 2 auditor.
- `code/scripts/` — Benchmark, 0.5B-7B QLoRA evaluation, dynamic quota relaxation, scaling-law fitting (`compute_scaling_law_and_ncrit.py`), and Appendix F-I ablation/plotting scripts (`kaggle_generalization_ablation.py`, `kaggle_cross_family_boundary.py`, `kaggle_no_firewall_ablation.py`, `plot_reviewer_ablations.py`).
- `code/tests/` — Automated architectural, gradient-isolation, and split-disjointness unit tests (`pytest`).
- `results/` & `results_gen/` — Raw multi-seed CSV/JSON logs for 135M (210 evaluations), quota relaxation, syntactic probe, auditor calibration, Qwen2.5 (0.5B-7B), GSM8K generalization, unfrozen 0.5B re-calibration, cross-family boundary checks, and no-firewall ablations.
- **AI-Usage Disclosure:** Code/plotting scripts were developed and debugged with assistance from Gemini Hydrogen and Neon, reviewed by the authors, and verified against unit tests and raw CSV/JSON logs.

## Quick Verification
```bash
pip install -r requirements.txt
pytest code/tests/ -v
python code/scripts/compute_scaling_law_and_ncrit.py
```
"""


def _assert_double_blind_zip(zip_path: str) -> None:
    """Verify no author names, local user paths, or GitHub handles appear in any text entry."""
    leak_pat = re.compile(
        r"arav|kataria|lenovo|c:\\\\users|c:/users|/users/|github\.com|reviewer\s+[ab]\d",
        re.IGNORECASE,
    )
    leaks: list[tuple[str, str]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in zf.namelist():
            if name.endswith((".tex", ".py", ".md", ".txt", ".csv", ".json", ".bib", ".sty")):
                data = zf.read(name).decode("utf-8", errors="ignore")
                for m in leak_pat.finditer(data):
                    leaks.append((name, m.group(0)))
    if leaks:
        raise ValueError(f"Double-blind anonymization check failed: {leaks[:5]}")


def package_supplementary_zip(output_path: str | None = None) -> str:
    """Create a double-blind IJCAI 2027 supplementary.zip with appendix.pdf, code, tests, and raw logs."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    paper_dir = os.path.join(base_dir, "paper")
    dist_dir = os.path.join(base_dir, "dist")
    os.makedirs(dist_dir, exist_ok=True)
    if output_path is None:
        output_path = os.path.join(dist_dir, "supplementary.zip")
    else:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    app_tex = os.path.join(paper_dir, "appendix.tex")
    app_pdf = os.path.join(paper_dir, "appendix.pdf")
    required_files = [
        ("appendix.pdf", app_pdf),
        ("appendix.tex", app_tex),
        ("ijcai27.sty", os.path.join(paper_dir, "ijcai27.sty")),
        ("named.bst", os.path.join(paper_dir, "named.bst")),
    ]
    for _, full_p in required_files:
        if not os.path.exists(full_p):
            raise FileNotFoundError(f"Missing required supplementary file: {full_p}")

    refs = _extract_referenced_figures(app_tex)
    image_files = _collect_figure_files(paper_dir, referenced_names=refs)

    code_rel_paths = [
        "models/bicameral_transformer.py",
        "scripts/run_rigorous_benchmark.py",
        "scripts/kaggle_7b_eval.py",
        "scripts/compute_scaling_law_and_ncrit.py",
        "scripts/run_mitigation_dynamic_quota.py",
        "scripts/kaggle_generalization_ablation.py",
        "scripts/kaggle_cross_family_boundary.py",
        "scripts/kaggle_no_firewall_ablation.py",
        "scripts/kaggle_clean_gsm8k.py",
        "scripts/kaggle_chamber2_correctness_eval.py",
        "scripts/kaggle_length_matched_and_probe.py",
        "scripts/kaggle_no_firewall_above_ncrit.py",
        "scripts/kaggle_larger_buffer_check.py",
        "scripts/kaggle_length_matched_recursive.py",
        "scripts/kaggle_length_matched_recursive_fast.py",
        "scripts/exp_external_verifier.py",
        "scripts/exp_lsplit_sweep.py",
        "scripts/exp_tau_sweep_7b_lm.py",
        "scripts/exp_gsm8k_full_7b.py",
        "scripts/kaggle_master_batch2.py",
        "scripts/exp_gold_plus_bicameral_sweep.py",
        "scripts/exp_gold_bicam_ablations_A.py",
        "scripts/run_final_gpu_A.py",
        "scripts/run_final_gpu_B.py",
        "scripts/plot_reviewer_ablations.py",
        "tests/__init__.py",
        "tests/test_bicameral_architecture.py",
        "tests/test_common_library.py",
        "tests/test_disjoint_splits.py",
        "tests/test_mock_bicameral_offline.py",
    ]
    result_rel_paths = [
        "results/rigorous_500vault_multiseed_results.csv",
        "results/paired_seed_level_statistics.json",
        "results/auditor_calibration_metrics.json",
        "results/syntactic_probe_metrics.json",
        "results/compute_budget_accounting.json",
        "results/mitigation_dynamic_quota_135m.csv",
        "results/general_text_perplexity_evaluation.json",
        "results/auditor_temporal_drift_analysis.json",
        "results/clean_ratio_ablation_benchmark.csv",
        "results_hybrid/results_qwen2_5_0_5b_instruct/rigorous_500vault_multiseed_results_7b.csv",
        "results_hybrid/results_qwen2_5_0_5b_instruct/auditor_calibration_metrics_7b.json",
        "results_1_5b/rigorous_500vault_multiseed_results_7b.csv",
        "results_1_5b/auditor_calibration_metrics_7b.json",
        "results_hybrid/results_qwen2_5_3b_instruct/rigorous_500vault_multiseed_results_7b.csv",
        "results_hybrid/results_qwen2_5_3b_instruct/auditor_calibration_metrics_7b.json",
        "results_7b/rigorous_500vault_multiseed_results_7b.csv",
        "results_7b/auditor_calibration_metrics_7b.json",
        "results_hybrid/stage1_probes/stage1_binary_search_results.json",
        "results_gen/gsm8k_generalization_results.csv",
        "results_gen/gsm8k_auditor_calibration.json",
        "results_gen/unfrozen_auditor_squad_results.csv",
        "results_gen/cross_family_boundary_results.csv",
        "results_gen/cross_family_calibration.json",
        "results_gen/no_firewall_squad_results.csv",
        "results_gen/clean_gsm8k_results_05b.csv",
        "results_gen/clean_gsm8k_calib_05b.json",
        "results_gen/clean_gsm8k_results_7b.csv",
        "results_gen/clean_gsm8k_calib_7b.json",
        "results_gen/chamber2_correctness_summary.csv",
        "results_gen/chamber2_correctness_per_item.csv",
        "results_gen/length_matched_and_probe_summary.json",
        "results_gen/length_matched_and_probe_results.csv",
        "results_gen/no_firewall_above_ncrit_results.csv",
        "results_gen/larger_buffer_N100_05b.csv",
        "results_gen/length_matched_recursive_05b.csv",
        "results_gen/length_matched_recursive_05b_summary.json",
        "results_gen/length_matched_recursive_7b.csv",
        "results_gen/length_matched_recursive_7b_summary.json",
        "results_gen/external_verifier_7b.csv",
        "results_gen/lm_recursive_7b_tau_sweep.csv",
        "results_gen/lm_recursive_7b_tau_sweep_summary.json",
        "results_gen/clean_gsm8k_extra_7b.csv",
        "results_gen/oracle7b_seed41.csv",
        "results_gen/lsplit_sweep_05b.csv",
        "results_gen/larger_buffer_N100_7b.csv",
        "results_gen/qwen7b_extra_seeds_s44_45.csv",
        "results_gen/xsum_7b_results.csv",
        "results_gen/gold_plus_bicameral_0.5b_squad.csv",
        "results_gen/gold_plus_bicameral_0.5b_squad_calib.json",
        "results_gen/gold_plus_bicameral_0.5b_gsm8k.csv",
        "results_gen/gold_plus_bicameral_0.5b_gsm8k_calib.json",
        "results_gen/gold_plus_bicameral_7b_squad.csv",
        "results_gen/gold_plus_bicameral_7b_squad_calib.json",
        "results_gen/gold_plus_bicameral_7b_gsm8k.csv",
        "results_gen/gold_plus_bicameral_7b_gsm8k_calib.json",
        "results_gen/gold_plus_bicameral_7b_xsum.csv",
        "results_gen/gold_plus_bicameral_7b_xsum_calib.json",
        "results_gen/gold_ratio_7b_squad.csv",
        "results_gen/gold_ratio_7b_squad_calib.json",
        "results_gen/gold_lm_7b_squad.csv",
        "results_gen/gold_lm_7b_squad_calib.json",
        "results_gen/no_firewall_7b_squad.csv",
        "results_gen/auditor_refresh_7b_squad.csv",
        "results_gen/long_horizon_05b_G15.csv",
        "results_gen/llama3b_lm_recursive.csv",
        "results_gen/llama3b_probe_summary.json",
        "results_gen/smollm2_17b_full.csv",
    ]

    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
        added: set[str] = set()
        zf.writestr("README.md", _SUPPLEMENTARY_README)
        added.add("README.md")

        req_txt = os.path.join(base_dir, "requirements.txt")
        if os.path.exists(req_txt):
            zf.write(req_txt, "requirements.txt")
            added.add("requirements.txt")

        for arc_name, full_p in required_files:
            zf.write(full_p, arc_name)
            added.add(arc_name)
        for full_p, rel_p in image_files:
            if rel_p not in added:
                zf.write(full_p, rel_p)
                added.add(rel_p)
        for rel_p in code_rel_paths:
            full_p = os.path.join(base_dir, rel_p)
            if os.path.exists(full_p):
                arc_name = f"code/{rel_p}"
                zf.write(full_p, arc_name)
                added.add(arc_name)
        for rel_p in result_rel_paths:
            full_p = os.path.join(base_dir, rel_p)
            if os.path.exists(full_p):
                arc_name = rel_p
                zf.write(full_p, arc_name)
                added.add(arc_name)

    _assert_double_blind_zip(output_path)
    print(f"[OK] Built Double-Blind Supplementary ZIP: {output_path} ({os.path.getsize(output_path)} bytes, {len(added)} entries)")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Package IJCAI 2027 LaTeX source for Overleaf.")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional single combined output ZIP path.",
    )
    args = parser.parse_args()
    if args.output is not None:
        package_overleaf(output_path=args.output)
    else:
        package_main_overleaf()
        package_appendix_overleaf()
        package_supplementary_zip()
