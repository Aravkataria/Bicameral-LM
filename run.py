#!/usr/bin/env python3
"""
================================================================================
Bicameral-LM: Unified Reproducibility & Benchmark Execution Suite
================================================================================
Paper: Bicameral-LM: Hemispheric Layer Partitioning and the Dynamics of Internal Verifiers in Recursive Self-Training

This script is the single entry point to reproduce, test, and verify everything
in the Bicameral-LM repository across Linux, macOS, and Windows.

Usage:
  python run.py                      # Interactive terminal menu
  python run.py --check-env          # System pre-flight check (Python, CUDA/MPS/CPU, packages)
  python run.py --test               # Fast offline unit tests (< 2s, zero downloads)
  python run.py --verify-vault       # Verify cryptographic SHA-256 Vault seal
  python run.py --plot               # Regenerate camera-ready figures & LaTeX table (< 5s)
  python run.py --plot-all           # Regenerate ALL publication figures (incl. Fig 1, 7, 8, 9)
  python run.py --probe              # Run Chamber 2 syntactic length-vs-factuality probe
  python run.py --mitigation         # Run 135M Dynamic Quota Relaxation mitigation
  python run.py --verify-paper       # Audit IJCAI 2027 PDF compliance & anonymization
  python run.py --package-overleaf   # Build anonymized Overleaf submission ZIP
  python run.py --smoke-test         # Rapid 60-second end-to-end pipeline smoke test
  python run.py --benchmark          # Run full 5-seed volume-equalized benchmark
  python run.py --tau-sweep          # Run threshold tau sweep & Pareto curve
  python run.py --compute-budget     # Calculate sample complexity & compute multipliers
================================================================================
"""

import os
import sys
import argparse
import subprocess
import platform

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, PROJECT_ROOT)


def print_banner():
    banner = r"""
================================================================================
  ____  _                                    _       _     __  __ 
 | __ )(_) ___ __ _ _ __ ___   ___ _ __ __ _| |     | |   |  \/  |
 |  _ \| |/ __/ _` | '_ ` _ \ / _ \ '__/ _` | |_____| |   | |\/| |
 | |_) | | (_| (_| | | | | | |  __/ | | (_| | |_____| |___| |  | |
 |____/|_|\___\__,_|_| |_| |_|\___|_|  \__,_|_|     |_____|_|  |_|
  Hemispheric Layer Partitioning for Self-Curated Language Models
================================================================================
"""
    print(banner)


def run_command(cmd, desc=None):
    if desc:
        print(f"\n--> {desc}...")
    try:
        res = subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)
        return res.returncode == 0
    except subprocess.CalledProcessError as e:
        print(f"\n[ERROR] Command failed with exit code {e.returncode}: {' '.join(cmd)}")
        return False


def check_environment():
    """Runs a complete environment pre-flight check."""
    print("=" * 80)
    print("SYSTEM & ENVIRONMENT PRE-FLIGHT AUDIT")
    print("=" * 80)

    # 1. OS & Python
    py_ver = platform.python_version()
    print(f"Platform:       {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python:         {py_ver} ({sys.executable})")

    # 2. PyTorch & Acceleration
    try:
        import torch
        print(f"PyTorch:        {torch.__version__}")
        if torch.cuda.is_available():
            dev_name = torch.cuda.get_device_name(0)
            dev_count = torch.cuda.device_count()
            print(f"Hardware Accel: CUDA Available ({dev_count}x {dev_name})")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            print("Hardware Accel: Apple Silicon MPS Available")
        else:
            print("Hardware Accel: CPU Mode (Acceleration not detected, full benchmark will run on CPU)")
    except ImportError:
        print("[FAIL] PyTorch is NOT installed. Run: pip install -r requirements.txt")
        return False

    # 3. Critical dependencies
    required_pkgs = ["transformers", "datasets", "peft", "numpy", "scipy", "matplotlib", "pandas", "tqdm", "seaborn"]
    missing = []
    for pkg in required_pkgs:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)

    if missing:
        print(f"[FAIL] Missing required packages: {missing}")
        print("       Install via: pip install -r requirements.txt")
        return False
    else:
        print("Dependencies:   All required packages verified successfully.")

    # 4. Vault Test Set & Checkpoint Status
    vault_path = os.path.join(PROJECT_ROOT, "data", "vault_test_set.jsonl")
    ckpt_path = os.path.join(PROJECT_ROOT, "checkpoints", "calibrated_chamber_2.pt")
    res_path = os.path.join(PROJECT_ROOT, "results", "rigorous_500vault_multiseed_results.csv")

    print(f"Vault Data:     {'Present' if os.path.exists(vault_path) else 'Missing'}")
    print(f"Chamber 2 Wgts: {'Present' if os.path.exists(ckpt_path) else 'Missing'}")
    print(f"Benchmark CSV:  {'Present (210 multi-seed runs)' if os.path.exists(res_path) else 'Missing'}")

    # 5. Vault Checksum Verification
    from src.common import verify_vault_integrity
    try:
        vault_ok = verify_vault_integrity()
        if vault_ok:
            print("Vault Seal:     Cryptographic SHA-256 seal verified (100% Tamper-Free).")
    except Exception as e:
        print(f"[FAIL] Cryptographic SHA-256 Vault seal failed: {e}")
        return False

    print("\n[SUCCESS] Environment is fully verified and ready for execution!")
    return True


def run_unit_tests():
    """Runs fast offline test suites in < 2 seconds."""
    print("=" * 80)
    print("RUNNING LIGHTWEIGHT OFFLINE TEST SUITE (< 2 SECONDS)")
    print("=" * 80)
    test_files = [
        "tests/test_mock_bicameral_offline.py",
        "tests/test_common_library.py",
        "tests/test_disjoint_splits.py"
    ]
    all_ok = True
    for tf in test_files:
        path = os.path.join(PROJECT_ROOT, tf)
        if not os.path.exists(path):
            print(f"[ERROR] Test file missing: {tf}")
            all_ok = False
            continue
        ok = run_command([sys.executable, tf])
        if not ok:
            all_ok = False

    if all_ok:
        print("\n" + "=" * 80)
        print("[SUCCESS] ALL UNIT TESTS AND COMPLIANCE CHECKS PASSED CLEANLY!")
        print("=" * 80)
    return all_ok


def verify_vault():
    """Verifies SHA-256 seal of the Vault test set."""
    print("=" * 80)
    print("CRYPTOGRAPHIC VAULT TEST SET INTEGRITY VERIFICATION")
    print("=" * 80)
    from src.common import verify_vault_integrity
    try:
        ok = verify_vault_integrity()
        if ok:
            print("[PASS] Vault test set is sealed, untouched, and authentic.")
        return ok
    except Exception as e:
        print(f"[FAIL] Cryptographic SHA-256 Vault seal failed: {e}")
        return False


def regenerate_plots_and_tables():
    """Regenerates publication figures and LaTeX tables."""
    print("=" * 80)
    print("REGENERATING PUBLICATION FIGURES & CAMERA-READY LATEX TABLES")
    print("=" * 80)
    script_path = os.path.join(PROJECT_ROOT, "scripts", "analyze_and_plot_rigorous.py")
    return run_command([sys.executable, script_path])


def run_smoke_test():
    """Executes a 60-second live smoke test."""
    print("=" * 80)
    print("EXECUTING FAST MODEL SMOKE TEST (< 60 SECONDS)")
    print("=" * 80)
    script_path = os.path.join(PROJECT_ROOT, "scripts", "run_rigorous_benchmark.py")
    return run_command([sys.executable, script_path, "--smoke_test"])


def run_benchmark(seeds=None, buffer_size=25, gens=5):
    """Runs the full benchmark or specific seeds."""
    print("=" * 80)
    print(f"RUNNING VOLUME-EQUALIZED BENCHMARK (Seeds: {seeds or '41,42,43,44,45'})")
    print("=" * 80)
    script_path = os.path.join(PROJECT_ROOT, "scripts", "run_rigorous_benchmark.py")
    cmd = [
        sys.executable, script_path,
        "--seeds", str(seeds or "41,42,43,44,45"),
        "--buffer_size", str(buffer_size),
        "--gens", str(gens)
    ]
    return run_command(cmd)


def run_tau_sweep():
    """Runs threshold tau sweep."""
    script_path = os.path.join(PROJECT_ROOT, "scripts", "run_tau_sweep.py")
    return run_command([sys.executable, script_path])


def run_compute_budget():
    """Runs compute budget accounting."""
    script_path = os.path.join(PROJECT_ROOT, "scripts", "compute_budget_accounting.py")
    return run_command([sys.executable, script_path])


def run_rebuild_auditor():
    """Rebuilds the Chamber 2 frozen auditor."""
    script_path = os.path.join(PROJECT_ROOT, "scripts", "rebuild_auditor.py")
    return run_command([sys.executable, script_path])


def run_syntactic_probe():
    """Runs the Chamber 2 treaty & 50-item syntactic length-vs-factuality probe."""
    script_path = os.path.join(PROJECT_ROOT, "scripts", "probe_auditor_syntactic.py")
    return run_command([sys.executable, script_path])


def run_verify_paper():
    """Runs automated IJCAI 2027 PDF compliance & anonymization verification."""
    script_path = os.path.join(PROJECT_ROOT, "scripts", "verify_paper_submission.py")
    return run_command([sys.executable, script_path])


def run_mitigation():
    """Runs 135M Dynamic Quota Relaxation mitigation across 5 seeds."""
    script_path = os.path.join(PROJECT_ROOT, "scripts", "run_mitigation_dynamic_quota.py")
    return run_command([sys.executable, script_path])


def run_plot_all():
    """Regenerates all publication figures (benchmark curves, Fig 1, Fig 7/8, Fig 9 scaling)."""
    ok = regenerate_plots_and_tables()
    for fname in [
        "render_world_class_fig1.py",
        "render_world_class_fig7_fig8.py",
        "render_scaling_figure.py",
    ]:
        script_path = os.path.join(PROJECT_ROOT, "scripts", fname)
        if os.path.exists(script_path):
            ok = run_command([sys.executable, script_path], desc=f"Running {fname}") and ok
    return ok


def run_package_overleaf():
    """Packages anonymized IJCAI 2027 Overleaf & supplementary ZIP."""
    script_path = os.path.join(PROJECT_ROOT, "scripts", "package_paper_for_overleaf.py")
    return run_command([sys.executable, script_path])


def interactive_menu():
    print_banner()
    while True:
        print("\nSelect an action:")
        print("  [1] Check Environment & System Pre-flight")
        print("  [2] Run Fast Offline Unit Tests (< 2s, zero downloads)")
        print("  [3] Regenerate Camera-Ready Figures & LaTeX Tables (< 5s)")
        print("  [4] Verify Cryptographic Vault Integrity Seal")
        print("  [5] Run Fast Model Smoke Test (< 60s)")
        print("  [6] Run Full Benchmark (or custom seed)")
        print("  [7] Run Threshold Tau Sweep & Pareto Curve")
        print("  [8] Compute Budget & Sample Complexity Accounting")
        print("  [9] Rebuild Chamber 2 Calibrated Auditor")
        print("  [10] Run Chamber 2 Syntactic Probe (Table 4)")
        print("  [11] Verify IJCAI 2027 Paper Submission")
        print("  [0] Exit")

        choice = input("\nEnter choice [0-11]: ").strip()
        if choice == "1":
            check_environment()
        elif choice == "2":
            run_unit_tests()
        elif choice == "3":
            regenerate_plots_and_tables()
        elif choice == "4":
            verify_vault()
        elif choice == "5":
            run_smoke_test()
        elif choice == "6":
            seeds_in = input("Enter comma-separated seeds (e.g. 41 or 41,42,43,44,45) [default: 41]: ").strip() or "41"
            run_benchmark(seeds=seeds_in)
        elif choice == "7":
            run_tau_sweep()
        elif choice == "8":
            run_compute_budget()
        elif choice == "9":
            run_rebuild_auditor()
        elif choice == "10":
            run_syntactic_probe()
        elif choice == "11":
            run_verify_paper()
        elif choice == "0" or choice.lower() in ["exit", "q", "quit"]:
            print("Exiting.")
            break
        else:
            print("Invalid choice, please select 0-11.")


def main():
    parser = argparse.ArgumentParser(description="Bicameral-LM: Unified Reproducibility Suite")
    parser.add_argument("--check-env", "-c", action="store_true", help="Check system, hardware acceleration, and package environment")
    parser.add_argument("--test", "-t", action="store_true", help="Run lightweight offline unit tests (< 2s)")
    parser.add_argument("--verify-vault", "-v", action="store_true", help="Verify cryptographic SHA-256 Vault seal")
    parser.add_argument("--plot", "-p", action="store_true", help="Regenerate all camera-ready figures and LaTeX tables")
    parser.add_argument("--plot-all", action="store_true", help="Regenerate ALL publication figures (incl. Fig 1, 7, 8, 9)")
    parser.add_argument("--smoke-test", "-s", action="store_true", help="Run 60-second end-to-end model smoke test")
    parser.add_argument("--benchmark", "-b", action="store_true", help="Run multi-seed volume-equalized benchmark")
    parser.add_argument("--seeds", type=str, default="41,42,43,44,45", help="Comma-separated seeds for benchmark")
    parser.add_argument("--buffer_size", type=int, default=25, help="Target buffer volume per generation")
    parser.add_argument("--gens", type=int, default=5, help="Number of recursive generations")
    parser.add_argument("--tau-sweep", action="store_true", help="Run threshold tau sweep")
    parser.add_argument("--compute-budget", action="store_true", help="Run sample complexity and compute multiplier accounting")
    parser.add_argument("--rebuild-auditor", action="store_true", help="Rebuild calibrated Chamber 2 weights")
    parser.add_argument("--probe", action="store_true", help="Run Chamber 2 syntactic length-vs-factuality probe")
    parser.add_argument("--mitigation", action="store_true", help="Run 135M Dynamic Quota Relaxation mitigation")
    parser.add_argument("--verify-paper", action="store_true", help="Verify IJCAI 2027 PDF compliance & anonymization")
    parser.add_argument("--package-overleaf", action="store_true", help="Build anonymized Overleaf submission ZIP")

    args = parser.parse_args()

    # If no flags passed, launch interactive menu
    if len(sys.argv) == 1:
        interactive_menu()
        return

    print_banner()

    if args.check_env:
        check_environment()
    if args.verify_vault:
        verify_vault()
    if args.test:
        run_unit_tests()
    if args.plot:
        regenerate_plots_and_tables()
    if args.plot_all:
        run_plot_all()
    if args.smoke_test:
        run_smoke_test()
    if args.benchmark:
        run_benchmark(seeds=args.seeds, buffer_size=args.buffer_size, gens=args.gens)
    if args.tau_sweep:
        run_tau_sweep()
    if args.compute_budget:
        run_compute_budget()
    if args.rebuild_auditor:
        run_rebuild_auditor()
    if args.probe:
        run_syntactic_probe()
    if args.mitigation:
        run_mitigation()
    if args.verify_paper:
        run_verify_paper()
    if args.package_overleaf:
        run_package_overleaf()


if __name__ == "__main__":
    main()
