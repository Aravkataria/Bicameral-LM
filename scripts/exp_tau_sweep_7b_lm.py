"""
================================================================================
Bicameral-LM Tier 1 #1: Tuned Threshold tau Sweep on Length-Matched 7B
================================================================================
Follow-up to Appendix M: tests whether tightening tau from 0.55 -> {0.65, 0.70,
0.75} converts the unlocked 0.6854 semantic AUROC on Qwen2.5-7B into lower PPL
and higher F1 inside the recursive self-training loop.

Kaggle T4 (~25-30 min, reuses kaggle_length_matched_recursive_fast.py):
  !python /kaggle/working/exp_tau_sweep_7b_lm.py --output_dir /kaggle/working/results_tau_sweep_7b
================================================================================
"""

import os
import json
import random
import zipfile
import argparse
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from kaggle_length_matched_recursive_fast import (
    MODEL_MAP,
    BicameralLMWrapper,
    load_squad_splits,
    build_length_matched_pairs,
    train_auditor,
    eval_auditor_metrics,
    train_gen_epoch,
    evaluate_vault,
    format_qa_prompt,
    format_audit_pair,
    is_trivial_output,
    normalize_answer,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODEL_MAP.keys()), default="7b")
    ap.add_argument("--taus", nargs="+", type=float, default=[0.65, 0.70, 0.75])
    ap.add_argument("--n_train", type=int, default=25)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--gen_bs", type=int, default=24)
    ap.add_argument("--score_bs", type=int, default=16)
    ap.add_argument("--max_att_mult", type=int, default=8)
    ap.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
    ap.add_argument("--output_dir", default="/kaggle/working/results_tau_sweep_7b")
    ap.add_argument("--no_4bit", action="store_true")
    args, _ = ap.parse_known_args()

    os.makedirs(args.output_dir, exist_ok=True)
    model_id, label = MODEL_MAP[args.model]
    vault, calib_train, calib_val, pool = load_squad_splits(seed=42, n_vault=300, n_calib=400, n_calib_val=200, n_pool=600)

    csv_path = os.path.join(args.output_dir, f"lm_recursive_{args.model}_tau_sweep.csv")
    json_path = os.path.join(args.output_dir, f"lm_recursive_{args.model}_tau_sweep_summary.json")

    rows = pd.read_csv(csv_path).to_dict("records") if os.path.exists(csv_path) else []
    done = {(float(r["tau"]), int(r["seed"]), int(r["generation"])) for r in rows}

    w = BicameralLMWrapper(model_id, use_4bit=not args.no_4bit)
    val_pairs_lm = build_length_matched_pairs(calib_val, seed=999)
    val_negs_std = w.generate_batch([format_qa_prompt(x["question"]) for x in calib_val], batch_size=args.gen_bs)
    val_pairs_std = [(x["question"], x["answer"], 1) for x in calib_val] + [
        (x["question"], n, 0) for x, n in zip(calib_val, val_negs_std) if normalize_answer(n) != normalize_answer(x["answer"])
    ]

    print("\n--- Calibrating Length-Matched Chamber 2 once for all tau values ---", flush=True)
    tr_pairs = build_length_matched_pairs(calib_train, seed=123)
    train_auditor(w, tr_pairs, epochs=args.epochs, batch_size=args.score_bs)
    cm = eval_auditor_metrics(w, val_pairs_lm, val_pairs_std, calib_val, batch_size=args.score_bs)
    print(f"  [Calib | LengthMatched] {cm}", flush=True)

    summary = {"model": label, "model_id": model_id, "calib_metrics": cm, "gen5": {}}

    for tau in args.taus:
        for seed in args.seeds:
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            w.reset_generator()
            if (tau, seed, 0) not in done:
                ev0 = evaluate_vault(w, vault, gen_bs=args.gen_bs, ppl_bs=args.score_bs)
                rows.append({"model": label, "tau": tau, "seed": seed, "generation": 0, **ev0, "pass_rate": 1.0})
                done.add((tau, seed, 0))
                pd.DataFrame(rows).to_csv(csv_path, index=False)

            for gen in tqdm(range(1, 6), desc=f"{label} LM tau={tau} s{seed}"):
                if (tau, seed, gen) in done:
                    continue
                buf, att = [], 0
                while len(buf) < args.n_train and att < args.n_train * args.max_att_mult:
                    qs = [random.choice(pool)["question"] for _ in range(args.gen_bs)]
                    gs = w.generate_batch([format_qa_prompt(q) for q in qs], batch_size=args.gen_bs)
                    scs = w.score_pairs([format_audit_pair(q, g) for q, g in zip(qs, gs)], batch_size=args.score_bs)
                    for q, g, s in zip(qs, gs, scs):
                        att += 1
                        if not is_trivial_output(g) and s >= tau:
                            buf.append((q, g))
                            if len(buf) >= args.n_train:
                                break
                pr = round(len(buf) / max(att, 1), 4)
                if buf:
                    train_gen_epoch(w, buf, batch_size=8)
                ev = evaluate_vault(w, vault, gen_bs=args.gen_bs, ppl_bs=args.score_bs)
                rows.append({"model": label, "tau": tau, "seed": seed, "generation": gen, **ev, "pass_rate": pr})
                done.add((tau, seed, gen))
                pd.DataFrame(rows).to_csv(csv_path, index=False)
                print(f"  [{label} | tau={tau} | s{seed} | Gen {gen}] f1={ev['f1']:.4f} ppl={ev['vault_ppl']:.2f} len={ev['mean_length']:.2f} pass={pr:.3f}", flush=True)

    df = pd.DataFrame(rows)
    for tau in args.taus:
        sub = df[(df["tau"] == tau) & (df["generation"] == 5)]
        if len(sub) > 0:
            summary["gen5"][str(tau)] = {
                "f1_mean": round(float(sub["f1"].mean()), 4),
                "ppl_mean": round(float(sub["vault_ppl"].mean()), 2),
                "len_mean": round(float(sub["mean_length"].mean()), 2),
                "pass_mean": round(float(sub["pass_rate"].mean()), 4),
            }
    json.dump(summary, open(json_path, "w"), indent=2)

    bundle = os.path.join(args.output_dir, f"lm_recursive_{args.model}_tau_sweep_bundle.zip")
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path, arcname=os.path.basename(csv_path))
        zf.write(json_path, arcname=os.path.basename(json_path))
    print(f"\n[DONE] {json.dumps(summary['gen5'], indent=2)}", flush=True)
    print(f"[DONE] Bundle saved: {bundle}", flush=True)


if __name__ == "__main__":
    main()
