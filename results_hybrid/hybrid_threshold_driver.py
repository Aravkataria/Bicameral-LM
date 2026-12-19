"""
Stage 1: O(log K) Binary-Search Probe for N_crit (auditor calibration + syntactic 'A' probe only)
Stage 2: Targeted 5-Gen x 3-Seed Scaling-Law Run on boundary + Qwen2.5-0.5B & Qwen2.5-3B
"""
import os
import gc
import json
import subprocess
import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model

from kaggle_7b_eval import (
    ZeroCopyBicameralPeftWrapper,
    calibrate_7b_auditor,
    resolve_or_prepare_data,
)

# Strictly ungated open-weights ladder sorted by parameter count
LADDER = [
    (0.135, "HuggingFaceTB/SmolLM-135M-Instruct"),
    (0.360, "HuggingFaceTB/SmolLM2-360M-Instruct"),
    (0.500, "Qwen/Qwen2.5-0.5B-Instruct"),
    (1.500, "Qwen/Qwen2.5-1.5B-Instruct"),
    (1.700, "HuggingFaceTB/SmolLM2-1.7B-Instruct"),
    (3.000, "Qwen/Qwen2.5-3B-Instruct"),
    (7.000, "Qwen/Qwen2.5-7B-Instruct"),
]

ALREADY_COMPLETED = {
    "HuggingFaceTB/SmolLM-135M-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
}

TAU = 0.55
DATA_DIR = "/kaggle/working/data"
STAGE1_DIR = "/kaggle/working/stage1_probes"


def probe_single_checkpoint(params_b: float, model_id: str, auditor_p: str) -> dict:
    safe_name = model_id.replace("/", "__")
    out_dir = os.path.join(STAGE1_DIR, safe_name)
    os.makedirs(out_dir, exist_ok=True)
    probe_json = os.path.join(out_dir, "syntactic_probe_metrics_7b.json")
    calib_json = os.path.join(out_dir, "auditor_calibration_metrics_7b.json")

    if not (os.path.exists(probe_json) and os.path.exists(calib_json)):
        print(f"\n[Stage 1 Probe] {model_id} ({params_b}B) ...")
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map={"": 0} if torch.cuda.is_available() else None,
            torch_dtype=torch.float16,
        )
        num_layers = base_model.config.num_hidden_layers
        split_idx = num_layers // 2
        gen_cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
        aud_cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], layers_to_transform=list(range(split_idx, num_layers)), layers_pattern="layers", lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")

        peft_model = get_peft_model(base_model, gen_cfg, adapter_name="generator")
        peft_model.add_adapter("auditor", aud_cfg)
        wrapper = ZeroCopyBicameralPeftWrapper(peft_model, split_layer_idx=split_idx)

        calibrate_7b_auditor(
            wrapper=wrapper,
            tokenizer=tokenizer,
            auditor_path=auditor_p,
            device=device,
            output_dir=out_dir,
            model_id=model_id,
            train_limit=300,
            val_limit=80,
            epochs=3,
        )
        del wrapper, peft_model, base_model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    probe = json.load(open(probe_json, encoding="utf-8"))
    calib = json.load(open(calib_json, encoding="utf-8"))
    a_score = next(p["score"] for p in probe["probes"] if p["candidate"] == "A")
    paris_score = next(p["score"] for p in probe["probes"] if p["candidate"] == "Paris")
    res = {
        "params_b": params_b,
        "model_id": model_id,
        "s_A": a_score,
        "s_Paris": paris_score,
        "rejects_shortcut": a_score < TAU,
        "val_auroc": calib["val_auroc"],
        "inv_len_auroc": calib["length_only_auroc_inverted_brevity"],
    }
    print(f"  -> {model_id}: s('A')={a_score} (<{TAU}? {res['rejects_shortcut']}) | AUROC={calib['val_auroc']}")
    return res


def run_stage1_binary_search() -> dict:
    _, auditor_p, _ = resolve_or_prepare_data(DATA_DIR)
    lo, hi = 0, len(LADDER) - 1
    history = []
    probed_cache = {}

    while lo < hi:
        mid = (lo + hi) // 2
        params_b, model_id = LADDER[mid]
        if model_id not in probed_cache:
            probed_cache[model_id] = probe_single_checkpoint(params_b, model_id, auditor_p)
            history.append(probed_cache[model_id])
        if probed_cache[model_id]["rejects_shortcut"]:
            hi = mid
        else:
            lo = mid + 1

    # Ensure boundary checkpoint is probed
    b_params, b_model = LADDER[lo]
    if b_model not in probed_cache:
        probed_cache[b_model] = probe_single_checkpoint(b_params, b_model, auditor_p)
        history.append(probed_cache[b_model])

    summary = {
        "tau": TAU,
        "num_probes": len(history),
        "critical_boundary_model": b_model,
        "critical_boundary_params_b": b_params,
        "probes": history,
    }
    os.makedirs(STAGE1_DIR, exist_ok=True)
    with open(os.path.join(STAGE1_DIR, "stage1_binary_search_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n[Stage 1 Complete]", json.dumps(summary, indent=2))
    return summary


def run_stage2_targeted(stage1_summary: dict) -> list:
    targets = [
        "Qwen/Qwen2.5-0.5B-Instruct",
        "Qwen/Qwen2.5-3B-Instruct",
    ]
    boundary = stage1_summary["critical_boundary_model"]
    if boundary not in ALREADY_COMPLETED and boundary not in targets:
        targets.insert(0, boundary)

    out_dirs = []
    for model_id in targets:
        tag = model_id.split("/")[-1].lower().replace("-", "_").replace(".", "_")
        out_dir = f"/kaggle/working/results_{tag}"
        out_dirs.append(out_dir)
        bs = "64" if ("0.5B" in model_id or "360M" in model_id or "135M" in model_id) else "32"
        cmd = [
            sys.executable, "kaggle_7b_eval.py",
            "--model_id", model_id,
            "--seeds", "41", "42", "43",
            "--arms", "True_Bicameral_LM", "Baseline_Unconstrained", "Gold_Mix",
            "--num_generations", "5",
            "--vault_eval_n", "500",
            "--eval_batch_size", bs,
            "--data_dir", DATA_DIR,
            "--output_dir", out_dir,
        ]
        print(f"\n[Stage 2 Running] {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
    return out_dirs


if __name__ == "__main__":
    s1 = run_stage1_binary_search()
    run_stage2_targeted(s1)
