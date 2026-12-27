"""
================================================================================
Bicameral-LM Upper-Bound Control: 100% Pure Human Data (25/25 Gold) at 7B
================================================================================
Measures the exact 100% genuine human upper bound on the identical harness as
exp_gold_plus_bicameral_sweep.py / run_final_gpu_A.py:
  - Model : Qwen/Qwen2.5-7B-Instruct (4-bit NF4, LoRA r=8, alpha=16, lr=2e-4)
  - Data  : N_train=25 (ALL 25 genuine human gold examples; 0% synthetic)
  - Loop  : G=5 generations, 3 seeds [41, 42, 43]
  - Tasks : squad (~10-12 min), gsm8k (~20-25 min), xsum (~12-15 min)

No Chamber 2 calibration or rejection sampling is needed, so each task runs
fast and updates pure_gold_100_7b_bundle.zip immediately when finished.

Usage on Kaggle (T4 x2):
  !python /kaggle/working/exp_pure_gold_100_7b.py --tasks squad gsm8k xsum
  (or SQuAD only, ~12 min: !python /kaggle/working/exp_pure_gold_100_7b.py --tasks squad)
================================================================================
"""

import os
import re
import gc
import sys
import json
import math
import time
import shutil
import string
import random
import zipfile
import argparse
import tempfile
import importlib.metadata
import urllib.request
from typing import Dict, List, Optional, Tuple

if "--no_4bit" not in sys.argv:
    try:
        _ver = importlib.metadata.version("bitsandbytes")
        _parts = tuple(int(x) for x in _ver.split(".")[:3] if x.isdigit())
        if _parts < (0, 46, 1):
            raise RuntimeError(
                f"bitsandbytes {_ver} < 0.46.1. Run `!pip install -q -U bitsandbytes>=0.46.1`."
            )
    except importlib.metadata.PackageNotFoundError:
        raise RuntimeError(
            "bitsandbytes not installed. Run `!pip install -q -U bitsandbytes>=0.46.1`."
        )

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model


# ------------------------------------------------------------------------------
# Metrics & formatting (exact match to exp_gold_plus_bicameral_sweep.py / run_final_gpu_A.py)
# ------------------------------------------------------------------------------
def normalize_answer(s: str) -> str:
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def compute_token_f1(pred: str, gold: str) -> float:
    pt, gt = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not pt or not gt:
        return float(pt == gt)
    common = set(pt) & set(gt)
    same = sum(min(pt.count(w), gt.count(w)) for w in common)
    if same == 0:
        return 0.0
    p, r = same / len(pt), same / len(gt)
    return round(2.0 * p * r / (p + r), 4)


def compute_rouge_l(pred: str, ref: str) -> float:
    pt, rt = normalize_answer(pred).split(), normalize_answer(ref).split()
    if not pt or not rt:
        return float(pt == rt)
    m, n = len(pt), len(rt)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        pi = pt[i - 1]
        for j in range(1, n + 1):
            cur = dp[j]
            if pi == rt[j - 1]:
                dp[j] = prev + 1
            elif dp[j - 1] > dp[j]:
                dp[j] = dp[j - 1]
            prev = cur
    lcs = dp[n]
    if lcs == 0:
        return 0.0
    p, r = lcs / m, lcs / n
    return round(2.0 * p * r / (p + r), 4)


def strip_calc_tags(text: str) -> str:
    return re.sub(r"<<[^>]*>>", "", text).strip()


def extract_final_num(text: str) -> Optional[str]:
    if "####" in text:
        tail = text.split("####")[-1]
        m = re.search(r"-?\d[\d,]*\.?\d*", tail)
        if m:
            return m.group(0).replace(",", "")
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "") if nums else None


def sanitize(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"</?think>", "", text)
    for m in ["\nQuestion:", "\nArticle:", "\nUser:", "<|im_end|>", "<|endoftext|>"]:
        if m in text:
            text = text.split(m)[0]
    return text.strip()


def fmt_squad(q: str) -> str:
    return f"Question: {q}\nAnswer:"


def fmt_gsm8k(q: str) -> str:
    return f"Question: {q}\nSolution:"


def fmt_xsum(doc: str) -> str:
    return f"Article: {doc[:700]}\nOne-sentence summary:"


# ------------------------------------------------------------------------------
# Datasets (exact same seed=42 splits)
# ------------------------------------------------------------------------------
def load_squad(seed: int = 42, n_vault: int = 300, n_calib: int = 300, n_pool: int = 600):
    url = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
    local_p = os.path.join(tempfile.gettempdir(), "squad_dev_v1.1.json")
    if not os.path.exists(local_p):
        urllib.request.urlretrieve(url, local_p)
    raw = json.load(open(local_p, "r", encoding="utf-8"))
    arts = []
    for art in raw["data"]:
        qas = [
            {"question": qa["question"].strip(), "answer": qa["answers"][0]["text"].strip()}
            for p in art["paragraphs"]
            for qa in p["qas"]
            if qa["answers"]
        ]
        if qas:
            arts.append(qas)
    random.Random(seed).shuffle(arts)
    n1, n2 = len(arts) // 3, 2 * len(arts) // 3
    return (
        [x for a in arts[:n1] for x in a][:n_vault],
        [x for a in arts[n2:] for x in a][:n_pool],
    )


def load_gsm8k(seed: int = 42, n_vault: int = 100, n_calib: int = 300, n_pool: int = 300):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main")
    rng = random.Random(seed)
    tr_idx = list(range(len(ds["train"])))
    te_idx = list(range(len(ds["test"])))
    rng.shuffle(tr_idx)
    rng.shuffle(te_idx)

    def _pack(split, idxs):
        out = []
        for i in idxs:
            c = strip_calc_tags(split[i]["answer"])
            out.append({
                "question": split[i]["question"].strip(),
                "answer": c,
                "gold_num": extract_final_num(c),
            })
        return out

    return _pack(ds["test"], te_idx[:n_vault]), _pack(ds["train"], tr_idx[n_calib:n_calib + n_pool])


def load_xsum(seed: int = 42, n_vault: int = 120, n_calib: int = 240, n_pool: int = 400):
    from datasets import load_dataset
    ds = load_dataset("EdinburghNLP/xsum")
    rng = random.Random(seed)
    tr_idx = list(range(len(ds["train"])))
    te_idx = list(range(len(ds["test"])))
    rng.shuffle(tr_idx)
    rng.shuffle(te_idx)
    pack = lambda split, idxs: [
        {"question": split[i]["document"].strip(), "answer": split[i]["summary"].strip()}
        for i in idxs if split[i]["document"].strip() and split[i]["summary"].strip()
    ]
    return pack(ds["test"], te_idx[:n_vault]), pack(ds["train"], tr_idx[n_calib:n_calib + n_pool])


def _collate_masked(tokenizer, pairs: List[Tuple[str, str]], fmt_fn, max_len: int = 256):
    seqs, labs = [], []
    for x, y in pairs:
        p = fmt_fn(x)
        p_ids = tokenizer(p, add_special_tokens=True)["input_ids"]
        f_ids = tokenizer(p + " " + y, add_special_tokens=True, truncation=True, max_length=max_len)["input_ids"]
        if len(f_ids) <= len(p_ids):
            continue
        seqs.append(f_ids)
        labs.append([-100] * len(p_ids) + f_ids[len(p_ids):])
    if not seqs:
        return None
    ml = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), ml), tokenizer.pad_token_id, dtype=torch.long)
    attn = torch.zeros((len(seqs), ml), dtype=torch.long)
    lab = torch.full((len(seqs), ml), -100, dtype=torch.long)
    for i, (s, l) in enumerate(zip(seqs, labs)):
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        attn[i, :len(s)] = 1
        lab[i, :len(l)] = torch.tensor(l, dtype=torch.long)
    return ids, attn, lab


# ------------------------------------------------------------------------------
# Generator-only wrapper (fast: no Chamber 2 needed)
# ------------------------------------------------------------------------------
class GoldOnly7B:
    def __init__(self, model_id: str = "Qwen/Qwen2.5-7B-Instruct", use_4bit: bool = True):
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        if use_4bit and torch.cuda.is_available():
            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            base = AutoModelForCausalLM.from_pretrained(
                model_id, quantization_config=bnb, device_map="auto"
            )
        else:
            dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
            base = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map="auto")
        base.config.use_cache = True
        self.peft_model = get_peft_model(
            base,
            LoraConfig(
                r=8,
                lora_alpha=16,
                target_modules=["q_proj", "v_proj"],
                lora_dropout=0.05,
                task_type="CAUSAL_LM",
            ),
            adapter_name="generator",
        )
        self.peft_model.set_adapter("generator")
        self.init_dir = os.path.join(tempfile.gettempdir(), f"init_pg100_{os.getpid()}")
        os.makedirs(self.init_dir, exist_ok=True)
        self.peft_model.save_pretrained(self.init_dir, selected_adapters=["generator"])

    def cleanup(self):
        shutil.rmtree(self.init_dir, ignore_errors=True)
        del self.peft_model, self.tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def reset_gen(self):
        self.peft_model.load_adapter(
            os.path.join(self.init_dir, "generator"), adapter_name="generator", is_trainable=True
        )
        self.peft_model.set_adapter("generator")

    def _embed_dev(self):
        return self.peft_model.base_model.model.model.embed_tokens.weight.device

    @torch.inference_mode()
    def gen_batch(self, prompts: List[str], bs: int, max_new: int, max_p: int) -> List[str]:
        self.tokenizer.padding_side = "left"
        dev = self._embed_dev()
        outs = []
        for i in range(0, len(prompts), bs):
            tok = self.tokenizer(
                prompts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=max_p
            )
            gen = self.peft_model.generate(
                input_ids=tok["input_ids"].to(dev),
                attention_mask=tok["attention_mask"].to(dev),
                max_new_tokens=max_new,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=self.tokenizer.pad_token_id,
                use_cache=True,
            )
            pl = tok["input_ids"].shape[1]
            outs.extend(sanitize(self.tokenizer.decode(seq, skip_special_tokens=True)) for seq in gen[:, pl:])
        return outs

    def train_epoch(self, buf: List[Tuple[str, str]], fmt_fn, bs: int, max_len: int):
        opt = torch.optim.AdamW(
            [p for n, p in self.peft_model.named_parameters() if "generator" in n and p.requires_grad],
            lr=2e-4,
        )
        dev = self._embed_dev()
        shuf = list(buf)
        random.shuffle(shuf)
        for i in range(0, len(shuf), bs):
            b = _collate_masked(self.tokenizer, shuf[i:i + bs], fmt_fn, max_len=max_len)
            if b is None:
                continue
            ids, attn, lab = b
            opt.zero_grad(set_to_none=True)
            self.peft_model(
                input_ids=ids.to(dev), attention_mask=attn.to(dev), labels=lab.to(dev)
            ).loss.backward()
            opt.step()

    @torch.inference_mode()
    def eval_task(self, vault: List[Dict], task: str, bs: int, max_new: int, max_len: int, max_p: int) -> Dict:
        fmt = fmt_squad if task == "squad" else (fmt_gsm8k if task == "gsm8k" else fmt_xsum)
        gens = self.gen_batch([fmt(x["question"]) for x in vault], bs=bs, max_new=max_new, max_p=max_p)
        lens = [len(g.split()) for g in gens]
        if task == "squad":
            score = float(np.mean([compute_token_f1(g, x["answer"]) for g, x in zip(gens, vault)]))
            mname = "f1"
            sub = [(x["question"], x["answer"]) for x in vault[:150]]
        elif task == "gsm8k":
            score = float(np.mean([
                float(extract_final_num(g) == x["gold_num"] and x["gold_num"] is not None)
                for g, x in zip(gens, vault)
            ]))
            mname = "acc"
            sub = [(x["question"], x["answer"]) for x in vault]
        else:
            score = float(np.mean([compute_rouge_l(g, x["answer"]) for g, x in zip(gens, vault)]))
            mname = "rouge_l"
            sub = [(x["question"], x["answer"]) for x in vault]

        dev = self._embed_dev()
        nll, toks = 0.0, 0
        for i in range(0, len(sub), 8):
            b = _collate_masked(self.tokenizer, sub[i:i + 8], fmt, max_len=max_len)
            if b is None:
                continue
            ids, attn, lab = b
            nt = int((lab != -100).sum().item())
            if nt == 0:
                continue
            nll += float(
                self.peft_model(
                    input_ids=ids.to(dev), attention_mask=attn.to(dev), labels=lab.to(dev)
                ).loss.item()
            ) * nt
            toks += nt
        return {
            mname: round(score, 4),
            "vault_ppl": round(math.exp(min(nll / max(toks, 1), 20.0)), 2),
            "mean_length": round(float(np.mean(lens)), 2),
        }


def run_task(w: GoldOnly7B, task: str, out_dir: str, seeds: List[int], n_gens: int = 5, n_train: int = 25) -> str:
    print(f"\n================ 100% Pure Gold ({task.upper()}, 7B, {n_train}/{n_train}) ================", flush=True)
    csv_p = os.path.join(out_dir, f"pure_gold_100_7b_{task}.csv")
    rows = pd.read_csv(csv_p).to_dict("records") if os.path.exists(csv_p) else []
    done = {(int(r["seed"]), int(r["generation"])) for r in rows}

    if task == "squad":
        vault, pool = load_squad(seed=42)
        fmt, max_new, max_len, gen_bs, tr_bs, max_p = fmt_squad, 24, 256, 24, 8, 192
    elif task == "gsm8k":
        vault, pool = load_gsm8k(seed=42)
        fmt, max_new, max_len, gen_bs, tr_bs, max_p = fmt_gsm8k, 192, 384, 16, 4, 256
    else:
        vault, pool = load_xsum(seed=42)
        fmt, max_new, max_len, gen_bs, tr_bs, max_p = fmt_xsum, 64, 384, 16, 4, 320

    for seed in seeds:
        if all((seed, g) in done for g in range(n_gens + 1)):
            continue
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        w.reset_gen()
        if (seed, 0) not in done:
            t0 = time.time()
            ev0 = w.eval_task(vault, task, bs=gen_bs, max_new=max_new, max_len=max_len, max_p=max_p)
            rows.append({"task": task, "arm": "Pure_Gold_100", "seed": seed, "generation": 0, **ev0,
                         "buf_size": 0, "elapsed_sec": round(time.time() - t0, 1)})
            pd.DataFrame(rows).to_csv(csv_p, index=False)
        for gen in tqdm(range(1, n_gens + 1), desc=f"{task} Pure_Gold_100 s{seed}"):
            if (seed, gen) in done:
                continue
            t0 = time.time()
            gold_items = random.sample(pool, n_train)
            buf = [(x["question"], x["answer"]) for x in gold_items]
            w.train_epoch(buf, fmt, bs=tr_bs, max_len=max_len)
            ev = w.eval_task(vault, task, bs=gen_bs, max_new=max_new, max_len=max_len, max_p=max_p)
            row = {"task": task, "arm": "Pure_Gold_100", "seed": seed, "generation": gen, **ev,
                   "buf_size": len(buf), "elapsed_sec": round(time.time() - t0, 1)}
            rows.append(row)
            pd.DataFrame(rows).to_csv(csv_p, index=False)
            print(f"  [{task} | Pure_Gold_100 | s{seed} | Gen {gen}] {ev} t={row['elapsed_sec']}s", flush=True)
    return csv_p


def update_bundle(out_dir: str, files: List[str]):
    bp = os.path.join(out_dir, "pure_gold_100_7b_bundle.zip")
    with zipfile.ZipFile(bp, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(set(files)):
            if os.path.exists(p):
                zf.write(p, arcname=os.path.basename(p))
    print(f"[BUNDLE] Updated {bp} ({len(set(files))} files)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", choices=["squad", "gsm8k", "xsum"], default=["squad", "gsm8k", "xsum"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
    ap.add_argument("--gens", type=int, default=5)
    ap.add_argument("--output_dir", default="/kaggle/working/results_pure_gold_100")
    ap.add_argument("--no_4bit", action="store_true")
    args, _ = ap.parse_known_args()

    os.makedirs(args.output_dir, exist_ok=True)
    w = GoldOnly7B("Qwen/Qwen2.5-7B-Instruct", use_4bit=not args.no_4bit)
    produced: List[str] = []
    try:
        for t in args.tasks:
            produced.append(run_task(w, t, args.output_dir, seeds=args.seeds, n_gens=args.gens))
            update_bundle(args.output_dir, produced)
    finally:
        w.cleanup()
    print("\n[ALL DONE]", flush=True)


if __name__ == "__main__":
    main()
