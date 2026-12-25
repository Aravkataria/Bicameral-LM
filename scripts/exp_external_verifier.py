"""
================================================================================
Bicameral-LM Tier 1 #3: External Two-Model Verifier Baseline
================================================================================
Compares single-backbone Bicameral-LM against a true two-model pipeline
(Generator backbone + completely separate frozen Verifier backbone) on SQuAD,
logging F1, Vault PPL, MeanLen, Pass Rate, Peak VRAM (MB), and wall-clock time.

Local RTX 4050 (0 Kaggle min, Qwen2.5-0.5B):
  python scripts/exp_external_verifier.py --model 05b --no_4bit --output_dir results_local_ext05b

Kaggle T4 (Qwen2.5-7B or 1.5B):
  !python /kaggle/working/exp_external_verifier.py --model 7b --output_dir /kaggle/working/results_ext_7b
================================================================================
"""

import os
import re
import gc
import sys
import time
import json
import math
import string
import random
import zipfile
import argparse
import tempfile
import importlib.metadata
import urllib.request
from typing import List, Dict, Tuple

if "--no_4bit" not in sys.argv:
    try:
        _bnb_ver = importlib.metadata.version("bitsandbytes")
        _bnb_parts = tuple(int(x) for x in _bnb_ver.split(".")[:3] if x.isdigit())
        if _bnb_parts < (0, 46, 1):
            raise RuntimeError(f"bitsandbytes {_bnb_ver} < 0.46.1. Run `!pip install -q -U bitsandbytes>=0.46.1`.")
    except importlib.metadata.PackageNotFoundError:
        raise RuntimeError("bitsandbytes not installed. Run `!pip install -q -U bitsandbytes>=0.46.1`.")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model

MODEL_MAP = {
    "05b": ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B"),
    "15b": ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B"),
    "7b": ("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B"),
}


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


def sanitize_generation(text: str) -> str:
    for marker in ["\nQuestion:", "\nUser:", "<|im_end|>", "<|endoftext|>"]:
        if marker in text:
            text = text.split(marker)[0]
    return text.strip()


def is_trivial(text: str) -> bool:
    c = text.strip().lower()
    return not c or c in {"none", "null", "n/a", "na", "unknown"}


def fmt_qa(q: str) -> str:
    return f"Question: {q}\nAnswer:"


def fmt_audit(q: str, a: str) -> str:
    return f"Question: {q}\nProposed Answer: {a}"


def load_squad_splits(seed: int = 42, n_vault: int = 300, n_calib: int = 300, n_pool: int = 600):
    url = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
    local_p = os.path.join(tempfile.gettempdir(), "squad_dev_v1.1.json")
    if not os.path.exists(local_p):
        urllib.request.urlretrieve(url, local_p)
    raw = json.load(open(local_p, "r", encoding="utf-8"))
    arts = []
    for art in raw["data"]:
        qas = [{"question": qa["question"].strip(), "answer": qa["answers"][0]["text"].strip()}
               for p in art["paragraphs"] for qa in p["qas"] if qa["answers"]]
        if qas:
            arts.append(qas)
    random.Random(seed).shuffle(arts)
    n1, n2 = len(arts) // 3, 2 * len(arts) // 3
    return (
        [x for a in arts[:n1] for x in a][:n_vault],
        [x for a in arts[n1:n2] for x in a][:n_calib],
        [x for a in arts[n2:] for x in a][:n_pool],
    )


def _load_base(model_id: str, use_4bit: bool):
    if use_4bit:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
        )
        return AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto")
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    return AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map="auto")


def _collate_masked(tokenizer, pairs: List[Tuple[str, str]], max_len: int = 256):
    seqs, labs = [], []
    for q, a in pairs:
        p = fmt_qa(q)
        p_ids = tokenizer(p, add_special_tokens=True)["input_ids"]
        f_ids = tokenizer(p + " " + a, add_special_tokens=True, truncation=True, max_length=max_len)["input_ids"]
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


def make_head(hidden_size: int, dev) -> nn.Module:
    return nn.Sequential(
        nn.Linear(hidden_size, 256), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1),
    ).to(device=dev, dtype=torch.float32)


class TwoModelSystem:
    """Generator backbone + completely separate frozen Verifier backbone."""
    def __init__(self, model_id: str, use_4bit: bool):
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        gen_base = _load_base(model_id, use_4bit)
        gen_cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.05, task_type="CAUSAL_LM")
        self.gen = get_peft_model(gen_base, gen_cfg, adapter_name="generator")

        self.ver = _load_base(model_id, use_4bit)
        for p in self.ver.parameters():
            p.requires_grad = False
        self.ver.eval()

        self.head_dev = self.ver.model.norm.weight.device
        self.head = make_head(int(self.ver.config.hidden_size), self.head_dev)
        self.init_dir = os.path.join(tempfile.gettempdir(), f"init_ext_{abs(hash(model_id))}")
        self.gen.save_pretrained(self.init_dir, selected_adapters=["generator"])

    def reset_gen(self):
        self.gen.load_adapter(os.path.join(self.init_dir, "generator"), adapter_name="generator", is_trainable=True)
        self.gen.set_adapter("generator")

    def forward_ver(self, input_ids, attention_mask):
        dev = self.ver.model.embed_tokens.weight.device
        with torch.no_grad():
            out = self.ver.model(input_ids=input_ids.to(dev), attention_mask=attention_mask.to(dev), use_cache=False)
            h = out.last_hidden_state
        m = attention_mask.to(h.device).unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return self.head(pooled.to(device=self.head_dev, dtype=torch.float32)).squeeze(-1)

    @torch.inference_mode()
    def generate_batch(self, prompts: List[str], batch_size: int = 16, max_new_tokens: int = 24) -> List[str]:
        self.tokenizer.padding_side = "left"
        dev = self.gen.base_model.model.model.embed_tokens.weight.device
        outs = []
        for i in range(0, len(prompts), batch_size):
            tok = self.tokenizer(prompts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=192)
            gen = self.gen.generate(
                input_ids=tok["input_ids"].to(dev), attention_mask=tok["attention_mask"].to(dev),
                max_new_tokens=max_new_tokens, do_sample=True, temperature=0.7, top_p=0.9,
                pad_token_id=self.tokenizer.pad_token_id, use_cache=True,
            )
            pl = tok["input_ids"].shape[1]
            outs.extend(sanitize_generation(self.tokenizer.decode(seq, skip_special_tokens=True)) for seq in gen[:, pl:])
        return outs

    @torch.inference_mode()
    def score_pairs(self, texts: List[str], batch_size: int = 16) -> List[float]:
        self.tokenizer.padding_side = "left"
        scores = []
        for i in range(0, len(texts), batch_size):
            tok = self.tokenizer(texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=256)
            scores.extend(torch.sigmoid(self.forward_ver(tok["input_ids"], tok["attention_mask"])).float().cpu().tolist())
        return scores


def train_ver_head(sys_obj: TwoModelSystem, calib: List[Dict], epochs: int = 3, batch_size: int = 16):
    negs = sys_obj.generate_batch([fmt_qa(x["question"]) for x in calib], batch_size=16, max_new_tokens=24)
    pairs = []
    for x, n in zip(calib, negs):
        pairs.append((fmt_audit(x["question"], x["answer"]), 1))
        if normalize_answer(n) != normalize_answer(x["answer"]):
            pairs.append((fmt_audit(x["question"], n), 0))
    opt = torch.optim.AdamW(sys_obj.head.parameters(), lr=5e-4)
    bce = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        random.shuffle(pairs)
        for i in range(0, len(pairs), batch_size):
            ch = pairs[i:i + batch_size]
            tok = sys_obj.tokenizer([c[0] for c in ch], return_tensors="pt", padding=True, truncation=True, max_length=256)
            y = torch.tensor([c[1] for c in ch], dtype=torch.float32, device=sys_obj.head_dev)
            opt.zero_grad(set_to_none=True)
            loss = bce(sys_obj.forward_ver(tok["input_ids"], tok["attention_mask"]), y)
            loss.backward()
            opt.step()


def train_gen_epoch(sys_obj: TwoModelSystem, buf: List[Tuple[str, str]], batch_size: int = 8, lr: float = 2e-4):
    opt = torch.optim.AdamW([p for n, p in sys_obj.gen.named_parameters() if "generator" in n and p.requires_grad], lr=lr)
    dev = sys_obj.gen.base_model.model.model.embed_tokens.weight.device
    shuf = list(buf); random.shuffle(shuf)
    for i in range(0, len(shuf), batch_size):
        b = _collate_masked(sys_obj.tokenizer, shuf[i:i + batch_size])
        if b is None:
            continue
        ids, attn, lab = b
        opt.zero_grad(set_to_none=True)
        loss = sys_obj.gen(input_ids=ids.to(dev), attention_mask=attn.to(dev), labels=lab.to(dev)).loss
        loss.backward()
        opt.step()


@torch.inference_mode()
def evaluate_vault(sys_obj: TwoModelSystem, vault: List[Dict], gen_bs: int = 16, ppl_bs: int = 16) -> Dict:
    gens = sys_obj.generate_batch([fmt_qa(x["question"]) for x in vault], batch_size=gen_bs)
    f1s = [compute_token_f1(g, x["answer"]) for g, x in zip(gens, vault)]
    lens = [len(g.split()) for g in gens]
    dev = sys_obj.gen.base_model.model.model.embed_tokens.weight.device
    nll, toks = 0.0, 0
    sub = [(x["question"], x["answer"]) for x in vault[:150]]
    for i in range(0, len(sub), ppl_bs):
        b = _collate_masked(sys_obj.tokenizer, sub[i:i + ppl_bs])
        if b is None:
            continue
        ids, attn, lab = b
        nt = int((lab != -100).sum().item())
        if nt == 0:
            continue
        nll += float(sys_obj.gen(input_ids=ids.to(dev), attention_mask=attn.to(dev), labels=lab.to(dev)).loss.item()) * nt
        toks += nt
    return {"f1": round(float(np.mean(f1s)), 4), "vault_ppl": round(math.exp(min(nll / max(toks, 1), 20.0)), 2), "mean_length": round(float(np.mean(lens)), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODEL_MAP.keys()), default="05b")
    ap.add_argument("--n_train", type=int, default=25)
    ap.add_argument("--tau", type=float, default=0.55)
    ap.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
    ap.add_argument("--output_dir", default="results_local_ext")
    ap.add_argument("--no_4bit", action="store_true")
    args, _ = ap.parse_known_args()
    os.makedirs(args.output_dir, exist_ok=True)

    model_id, label = MODEL_MAP[args.model]
    vault, calib, pool = load_squad_splits(seed=42, n_vault=300, n_calib=300, n_pool=600)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    sys_obj = TwoModelSystem(model_id, use_4bit=not args.no_4bit)
    train_ver_head(sys_obj, calib, epochs=3, batch_size=16)
    peak_mb = round(torch.cuda.max_memory_allocated() / 1e6, 1) if torch.cuda.is_available() else 0.0
    print(f"[External Two-Model | {label}] Peak VRAM after load+calib: {peak_mb} MB", flush=True)

    csv_path = os.path.join(args.output_dir, f"external_verifier_{args.model}.csv")
    rows = []
    for seed in args.seeds:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        sys_obj.reset_gen()
        ev0 = evaluate_vault(sys_obj, vault)
        rows.append({"model": label, "arm": "External_SeparateVerifier", "seed": seed, "generation": 0, **ev0, "pass_rate": 1.0, "sec_per_gen": 0.0, "peak_vram_mb": peak_mb})
        pd.DataFrame(rows).to_csv(csv_path, index=False)

        for gen in tqdm(range(1, 6), desc=f"{label} ExternalVerifier s{seed}"):
            t0 = time.time()
            buf, att = [], 0
            while len(buf) < args.n_train and att < args.n_train * 12:
                qs = [random.choice(pool)["question"] for _ in range(16)]
                gs = sys_obj.generate_batch([fmt_qa(q) for q in qs], batch_size=16)
                scs = sys_obj.score_pairs([fmt_audit(q, g) for q, g in zip(qs, gs)], batch_size=16)
                for q, g, s in zip(qs, gs, scs):
                    att += 1
                    if not is_trivial(g) and s >= args.tau:
                        buf.append((q, g))
                        if len(buf) >= args.n_train:
                            break
            pr = round(len(buf) / max(att, 1), 4)
            if buf:
                train_gen_epoch(sys_obj, buf, batch_size=8)
            ev = evaluate_vault(sys_obj, vault)
            sec = round(time.time() - t0, 2)
            rows.append({"model": label, "arm": "External_SeparateVerifier", "seed": seed, "generation": gen, **ev, "pass_rate": pr, "sec_per_gen": sec, "peak_vram_mb": peak_mb})
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            print(f"  [{label} | External | s{seed} | Gen {gen}] f1={ev['f1']:.4f} ppl={ev['vault_ppl']:.2f} len={ev['mean_length']:.2f} pass={pr:.3f} ({sec}s)", flush=True)

    bundle = os.path.join(args.output_dir, f"external_verifier_{args.model}_bundle.zip")
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path, arcname=os.path.basename(csv_path))
    print(f"[DONE] Saved bundle: {bundle}", flush=True)


if __name__ == "__main__":
    main()
