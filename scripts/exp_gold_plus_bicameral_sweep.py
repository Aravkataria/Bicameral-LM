"""
================================================================================
Bicameral-LM: Sequential 0.5B -> 7B Gold Mix (50%) + Bicameral-LM Experiment
================================================================================
Runs Qwen/Qwen2.5-0.5B-Instruct first, frees GPU memory, saves an intermediate
bundle, and then immediately runs Qwen/Qwen2.5-7B-Instruct on the exact same
protocol (N_train=25: 12 gold + 13 synthetic, G=5, 3 seeds [41, 42, 43]).

Directly compares on identical, non-overlapping splits:
  - Gold_Mix_50_Unfiltered : 12 human + 13 non-trivial unfiltered drafts
  - Gold_Plus_Bicameral    : 12 human + 13 Chamber-2-filtered synthetic drafts

Fixes vs. v1 (exp_gold_plus_bicameral_7b.py):
  1. Sequential 0.5B -> 7B execution with clean VRAM teardown and mid-run zip.
  2. Seeded calibration with held-out validation AUROC, pass-rate logging, and
     saved auditor checkpoints for exact crash-resume.
  3. Zero prompt duplication and zero overlap between gold & synthetic halves.
  4. Strict volume equalization (N_train=25): logs n_admitted, n_fallback, and
     buf_size; retries trivial drafts; warns & fills with highest-scoring
     rejected non-trivial drafts if Chamber 2 accepts < 13 within max_attempts.
  5. Logs elapsed_sec, syn_mean_len, and peak_gpu0_mb per generation.

Usage on Kaggle (T4 x2):
  !python /kaggle/working/exp_gold_plus_bicameral_sweep.py --tasks squad gsm8k

Quick local check (0.5B only):
  python scripts/exp_gold_plus_bicameral_sweep.py --models 0.5b --tasks squad --seeds 41 --gens 2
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

MODEL_MAP = {
    "0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
    "1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "3b": "Qwen/Qwen2.5-3B-Instruct",
    "7b": "Qwen/Qwen2.5-7B-Instruct",
}

# Validate bitsandbytes only when 4-bit loading is likely needed (7b/3b without --no_4bit)
def _check_bnb():
    try:
        ver = importlib.metadata.version("bitsandbytes")
        parts = tuple(int(x) for x in ver.split(".")[:3] if x.isdigit())
        if parts < (0, 46, 1):
            raise RuntimeError(
                f"bitsandbytes {ver} < 0.46.1. Run `!pip install -q -U bitsandbytes>=0.46.1`."
            )
    except importlib.metadata.PackageNotFoundError:
        raise RuntimeError(
            "bitsandbytes not installed. Run `!pip install -q -U bitsandbytes>=0.46.1`."
        )


import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model


# ------------------------------------------------------------------------------
# Metrics & formatting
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
    for m in ["\nQuestion:", "\nUser:", "<|im_end|>", "<|endoftext|>"]:
        if m in text:
            text = text.split(m)[0]
    return text.strip()


def is_trivial(text: str) -> bool:
    c = text.strip().lower()
    return not c or c in {"none", "null", "n/a", "na", "unknown"}


def compute_auroc(labels: List[int], scores: List[float]) -> float:
    """Pure-numpy Mann-Whitney U AUROC (no sklearn dependency)."""
    y = np.asarray(labels, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    # Average ranks for ties
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    pos_rank_sum = ranks[y == 1].sum()
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return round(float(auc), 4)


def fmt_squad(q: str) -> str:
    return f"Question: {q}\nAnswer:"


def fmt_audit_squad(q: str, a: str) -> str:
    return f"Question: {q}\nProposed Answer: {a}"


def fmt_gsm8k(q: str) -> str:
    return f"Question: {q}\nSolution:"


def fmt_audit_gsm8k(q: str, a: str) -> str:
    return f"Question: {q}\nProposed Solution: {a}"


# ------------------------------------------------------------------------------
# Datasets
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
        [x for a in arts[n1:n2] for x in a][:n_calib],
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
            out.append(
                {
                    "question": split[i]["question"].strip(),
                    "answer": c,
                    "gold_num": extract_final_num(c),
                }
            )
        return out

    return (
        _pack(ds["test"], te_idx[:n_vault]),
        _pack(ds["train"], tr_idx[:n_calib]),
        _pack(ds["train"], tr_idx[n_calib:n_calib + n_pool]),
    )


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
# Model wrapper
# ------------------------------------------------------------------------------
class BicameralHybrid:
    def __init__(self, model_id: str, model_tag: str, use_4bit: bool = True):
        self.model_id = model_id
        self.model_tag = model_tag
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        has_cuda = torch.cuda.is_available()
        # Use native fp16/bf16 for 0.5B (faster & cleaner); 4-bit NF4 for larger models when requested.
        effective_4bit = use_4bit and has_cuda and (model_tag != "0.5b")
        if effective_4bit:
            _check_bnb()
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
            dtype = (
                torch.bfloat16
                if (has_cuda and torch.cuda.is_bf16_supported())
                else (torch.float16 if has_cuda else torch.float32)
            )
            dev_map = {"": 0} if (has_cuda and model_tag == "0.5b") else ("auto" if has_cuda else None)
            base = AutoModelForCausalLM.from_pretrained(
                model_id, dtype=dtype, device_map=dev_map
            )
            if dev_map is None:
                base = base.to("cpu")

        base.config.use_cache = True
        self.num_layers = int(base.config.num_hidden_layers)
        self.split_idx = self.num_layers // 2
        self.hidden_size = int(base.config.hidden_size)
        self.quant_mode = "nf4-4bit" if effective_4bit else str(dtype).replace("torch.", "")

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
        self.peft_model.add_adapter(
            "auditor",
            LoraConfig(
                r=8,
                lora_alpha=16,
                target_modules=["q_proj", "v_proj"],
                lora_dropout=0.05,
                layers_to_transform=list(range(self.split_idx, self.num_layers)),
                task_type="CAUSAL_LM",
            ),
        )
        self.peft_model.set_adapter("generator")
        self.head_dev = self._norm().weight.device
        self.head = nn.Sequential(
            nn.Linear(self.hidden_size, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        ).to(device=self.head_dev, dtype=torch.float32)

        self.init_dir = os.path.join(
            tempfile.gettempdir(), f"init_gh_{model_tag}_{os.getpid()}"
        )
        os.makedirs(self.init_dir, exist_ok=True)
        self.peft_model.save_pretrained(
            self.init_dir, selected_adapters=["generator", "auditor"]
        )
        self.init_head = {k: v.detach().cpu().clone() for k, v in self.head.state_dict().items()}

    def cleanup(self):
        shutil.rmtree(self.init_dir, ignore_errors=True)
        del self.peft_model, self.head, self.tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def reset_gen(self):
        self.peft_model.load_adapter(
            os.path.join(self.init_dir, "generator"), adapter_name="generator", is_trainable=True
        )
        self.peft_model.set_adapter("generator")

    def reset_aud(self):
        self.peft_model.load_adapter(
            os.path.join(self.init_dir, "auditor"), adapter_name="auditor", is_trainable=True
        )
        self.head.load_state_dict({k: v.to(self.head_dev) for k, v in self.init_head.items()})
        self.peft_model.set_adapter("generator")

    def save_auditor(self, ckpt_dir: str):
        os.makedirs(ckpt_dir, exist_ok=True)
        self.peft_model.save_pretrained(ckpt_dir, selected_adapters=["auditor"])
        torch.save(
            {k: v.detach().cpu() for k, v in self.head.state_dict().items()},
            os.path.join(ckpt_dir, "head.pt"),
        )

    def load_auditor(self, ckpt_dir: str) -> bool:
        aud_p = os.path.join(ckpt_dir, "auditor")
        head_p = os.path.join(ckpt_dir, "head.pt")
        if os.path.isdir(aud_p) and os.path.isfile(head_p):
            self.peft_model.load_adapter(aud_p, adapter_name="auditor", is_trainable=False)
            state = torch.load(head_p, map_location=self.head_dev, weights_only=True)
            self.head.load_state_dict(state)
            self.peft_model.set_adapter("generator")
            return True
        return False

    def _layers(self):
        return self.peft_model.base_model.model.model.layers

    def _embed(self):
        return self.peft_model.base_model.model.model.embed_tokens

    def _norm(self):
        return self.peft_model.base_model.model.model.norm

    def _rotary(self):
        return getattr(self.peft_model.base_model.model.model, "rotary_emb", None)

    @staticmethod
    def _move_pe(pe, dev):
        if pe is None:
            return None
        return tuple(t.to(dev) for t in pe) if isinstance(pe, tuple) else pe.to(dev)

    def forward_c2(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        bsz, seqlen = input_ids.shape
        emb_dev = self._embed().weight.device
        pos_ids = torch.arange(seqlen, device=emb_dev).unsqueeze(0).expand(bsz, -1)
        with torch.no_grad():
            with self.peft_model.disable_adapter():
                h = self._embed()(input_ids.to(emb_dev))
                rot = self._rotary()
                pos_emb = rot(h, pos_ids) if rot is not None else None
                neg_inf = torch.finfo(h.dtype).min
                causal = torch.triu(
                    torch.full((seqlen, seqlen), neg_inf, device=emb_dev, dtype=h.dtype),
                    diagonal=1,
                ).unsqueeze(0).unsqueeze(0)
                mask = causal.masked_fill(
                    attention_mask.to(emb_dev)[:, None, None, :] == 0, neg_inf
                )
                for layer in self._layers()[:self.split_idx]:
                    ldev = next(layer.parameters()).device
                    out = layer(
                        h.to(ldev),
                        attention_mask=mask.to(ldev),
                        position_ids=pos_ids.to(ldev),
                        position_embeddings=self._move_pe(pos_emb, ldev),
                    )
                    h = out[0] if isinstance(out, tuple) else out
        h_cal = h.detach()
        self.peft_model.set_adapter("auditor")
        try:
            for layer in self._layers()[self.split_idx:]:
                ldev = next(layer.parameters()).device
                out = layer(
                    h_cal.to(ldev),
                    attention_mask=mask.to(ldev),
                    position_ids=pos_ids.to(ldev),
                    position_embeddings=self._move_pe(pos_emb, ldev),
                )
                h_cal = out[0] if isinstance(out, tuple) else out
            norm_dev = self._norm().weight.device
            h_cal = self._norm()(h_cal.to(norm_dev))
            m = attention_mask.to(norm_dev).unsqueeze(-1).to(h_cal.dtype)
            pooled = (h_cal * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            return self.head(pooled.to(device=self.head_dev, dtype=torch.float32)).squeeze(-1)
        finally:
            self.peft_model.set_adapter("generator")

    @torch.inference_mode()
    def gen_batch(self, prompts: List[str], bs: int = 24, max_new: int = 24, max_p: int = 192) -> List[str]:
        self.peft_model.set_adapter("generator")
        self.tokenizer.padding_side = "left"
        dev = self._embed().weight.device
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
            outs.extend(
                sanitize(self.tokenizer.decode(seq, skip_special_tokens=True))
                for seq in gen[:, pl:]
            )
        return outs

    @torch.inference_mode()
    def score_batch(self, texts: List[str], bs: int = 16, max_len: int = 256) -> List[float]:
        self.tokenizer.padding_side = "left"
        sc = []
        for i in range(0, len(texts), bs):
            tok = self.tokenizer(
                texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=max_len
            )
            sc.extend(
                torch.sigmoid(self.forward_c2(tok["input_ids"], tok["attention_mask"]))
                .float()
                .cpu()
                .tolist()
            )
        return sc

    def calib(self, pairs: List[Tuple[str, int]], epochs: int = 3, bs: int = 16, max_len: int = 256):
        self.reset_aud()
        self.tokenizer.padding_side = "left"
        params = [p for n, p in self.peft_model.named_parameters() if "auditor" in n and p.requires_grad]
        opt = torch.optim.AdamW(params + list(self.head.parameters()), lr=2e-4)
        bce = nn.BCEWithLogitsLoss()
        for _ in range(epochs):
            random.shuffle(pairs)
            for i in range(0, len(pairs), bs):
                ch = pairs[i:i + bs]
                tok = self.tokenizer(
                    [c[0] for c in ch],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                )
                y = torch.tensor([c[1] for c in ch], dtype=torch.float32, device=self.head_dev)
                opt.zero_grad(set_to_none=True)
                bce(self.forward_c2(tok["input_ids"], tok["attention_mask"]), y).backward()
                opt.step()

    def train_epoch(self, buf: List[Tuple[str, str]], fmt_fn, bs: int = 8, max_len: int = 256):
        self.peft_model.set_adapter("generator")
        opt = torch.optim.AdamW(
            [p for n, p in self.peft_model.named_parameters() if "generator" in n and p.requires_grad],
            lr=2e-4,
        )
        dev = self._embed().weight.device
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
    def eval_task(self, vault: List[Dict], task: str, bs: int = 16, max_new: int = 24, max_len: int = 256) -> Dict:
        fmt = fmt_squad if task == "squad" else fmt_gsm8k
        max_p = 192 if task == "squad" else 256
        gens = self.gen_batch([fmt(x["question"]) for x in vault], bs=bs, max_new=max_new, max_p=max_p)
        lens = [len(g.split()) for g in gens]
        if task == "squad":
            score = float(np.mean([compute_token_f1(g, x["answer"]) for g, x in zip(gens, vault)]))
            metric_name = "f1"
            sub = [(x["question"], x["answer"]) for x in vault[:150]]
        else:
            score = float(
                np.mean(
                    [
                        float(extract_final_num(g) == x["gold_num"] and x["gold_num"] is not None)
                        for g, x in zip(gens, vault)
                    ]
                )
            )
            metric_name = "acc"
            sub = [(x["question"], x["answer"]) for x in vault]

        dev = self._embed().weight.device
        nll, toks = 0.0, 0
        for i in range(0, len(sub), 8):
            b = _collate_masked(self.tokenizer, sub[i:i + 8], fmt, max_len=max_len)
            if b is None:
                continue
            ids, attn, lab = b
            nt = int((lab != -100).sum().item())
            if nt == 0:
                continue
            loss_val = float(
                self.peft_model(
                    input_ids=ids.to(dev), attention_mask=attn.to(dev), labels=lab.to(dev)
                ).loss.item()
            )
            nll += loss_val * nt
            toks += nt
        return {
            metric_name: round(score, 4),
            "vault_ppl": round(math.exp(min(nll / max(toks, 1), 20.0)), 2),
            "mean_length": round(float(np.mean(lens)), 2),
        }


# ------------------------------------------------------------------------------
# Candidate stream (no duplicates, no overlap with gold_items)
# ------------------------------------------------------------------------------
class CandidateStream:
    def __init__(self, pool: List[Dict], excluded_questions: set):
        self.base = [x for x in pool if x["question"] not in excluded_questions]
        if not self.base:
            self.base = list(pool)
        self.queue: List[Dict] = []
        self._refill()

    def _refill(self):
        chunk = list(self.base)
        random.shuffle(chunk)
        self.queue.extend(chunk)

    def take(self, n: int) -> List[Dict]:
        while len(self.queue) < n:
            self._refill()
        out = self.queue[:n]
        self.queue = self.queue[n:]
        return out


# ------------------------------------------------------------------------------
# Task runner
# ------------------------------------------------------------------------------
def run_task(
    w: BicameralHybrid,
    task: str,
    out_dir: str,
    tau: float,
    seeds: List[int],
    n_gens: int,
    n_gold: int = 12,
    n_syn: int = 13,
    calib_seed: int = 42,
    max_attempts: int = 208,
) -> List[str]:
    print(
        f"\n================ Gold + Bicameral ({w.model_tag.upper()} | {task.upper()} | {w.quant_mode}) ================",
        flush=True,
    )
    csv_p = os.path.join(out_dir, f"gold_plus_bicameral_{w.model_tag}_{task}.csv")
    calib_json_p = os.path.join(out_dir, f"gold_plus_bicameral_{w.model_tag}_{task}_calib.json")
    ckpt_dir = os.path.join(out_dir, "checkpoints", f"{w.model_tag}_{task}")

    rows = pd.read_csv(csv_p).to_dict("records") if os.path.exists(csv_p) else []
    done = {(r["arm"], int(r["seed"]), int(r["generation"])) for r in rows}

    if task == "squad":
        vault, calib, pool = load_squad(seed=calib_seed)
        fmt, fmt_a, max_new, max_len = fmt_squad, fmt_audit_squad, 24, 256
        gen_bs = 32 if w.model_tag == "0.5b" else 24
        tr_bs = 8
        sc_bs = 32 if w.model_tag == "0.5b" else 16
        max_p = 192
    else:
        vault, calib, pool = load_gsm8k(seed=calib_seed)
        fmt, fmt_a, max_new, max_len = fmt_gsm8k, fmt_audit_gsm8k, 192, 384
        gen_bs = 24 if w.model_tag == "0.5b" else 16
        tr_bs = 4
        sc_bs = 16 if w.model_tag == "0.5b" else 8
        max_p = 256

    # Deterministic train/val split for calibration
    calib_split = list(calib)
    random.Random(calib_seed).shuffle(calib_split)
    n_val = max(30, len(calib_split) // 5)
    calib_val = calib_split[:n_val]
    calib_tr = calib_split[n_val:]

    # Calibrate once (or reload exact saved auditor checkpoint on resume)
    if os.path.exists(calib_json_p) and w.load_auditor(ckpt_dir):
        calib_diag = json.load(open(calib_json_p, "r", encoding="utf-8"))
        print(f"  [Calib] Resumed saved auditor checkpoint: {calib_diag}", flush=True)
    else:
        random.seed(calib_seed)
        np.random.seed(calib_seed)
        torch.manual_seed(calib_seed)
        w.reset_gen()
        t_c0 = time.time()
        tr_negs = w.gen_batch([fmt(x["question"]) for x in calib_tr], bs=gen_bs, max_new=max_new, max_p=max_p)
        tr_pairs = [(fmt_a(x["question"], x["answer"]), 1) for x in calib_tr] + [
            (fmt_a(x["question"], n), 0)
            for x, n in zip(calib_tr, tr_negs)
            if not is_trivial(n) and normalize_answer(n) != normalize_answer(x["answer"])
        ]
        w.calib(tr_pairs, epochs=3, bs=sc_bs, max_len=max_len)

        val_negs = w.gen_batch([fmt(x["question"]) for x in calib_val], bs=gen_bs, max_new=max_new, max_p=max_p)
        val_pos_txt = [fmt_a(x["question"], x["answer"]) for x in calib_val]
        val_neg_txt = [
            fmt_a(x["question"], n)
            for x, n in zip(calib_val, val_negs)
            if not is_trivial(n) and normalize_answer(n) != normalize_answer(x["answer"])
        ]
        val_pos_sc = w.score_batch(val_pos_txt, bs=sc_bs, max_len=max_len)
        val_neg_sc = w.score_batch(val_neg_txt, bs=sc_bs, max_len=max_len)
        val_labels = [1] * len(val_pos_sc) + [0] * len(val_neg_sc)
        val_scores = val_pos_sc + val_neg_sc
        val_len = [len(x["answer"].split()) for x in calib_val] + [
            len(n.split())
            for x, n in zip(calib_val, val_negs)
            if not is_trivial(n) and normalize_answer(n) != normalize_answer(x["answer"])
        ]

        calib_diag = {
            "model_tag": w.model_tag,
            "model_id": w.model_id,
            "task": task,
            "quant_mode": w.quant_mode,
            "tau": tau,
            "calib_seed": calib_seed,
            "n_tr_pairs": len(tr_pairs),
            "val_neural_auroc": compute_auroc(val_labels, val_scores),
            "val_length_auroc": compute_auroc(val_labels, [-l for l in val_len]),
            "val_pos_mean": round(float(np.mean(val_pos_sc)), 4) if val_pos_sc else None,
            "val_neg_mean": round(float(np.mean(val_neg_sc)), 4) if val_neg_sc else None,
            "val_pos_pass_rate": round(float(np.mean([s >= tau for s in val_pos_sc])), 4) if val_pos_sc else None,
            "val_neg_pass_rate": round(float(np.mean([s >= tau for s in val_neg_sc])), 4) if val_neg_sc else None,
            "calib_sec": round(time.time() - t_c0, 1),
        }
        w.save_auditor(ckpt_dir)
        json.dump(calib_diag, open(calib_json_p, "w", encoding="utf-8"), indent=2)
        print(f"  [Calib] {calib_diag}", flush=True)

    # Check if all rows already done
    arms = ["Gold_Mix_50_Unfiltered", "Gold_Plus_Bicameral"]
    for arm in arms:
        for seed in seeds:
            if all((arm, seed, g) in done for g in range(n_gens + 1)):
                continue
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            w.reset_gen()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(0)

            if (arm, seed, 0) not in done:
                t0 = time.time()
                ev0 = w.eval_task(vault, task, bs=gen_bs, max_new=max_new, max_len=max_len)
                rows.append(
                    {
                        "model_tag": w.model_tag,
                        "task": task,
                        "arm": arm,
                        "seed": seed,
                        "generation": 0,
                        **ev0,
                        "syn_pass_rate": 1.0,
                        "n_gold": 0,
                        "n_admitted": 0,
                        "n_fallback": 0,
                        "buf_size": 0,
                        "syn_mean_len": 0.0,
                        "elapsed_sec": round(time.time() - t0, 1),
                        "peak_gpu0_mb": round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 1)
                        if torch.cuda.is_available()
                        else 0.0,
                    }
                )
                pd.DataFrame(rows).to_csv(csv_p, index=False)

            for gen in tqdm(range(1, n_gens + 1), desc=f"{w.model_tag} {task} {arm} s{seed}"):
                if (arm, seed, gen) in done:
                    continue
                t0 = time.time()
                gold_items = random.sample(pool, n_gold)
                gold_qs = {x["question"] for x in gold_items}
                gold_buf = [(x["question"], x["answer"]) for x in gold_items]
                stream = CandidateStream(pool, excluded_questions=gold_qs)

                if arm == "Gold_Plus_Bicameral":
                    filt: List[Tuple[str, str]] = []
                    rejected_scored: List[Tuple[float, str, str]] = []
                    att = 0
                    while len(filt) < n_syn and att < max_attempts:
                        batch_n = min(gen_bs, max_attempts - att)
                        its = stream.take(batch_n)
                        gs = w.gen_batch(
                            [fmt(x["question"]) for x in its],
                            bs=gen_bs,
                            max_new=max_new,
                            max_p=max_p,
                        )
                        scs = w.score_batch(
                            [fmt_a(x["question"], g) for x, g in zip(its, gs)],
                            bs=sc_bs,
                            max_len=max_len,
                        )
                        for x, g, sc in zip(its, gs, scs):
                            att += 1
                            if is_trivial(g):
                                continue
                            if sc >= tau:
                                filt.append((x["question"], g))
                                if len(filt) >= n_syn:
                                    break
                            else:
                                rejected_scored.append((sc, x["question"], g))

                    n_admitted = len(filt)
                    pr = round(n_admitted / max(att, 1), 4)
                    n_fallback = 0
                    if len(filt) < n_syn and rejected_scored:
                        rejected_scored.sort(key=lambda t: t[0], reverse=True)
                        need = n_syn - len(filt)
                        for _, q_fb, g_fb in rejected_scored[:need]:
                            filt.append((q_fb, g_fb))
                            n_fallback += 1
                        print(
                            f"  [WARN] {w.model_tag} {task} s{seed} g{gen}: admitted {n_admitted}/{n_syn} "
                            f"in {att} attempts (pass={pr:.3f}); filled {n_fallback} via top-scored fallback.",
                            flush=True,
                        )
                    syn_only = filt
                else:
                    syn_only = []
                    att = 0
                    while len(syn_only) < n_syn and att < max_attempts:
                        need = n_syn - len(syn_only)
                        batch_n = min(max(need, 1), gen_bs, max_attempts - att)
                        its = stream.take(batch_n)
                        gs = w.gen_batch(
                            [fmt(x["question"]) for x in its],
                            bs=gen_bs,
                            max_new=max_new,
                            max_p=max_p,
                        )
                        for x, g in zip(its, gs):
                            att += 1
                            if not is_trivial(g):
                                syn_only.append((x["question"], g))
                                if len(syn_only) >= n_syn:
                                    break
                    n_admitted = len(syn_only)
                    n_fallback = 0
                    pr = round(n_admitted / max(att, 1), 4)

                buf = gold_buf + syn_only
                syn_mean_len = round(float(np.mean([len(g.split()) for _, g in syn_only])), 2) if syn_only else 0.0

                w.train_epoch(buf, fmt, bs=tr_bs, max_len=max_len)
                ev = w.eval_task(vault, task, bs=gen_bs, max_new=max_new, max_len=max_len)
                peak_mb = (
                    round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 1)
                    if torch.cuda.is_available()
                    else 0.0
                )
                row = {
                    "model_tag": w.model_tag,
                    "task": task,
                    "arm": arm,
                    "seed": seed,
                    "generation": gen,
                    **ev,
                    "syn_pass_rate": pr,
                    "n_gold": len(gold_buf),
                    "n_admitted": n_admitted,
                    "n_fallback": n_fallback,
                    "buf_size": len(buf),
                    "syn_mean_len": syn_mean_len,
                    "elapsed_sec": round(time.time() - t0, 1),
                    "peak_gpu0_mb": peak_mb,
                }
                rows.append(row)
                pd.DataFrame(rows).to_csv(csv_p, index=False)
                print(
                    f"  [{w.model_tag} | {task} | {arm} | s{seed} | Gen {gen}] "
                    f"{ev} pass={pr:.3f} buf={len(buf)} (adm={n_admitted}, fb={n_fallback}) "
                    f"t={row['elapsed_sec']}s",
                    flush=True,
                )

    return [csv_p, calib_json_p]


def write_bundle(out_dir: str, produced: List[str], name: str = "gold_plus_bicameral_sweep_bundle.zip") -> str:
    bundle = os.path.join(out_dir, name)
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(set(produced)):
            if os.path.exists(p):
                zf.write(p, arcname=os.path.basename(p))
    print(f"[BUNDLE] Updated {bundle} ({len(set(produced))} files)", flush=True)
    return bundle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", choices=list(MODEL_MAP.keys()), default=["0.5b", "7b"])
    ap.add_argument("--tasks", nargs="+", choices=["squad", "gsm8k"], default=["squad", "gsm8k"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
    ap.add_argument("--gens", type=int, default=5)
    ap.add_argument("--tau", type=float, default=0.55)
    ap.add_argument("--calib_seed", type=int, default=42)
    ap.add_argument("--output_dir", default="/kaggle/working/results_gold_plus_bicam_sweep")
    ap.add_argument("--no_4bit", action="store_true")
    args, _ = ap.parse_known_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print(
        f"=== Gold Mix + Bicameral-LM Sequential Sweep ===\n"
        f"  Models : {args.models}\n"
        f"  Tasks  : {args.tasks}\n"
        f"  Seeds  : {args.seeds}\n"
        f"  Gens   : {args.gens}\n"
        f"  Tau    : {args.tau}\n"
        f"  OutDir : {args.output_dir}",
        flush=True,
    )

    produced: List[str] = []
    for tag in args.models:
        model_id = MODEL_MAP[tag]
        print(f"\n>>> STARTING MODEL: {tag} ({model_id}) <<<", flush=True)
        t_m0 = time.time()
        w = BicameralHybrid(model_id=model_id, model_tag=tag, use_4bit=not args.no_4bit)
        try:
            for task in args.tasks:
                produced.extend(
                    run_task(
                        w,
                        task=task,
                        out_dir=args.output_dir,
                        tau=args.tau,
                        seeds=args.seeds,
                        n_gens=args.gens,
                        calib_seed=args.calib_seed,
                    )
                )
        finally:
            w.cleanup()
        write_bundle(args.output_dir, produced)
        print(f"<<< FINISHED MODEL: {tag} in {(time.time() - t_m0) / 60:.1f} min >>>", flush=True)

    print("\n[ALL DONE]", flush=True)


if __name__ == "__main__":
    main()
