"""
================================================================================
Bicameral-LM — Master Batch 2 (Single Non-Stop, Resume-Safe Kaggle Script)
================================================================================
Runs up to 5 high-impact reviewer-proofing stages sequentially with per-row CSV
resume and auto-zipped output bundle:
  1. oracle7b   : 7B Oracle Filter Seed 41 (Gen 0-5) — closes n=2 hole (App. E)
  2. lsplit05b  : Qwen2.5-0.5B L_split sweep (L/4=6, L/2=12, 3L/4=18; 3 seeds)
  3. n100_7b    : Qwen2.5-7B Larger Buffer N_train=100 (Baseline vs Bicameral; 3s)
  4. seeds_7b   : Qwen2.5-7B Seed Bump s44,s45 (Baseline vs Bicameral; 3->5 seeds)
  5. xsum7b     : 3rd Task XSum Summarization at 7B (pure-Python ROUGE-L; 3 seeds)

Run ALL 5 non-stop (~3 hrs on GPU T4 x2, use Save Version -> Save & Run All):
  !python /kaggle/working/kaggle_master_batch2.py

Or split across 2 Kaggle accounts (~1.5 hrs each):
  Account A: !python /kaggle/working/kaggle_master_batch2.py --stages oracle7b lsplit05b n100_7b
  Account B: !python /kaggle/working/kaggle_master_batch2.py --stages seeds_7b xsum7b
================================================================================
"""

import os
import re
import gc
import sys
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


# ------------------------------------------------------------------------------
# Metrics & Text Utilities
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
    """Pure-Python LCS ROUGE-L F1 (zero extra pip dependencies)."""
    a = normalize_answer(pred).split()[:80]
    b = normalize_answer(ref).split()[:80]
    if not a or not b:
        return 0.0
    dp = [0] * (len(b) + 1)
    for tok in a:
        prev = 0
        for j, rtok in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev + 1 if tok == rtok else max(dp[j], dp[j - 1])
            prev = cur
    lcs = dp[-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(a), lcs / len(b)
    return round(2.0 * p * r / (p + r), 4)


def sanitize(text: str) -> str:
    for m in ["\nQuestion:", "\nArticle:", "\nSummary:", "\nUser:", "<|im_end|>", "<|endoftext|>"]:
        if m in text:
            text = text.split(m)[0]
    return text.strip()


def is_trivial(text: str) -> bool:
    c = text.strip().lower()
    return not c or c in {"none", "null", "n/a", "na", "unknown"}


def fmt_qa(q: str) -> str:
    return f"Question: {q}\nAnswer:"


def fmt_audit_qa(q: str, a: str) -> str:
    return f"Question: {q}\nProposed Answer: {a}"


def fmt_xsum(doc: str) -> str:
    return f"Article: {doc[:900]}\nSummary:"


def fmt_audit_xsum(doc: str, s: str) -> str:
    return f"Article: {doc[:600]}\nProposed Summary: {s}"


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


def load_xsum_splits(seed: int = 42, n_vault: int = 120, n_calib: int = 240, n_pool: int = 300):
    from datasets import load_dataset
    ds = load_dataset("EdinburghNLP/xsum")
    rng = random.Random(seed)
    tr_idx = list(range(len(ds["train"]))); rng.shuffle(tr_idx)
    va_idx = list(range(len(ds["validation"]))); rng.shuffle(va_idx)
    calib = [{"doc": ds["train"][i]["document"].strip(), "gold": ds["train"][i]["summary"].strip()} for i in tr_idx[:n_calib]]
    pool = [{"doc": ds["train"][i]["document"].strip(), "gold": ds["train"][i]["summary"].strip()} for i in tr_idx[n_calib:n_calib + n_pool]]
    vault = [{"doc": ds["validation"][i]["document"].strip(), "gold": ds["validation"][i]["summary"].strip()} for i in va_idx[:n_vault]]
    return vault, calib, pool


# ------------------------------------------------------------------------------
# Zero-Copy Bicameral Wrapper
# ------------------------------------------------------------------------------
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


class BicameralFast:
    def __init__(self, model_id: str, split_idx: int | None = None, use_4bit: bool = True):
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        if use_4bit:
            bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
            base = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto")
        else:
            dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
            base = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map="auto")

        base.config.use_cache = True
        self.num_layers = int(base.config.num_hidden_layers)
        self.split_idx = int(split_idx) if split_idx is not None else self.num_layers // 2
        self.hidden_size = int(base.config.hidden_size)

        gen_lora = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.05, task_type="CAUSAL_LM")
        self.peft_model = get_peft_model(base, gen_lora, adapter_name="generator")
        aud_lora = LoraConfig(
            r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.05,
            layers_to_transform=list(range(self.split_idx, self.num_layers)), task_type="CAUSAL_LM",
        )
        self.peft_model.add_adapter("auditor", aud_lora)
        self.peft_model.set_adapter("generator")

        self.head_dev = self._norm().weight.device
        self.head = self._make_head()
        self.init_dir = os.path.join(tempfile.gettempdir(), f"init_mb2_{self.split_idx}_{abs(hash(model_id))}")
        self.peft_model.save_pretrained(self.init_dir, selected_adapters=["generator", "auditor"])
        self.init_head_state = {k: v.detach().cpu().clone() for k, v in self.head.state_dict().items()}

    def _make_head(self):
        return nn.Sequential(
            nn.Linear(self.hidden_size, 256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1),
        ).to(device=self.head_dev, dtype=torch.float32)

    def reset_generator(self):
        self.peft_model.load_adapter(os.path.join(self.init_dir, "generator"), adapter_name="generator", is_trainable=True)
        self.peft_model.set_adapter("generator")

    def reset_auditor(self):
        self.peft_model.load_adapter(os.path.join(self.init_dir, "auditor"), adapter_name="auditor", is_trainable=True)
        self.head.load_state_dict({k: v.to(self.head_dev) for k, v in self.init_head_state.items()})
        self.peft_model.set_adapter("generator")

    def _layers(self): return self.peft_model.base_model.model.model.layers
    def _embed(self): return self.peft_model.base_model.model.model.embed_tokens
    def _norm(self): return self.peft_model.base_model.model.model.norm
    def _rotary(self): return getattr(self.peft_model.base_model.model.model, "rotary_emb", None)

    @staticmethod
    def _move_pe(pe, dev):
        if pe is None: return None
        return tuple(t.to(dev) for t in pe) if isinstance(pe, tuple) else pe.to(dev)

    def forward_chamber_2(self, input_ids, attention_mask):
        bsz, seqlen = input_ids.shape
        emb_dev = self._embed().weight.device
        pos_ids = torch.arange(seqlen, device=emb_dev).unsqueeze(0).expand(bsz, -1)
        with torch.no_grad():
            with self.peft_model.disable_adapter():
                h = self._embed()(input_ids.to(emb_dev))
                rot = self._rotary()
                pos_emb = rot(h, pos_ids) if rot is not None else None
                neg_inf = torch.finfo(h.dtype).min
                causal = torch.triu(torch.full((seqlen, seqlen), neg_inf, device=emb_dev, dtype=h.dtype), diagonal=1).unsqueeze(0).unsqueeze(0)
                mask = causal.masked_fill(attention_mask.to(emb_dev)[:, None, None, :] == 0, neg_inf)
                for layer in self._layers()[:self.split_idx]:
                    ldev = next(layer.parameters()).device
                    out = layer(h.to(ldev), attention_mask=mask.to(ldev), position_ids=pos_ids.to(ldev), position_embeddings=self._move_pe(pos_emb, ldev))
                    h = out[0] if isinstance(out, tuple) else out
        h_cal = h.detach()
        self.peft_model.set_adapter("auditor")
        try:
            for layer in self._layers()[self.split_idx:]:
                ldev = next(layer.parameters()).device
                out = layer(h_cal.to(ldev), attention_mask=mask.to(ldev), position_ids=pos_ids.to(ldev), position_embeddings=self._move_pe(pos_emb, ldev))
                h_cal = out[0] if isinstance(out, tuple) else out
            norm_dev = self._norm().weight.device
            h_cal = self._norm()(h_cal.to(norm_dev))
            m = attention_mask.to(norm_dev).unsqueeze(-1).to(h_cal.dtype)
            pooled = (h_cal * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            return self.head(pooled.to(device=self.head_dev, dtype=torch.float32)).squeeze(-1)
        finally:
            self.peft_model.set_adapter("generator")

    @torch.inference_mode()
    def generate_batch(self, prompts, batch_size=24, max_new_tokens=24, max_prompt_len=192):
        self.peft_model.set_adapter("generator")
        self.tokenizer.padding_side = "left"
        dev = self._embed().weight.device
        outs = []
        for i in range(0, len(prompts), batch_size):
            tok = self.tokenizer(prompts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=max_prompt_len)
            gen = self.peft_model.generate(
                input_ids=tok["input_ids"].to(dev), attention_mask=tok["attention_mask"].to(dev),
                max_new_tokens=max_new_tokens, do_sample=True, temperature=0.7, top_p=0.9,
                pad_token_id=self.tokenizer.pad_token_id, use_cache=True,
            )
            pl = tok["input_ids"].shape[1]
            outs.extend(sanitize(self.tokenizer.decode(seq, skip_special_tokens=True)) for seq in gen[:, pl:])
        return outs

    @torch.inference_mode()
    def score_pairs(self, texts, batch_size=16, max_len=256):
        self.tokenizer.padding_side = "left"
        sc = []
        for i in range(0, len(texts), batch_size):
            tok = self.tokenizer(texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=max_len)
            sc.extend(torch.sigmoid(self.forward_chamber_2(tok["input_ids"], tok["attention_mask"])).float().cpu().tolist())
        return sc

    def calibrate_auditor(self, pairs: List[Tuple[str, int]], epochs=3, batch_size=16, max_len=256):
        self.reset_auditor()
        self.tokenizer.padding_side = "left"
        params = [p for n, p in self.peft_model.named_parameters() if "auditor" in n and p.requires_grad]
        opt = torch.optim.AdamW(params + list(self.head.parameters()), lr=2e-4)
        bce = nn.BCEWithLogitsLoss()
        for _ in range(epochs):
            random.shuffle(pairs)
            for i in range(0, len(pairs), batch_size):
                ch = pairs[i:i + batch_size]
                tok = self.tokenizer([c[0] for c in ch], return_tensors="pt", padding=True, truncation=True, max_length=max_len)
                y = torch.tensor([c[1] for c in ch], dtype=torch.float32, device=self.head_dev)
                opt.zero_grad(set_to_none=True)
                bce(self.forward_chamber_2(tok["input_ids"], tok["attention_mask"]), y).backward()
                opt.step()

    def train_gen_epoch(self, buf, fmt_fn, batch_size=8, max_len=256, lr=2e-4):
        self.peft_model.set_adapter("generator")
        opt = torch.optim.AdamW([p for n, p in self.peft_model.named_parameters() if "generator" in n and p.requires_grad], lr=lr)
        dev = self._embed().weight.device
        shuf = list(buf); random.shuffle(shuf)
        for i in range(0, len(shuf), batch_size):
            b = _collate_masked(self.tokenizer, shuf[i:i + batch_size], fmt_fn, max_len=max_len)
            if b is None:
                continue
            ids, attn, lab = b
            opt.zero_grad(set_to_none=True)
            self.peft_model(input_ids=ids.to(dev), attention_mask=attn.to(dev), labels=lab.to(dev)).loss.backward()
            opt.step()

    @torch.inference_mode()
    def eval_squad(self, vault, gen_bs=24, ppl_bs=16):
        gens = self.generate_batch([fmt_qa(x["question"]) for x in vault], batch_size=gen_bs, max_new_tokens=24)
        f1s = [compute_token_f1(g, x["answer"]) for g, x in zip(gens, vault)]
        lens = [len(g.split()) for g in gens]
        dev = self._embed().weight.device
        nll, toks = 0.0, 0
        sub = [(x["question"], x["answer"]) for x in vault[:150]]
        for i in range(0, len(sub), ppl_bs):
            b = _collate_masked(self.tokenizer, sub[i:i + ppl_bs], fmt_qa, max_len=256)
            if b is None:
                continue
            ids, attn, lab = b
            nt = int((lab != -100).sum().item())
            if nt == 0:
                continue
            nll += float(self.peft_model(input_ids=ids.to(dev), attention_mask=attn.to(dev), labels=lab.to(dev)).loss.item()) * nt
            toks += nt
        return {"f1": round(float(np.mean(f1s)), 4), "vault_ppl": round(math.exp(min(nll / max(toks, 1), 20.0)), 2), "mean_length": round(float(np.mean(lens)), 2)}

    @torch.inference_mode()
    def eval_xsum(self, vault, gen_bs=16, ppl_bs=8):
        gens = self.generate_batch([fmt_xsum(x["doc"]) for x in vault], batch_size=gen_bs, max_new_tokens=48, max_prompt_len=320)
        rls = [compute_rouge_l(g, x["gold"]) for g, x in zip(gens, vault)]
        lens = [len(g.split()) for g in gens]
        dev = self._embed().weight.device
        nll, toks = 0.0, 0
        sub = [(x["doc"], x["gold"]) for x in vault]
        for i in range(0, len(sub), ppl_bs):
            b = _collate_masked(self.tokenizer, sub[i:i + ppl_bs], fmt_xsum, max_len=384)
            if b is None:
                continue
            ids, attn, lab = b
            nt = int((lab != -100).sum().item())
            if nt == 0:
                continue
            nll += float(self.peft_model(input_ids=ids.to(dev), attention_mask=attn.to(dev), labels=lab.to(dev)).loss.item()) * nt
            toks += nt
        return {"rouge_l": round(float(np.mean(rls)), 4), "vault_ppl": round(math.exp(min(nll / max(toks, 1), 20.0)), 2), "mean_length": round(float(np.mean(lens)), 2)}


def _load_done(csv_path, key_cols):
    if os.path.exists(csv_path):
        rows = pd.read_csv(csv_path).to_dict("records")
        done = {tuple(r[k] for k in key_cols) for r in rows}
        return rows, done
    return [], set()


def _calib_squad(w: BicameralFast, calib):
    negs = w.generate_batch([fmt_qa(x["question"]) for x in calib], batch_size=24, max_new_tokens=24)
    pairs = []
    for x, n in zip(calib, negs):
        pairs.append((fmt_audit_qa(x["question"], x["answer"]), 1))
        if normalize_answer(n) != normalize_answer(x["answer"]):
            pairs.append((fmt_audit_qa(x["question"], n), 0))
    w.calibrate_auditor(pairs, epochs=3, batch_size=16)


# ------------------------------------------------------------------------------
# Stage Implementations
# ------------------------------------------------------------------------------
def stage_oracle7b(out_dir, use_4bit):
    print("\n================ STAGE 1: oracle7b (Seed 41, Gen 0-5) ================", flush=True)
    csv_p = os.path.join(out_dir, "oracle7b_seed41.csv")
    rows, done = _load_done(csv_p, ["seed", "generation"])
    if all((41, g) in done for g in range(6)):
        print("[SKIP] oracle7b already complete.", flush=True); return csv_p
    vault, _, pool = load_squad_splits(seed=42, n_vault=300, n_calib=300, n_pool=600)
    w = BicameralFast("Qwen/Qwen2.5-7B-Instruct", use_4bit=use_4bit)
    random.seed(41); np.random.seed(41); torch.manual_seed(41)
    w.reset_generator()
    if (41, 0) not in done:
        ev0 = w.eval_squad(vault)
        rows.append({"model": "Qwen2.5-7B", "arm": "Oracle_Filter", "seed": 41, "generation": 0, **ev0, "pass_rate": 1.0})
        pd.DataFrame(rows).to_csv(csv_p, index=False)
    for gen in tqdm(range(1, 6), desc="oracle7b s41"):
        if (41, gen) in done: continue
        buf, att = [], 0
        while len(buf) < 25 and att < 25 * 12:
            items = random.sample(pool, 16)
            qs = [x["question"] for x in items for _ in range(3)]
            gs = w.generate_batch([fmt_qa(q) for q in qs], batch_size=24, max_new_tokens=24)
            for i, x in enumerate(items):
                cands = [(compute_token_f1(gs[3*i + k], x["answer"]), gs[3*i + k]) for k in range(3) if not is_trivial(gs[3*i + k])]
                att += 3
                if cands:
                    best_f1, best_g = max(cands, key=lambda t: t[0])
                    if best_f1 > 0.0:
                        buf.append((x["question"], best_g))
                        if len(buf) >= 25: break
        pr = round(len(buf) / max(att, 1), 4)
        if buf: w.train_gen_epoch(buf, fmt_qa, batch_size=8)
        ev = w.eval_squad(vault)
        rows.append({"model": "Qwen2.5-7B", "arm": "Oracle_Filter", "seed": 41, "generation": gen, **ev, "pass_rate": pr})
        pd.DataFrame(rows).to_csv(csv_p, index=False)
        print(f"  [oracle7b | s41 | Gen {gen}] f1={ev['f1']:.4f} ppl={ev['vault_ppl']:.2f} len={ev['mean_length']:.2f} pass={pr:.3f}", flush=True)
    del w; gc.collect(); torch.cuda.empty_cache()
    return csv_p


def stage_lsplit05b(out_dir, use_4bit):
    print("\n================ STAGE 2: lsplit05b (L/4=6, L/2=12, 3L/4=18; 3s) ================", flush=True)
    csv_p = os.path.join(out_dir, "lsplit_sweep_05b.csv")
    rows, done = _load_done(csv_p, ["split_idx", "seed", "generation"])
    vault, calib, pool = load_squad_splits(seed=42, n_vault=300, n_calib=300, n_pool=600)
    for sp in [6, 12, 18]:
        if all((sp, s, g) in done for s in [41, 42, 43] for g in range(6)):
            print(f"[SKIP] lsplit={sp} complete.", flush=True); continue
        w = BicameralFast("Qwen/Qwen2.5-0.5B-Instruct", split_idx=sp, use_4bit=use_4bit)
        _calib_squad(w, calib)
        for seed in [41, 42, 43]:
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            w.reset_generator()
            if (sp, seed, 0) not in done:
                ev0 = w.eval_squad(vault)
                rows.append({"split_idx": sp, "split_ratio": f"{sp}/24", "seed": seed, "generation": 0, **ev0, "pass_rate": 1.0})
                pd.DataFrame(rows).to_csv(csv_p, index=False)
            for gen in tqdm(range(1, 6), desc=f"lsplit={sp} s{seed}"):
                if (sp, seed, gen) in done: continue
                buf, att = [], 0
                while len(buf) < 25 and att < 25 * 10:
                    qs = [random.choice(pool)["question"] for _ in range(24)]
                    gs = w.generate_batch([fmt_qa(q) for q in qs], batch_size=24)
                    scs = w.score_pairs([fmt_audit_qa(q, g) for q, g in zip(qs, gs)], batch_size=16)
                    for q, g, sc in zip(qs, gs, scs):
                        att += 1
                        if not is_trivial(g) and sc >= 0.55:
                            buf.append((q, g))
                            if len(buf) >= 25: break
                pr = round(len(buf) / max(att, 1), 4)
                if buf: w.train_gen_epoch(buf, fmt_qa, batch_size=8)
                ev = w.eval_squad(vault)
                rows.append({"split_idx": sp, "split_ratio": f"{sp}/24", "seed": seed, "generation": gen, **ev, "pass_rate": pr})
                pd.DataFrame(rows).to_csv(csv_p, index=False)
        del w; gc.collect(); torch.cuda.empty_cache()
    return csv_p


def _run_squad_7b_arms(csv_p, n_train, seeds, arms, use_4bit, tag):
    rows, done = _load_done(csv_p, ["arm", "seed", "generation"])
    if all((a, s, g) in done for a in arms for s in seeds for g in range(6)):
        print(f"[SKIP] {tag} complete.", flush=True); return csv_p
    vault, calib, pool = load_squad_splits(seed=42, n_vault=300, n_calib=300, n_pool=600)
    w = BicameralFast("Qwen/Qwen2.5-7B-Instruct", use_4bit=use_4bit)
    if "True_Bicameral_LM" in arms:
        _calib_squad(w, calib)
    for arm in arms:
        for seed in seeds:
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            w.reset_generator()
            if (arm, seed, 0) not in done:
                ev0 = w.eval_squad(vault)
                rows.append({"model": "Qwen2.5-7B", "n_train": n_train, "arm": arm, "seed": seed, "generation": 0, **ev0, "pass_rate": 1.0})
                pd.DataFrame(rows).to_csv(csv_p, index=False)
            for gen in tqdm(range(1, 6), desc=f"{tag} {arm} s{seed}"):
                if (arm, seed, gen) in done: continue
                buf, att = [], 0
                while len(buf) < n_train and att < n_train * 8:
                    qs = [random.choice(pool)["question"] for _ in range(24)]
                    gs = w.generate_batch([fmt_qa(q) for q in qs], batch_size=24)
                    scs = [1.0] * len(gs) if arm == "Baseline_Unconstrained" else w.score_pairs([fmt_audit_qa(q, g) for q, g in zip(qs, gs)], batch_size=16)
                    for q, g, sc in zip(qs, gs, scs):
                        att += 1
                        if not is_trivial(g) and (arm == "Baseline_Unconstrained" or sc >= 0.55):
                            buf.append((q, g))
                            if len(buf) >= n_train: break
                pr = round(len(buf) / max(att, 1), 4)
                if buf: w.train_gen_epoch(buf, fmt_qa, batch_size=8)
                ev = w.eval_squad(vault)
                rows.append({"model": "Qwen2.5-7B", "n_train": n_train, "arm": arm, "seed": seed, "generation": gen, **ev, "pass_rate": pr})
                pd.DataFrame(rows).to_csv(csv_p, index=False)
                print(f"  [{tag} | {arm} | s{seed} | Gen {gen}] f1={ev['f1']:.4f} ppl={ev['vault_ppl']:.2f} len={ev['mean_length']:.2f} pass={pr:.3f}", flush=True)
    del w; gc.collect(); torch.cuda.empty_cache()
    return csv_p


def stage_n100_7b(out_dir, use_4bit):
    print("\n================ STAGE 3: n100_7b (N_train=100, 3 seeds) ================", flush=True)
    return _run_squad_7b_arms(os.path.join(out_dir, "larger_buffer_N100_7b.csv"), 100, [41, 42, 43], ["Baseline_Unconstrained", "True_Bicameral_LM"], use_4bit, "n100_7b")


def stage_seeds_7b(out_dir, use_4bit):
    print("\n================ STAGE 4: seeds_7b (s44, s45 -> 5 seeds total) ================", flush=True)
    return _run_squad_7b_arms(os.path.join(out_dir, "qwen7b_extra_seeds_s44_45.csv"), 25, [44, 45], ["Baseline_Unconstrained", "True_Bicameral_LM"], use_4bit, "seeds_7b")


def stage_xsum7b(out_dir, use_4bit):
    print("\n================ STAGE 5: xsum7b (3rd Task: XSum Summarization, 3 seeds) ================", flush=True)
    csv_p = os.path.join(out_dir, "xsum_7b_results.csv")
    arms = ["Baseline_Unconstrained", "Length_Control_6w", "True_Bicameral_LM", "Gold_Mix_50"]
    rows, done = _load_done(csv_p, ["arm", "seed", "generation"])
    if all((a, s, g) in done for a in arms for s in [41, 42, 43] for g in range(6)):
        print("[SKIP] xsum7b complete.", flush=True); return csv_p
    vault, calib, pool = load_xsum_splits(seed=42, n_vault=120, n_calib=240, n_pool=300)
    w = BicameralFast("Qwen/Qwen2.5-7B-Instruct", use_4bit=use_4bit)
    negs = w.generate_batch([fmt_xsum(x["doc"]) for x in calib], batch_size=16, max_new_tokens=48, max_prompt_len=320)
    pairs = [(fmt_audit_xsum(x["doc"], x["gold"]), 1) for x in calib] + [
        (fmt_audit_xsum(x["doc"], n), 0) for x, n in zip(calib, negs) if normalize_answer(n) != normalize_answer(x["gold"])
    ]
    w.calibrate_auditor(pairs, epochs=3, batch_size=8, max_len=320)

    for arm in arms:
        for seed in [41, 42, 43]:
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            w.reset_generator()
            if (arm, seed, 0) not in done:
                ev0 = w.eval_xsum(vault)
                rows.append({"model": "Qwen2.5-7B", "task": "XSum", "arm": arm, "seed": seed, "generation": 0, **ev0, "pass_rate": 1.0})
                pd.DataFrame(rows).to_csv(csv_p, index=False)
            for gen in tqdm(range(1, 6), desc=f"xsum7b {arm} s{seed}"):
                if (arm, seed, gen) in done: continue
                buf, att = [], 0
                if arm == "Gold_Mix_50":
                    g_it = random.sample(pool, 12); s_it = random.sample(pool, 13)
                    gs = w.generate_batch([fmt_xsum(x["doc"]) for x in s_it], batch_size=16, max_new_tokens=48, max_prompt_len=320)
                    buf = [(x["doc"], x["gold"]) for x in g_it] + [(x["doc"], g) for x, g in zip(s_it, gs) if not is_trivial(g)]
                    pr = 1.0
                else:
                    while len(buf) < 25 and att < 25 * 8:
                        its = [random.choice(pool) for _ in range(16)]
                        gs = w.generate_batch([fmt_xsum(x["doc"]) for x in its], batch_size=16, max_new_tokens=48, max_prompt_len=320)
                        scs = w.score_pairs([fmt_audit_xsum(x["doc"], g) for x, g in zip(its, gs)], batch_size=8, max_len=320) if arm == "True_Bicameral_LM" else [1.0] * len(gs)
                        for x, g, sc in zip(its, gs, scs):
                            att += 1
                            if is_trivial(g): continue
                            ok = (arm == "Baseline_Unconstrained") or (arm == "Length_Control_6w" and len(g.split()) <= 6) or (arm == "True_Bicameral_LM" and sc >= 0.55)
                            if ok:
                                buf.append((x["doc"], g))
                                if len(buf) >= 25: break
                    pr = round(len(buf) / max(att, 1), 4)
                if buf: w.train_gen_epoch(buf, fmt_xsum, batch_size=4, max_len=384)
                ev = w.eval_xsum(vault)
                rows.append({"model": "Qwen2.5-7B", "task": "XSum", "arm": arm, "seed": seed, "generation": gen, **ev, "pass_rate": pr})
                pd.DataFrame(rows).to_csv(csv_p, index=False)
                print(f"  [xsum7b | {arm} | s{seed} | Gen {gen}] rougeL={ev['rouge_l']:.4f} ppl={ev['vault_ppl']:.2f} len={ev['mean_length']:.2f} pass={pr:.3f}", flush=True)
    del w; gc.collect(); torch.cuda.empty_cache()
    return csv_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=["oracle7b", "lsplit05b", "n100_7b", "seeds_7b", "xsum7b"])
    ap.add_argument("--output_dir", default="/kaggle/working/results_batch2")
    ap.add_argument("--no_4bit", action="store_true")
    args, _ = ap.parse_known_args()
    os.makedirs(args.output_dir, exist_ok=True)
    use_4bit = not args.no_4bit

    dispatch = {
        "oracle7b": stage_oracle7b,
        "lsplit05b": stage_lsplit05b,
        "n100_7b": stage_n100_7b,
        "seeds_7b": stage_seeds_7b,
        "xsum7b": stage_xsum7b,
    }
    produced = []
    for st in args.stages:
        if st not in dispatch:
            raise ValueError(f"Unknown stage: {st}")
        produced.append(dispatch[st](args.output_dir, use_4bit))

    bundle = os.path.join(args.output_dir, "batch2_all_results_bundle.zip")
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in produced:
            if p and os.path.exists(p):
                zf.write(p, arcname=os.path.basename(p))
    print(f"\n[ALL STAGES DONE] Bundle saved: {bundle}", flush=True)


if __name__ == "__main__":
    main()
