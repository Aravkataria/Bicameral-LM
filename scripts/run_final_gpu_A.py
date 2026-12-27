"""
================================================================================
Bicameral-LM Final GPU Batch — Account A (~140 min on Kaggle T4 x2)
================================================================================
Balanced to finish at almost the same time as run_final_gpu_B.py (~140 min).

Loads Qwen/Qwen2.5-7B-Instruct ONCE for Stages 1-3, then switches to
Qwen/Qwen2.5-0.5B-Instruct (bfloat16) for Stage 4:

  Stage 1 (~40 min): no_firewall_7b
    - No callosal detach: auditor BCE loss backpropagates directly into the
      shared backbone/generator parameters during calibration and updates
      (matches our No-Firewall ablation at 0.5B/1.5B).
    - SQuAD, N_train=25, G=5, seeds [41, 42, 43].

  Stage 2 (~35 min): gold_plus_bicam_xsum_7b
    - Abstractive summarization (XSum), pure-Python LCS ROUGE-L.
    - Compares Gold_Mix_50_Unfiltered vs Gold_Plus_Bicameral (12 gold + 13 syn).
    - N_train=25, G=5, seeds [41, 42, 43].

  Stage 3 (~25 min): auditor_refresh_7b
    - Periodic auditor refresh: re-calibrates Chamber 2 ONCE after Gen 3 using
      the generator's current drafts + gold calib answers.
    - SQuAD, N_train=25, G=5, seeds [41, 42, 43].

  Stage 4 (~40 min): long_horizon_05b
    - Qwen/Qwen2.5-0.5B-Instruct (bfloat16), G=15 long-horizon recursion.
    - Baseline_Unconstrained vs True_Bicameral_LM, N_train=25, seeds [41, 42].

Updates /kaggle/working/results_final_A/final_gpu_A_bundle.zip after EVERY stage.

Usage on Kaggle (T4 x2):
  !python /kaggle/working/run_final_gpu_A.py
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
from typing import Dict, List, Tuple

if "--no_4bit" not in sys.argv:
    try:
        _ver = importlib.metadata.version("bitsandbytes")
        _parts = tuple(int(x) for x in _ver.split(".")[:3] if x.isdigit())
        if _parts < (0, 46, 1):
            raise RuntimeError(f"bitsandbytes {_ver} < 0.46.1. Run `!pip install -q -U bitsandbytes>=0.46.1`.")
    except importlib.metadata.PackageNotFoundError:
        raise RuntimeError("bitsandbytes not installed. Run `!pip install -q -U bitsandbytes>=0.46.1`.")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model


# ------------------------------------------------------------------------------
# Metrics & text helpers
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
    """Pure-Python LCS ROUGE-L F1 (no rouge-score dependency)."""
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


def compute_auroc(labels: List[int], scores: List[float]) -> float:
    y = np.asarray(labels, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    n_pos, n_neg = int(y.sum()), len(y) - int(y.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return round(float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)), 4)


def sanitize(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"</?think>", "", text)
    for m in ["\nQuestion:", "\nArticle:", "\nUser:", "<|im_end|>", "<|endoftext|>"]:
        if m in text:
            text = text.split(m)[0]
    return text.strip()


def is_trivial(text: str) -> bool:
    c = text.strip().lower()
    return not c or c in {"none", "null", "n/a", "na", "unknown"}


def fmt_squad(q: str) -> str: return f"Question: {q}\nAnswer:"
def fmt_audit_squad(q: str, a: str) -> str: return f"Question: {q}\nProposed Answer: {a}"
def fmt_xsum(doc: str) -> str: return f"Article: {doc[:700]}\nOne-sentence summary:"
def fmt_audit_xsum(doc: str, s: str) -> str: return f"Article: {doc[:700]}\nProposed Summary: {s}"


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
            for p in art["paragraphs"] for qa in p["qas"] if qa["answers"]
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


def load_xsum(seed: int = 42, n_vault: int = 120, n_calib: int = 240, n_pool: int = 400):
    from datasets import load_dataset
    ds = load_dataset("EdinburghNLP/xsum")
    rng = random.Random(seed)
    tr_idx = list(range(len(ds["train"]))); rng.shuffle(tr_idx)
    te_idx = list(range(len(ds["test"]))); rng.shuffle(te_idx)
    pack = lambda split, idxs: [
        {"question": split[i]["document"].strip(), "answer": split[i]["summary"].strip()}
        for i in idxs if split[i]["document"].strip() and split[i]["summary"].strip()
    ]
    return pack(ds["test"], te_idx[:n_vault]), pack(ds["train"], tr_idx[:n_calib]), pack(ds["train"], tr_idx[n_calib:n_calib + n_pool])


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


class CandidateStream:
    def __init__(self, pool: List[Dict], excluded: set):
        self.base = [x for x in pool if x["question"] not in excluded] or list(pool)
        self.q: List[Dict] = []
        self._refill()

    def _refill(self):
        c = list(self.base); random.shuffle(c); self.q.extend(c)

    def take(self, n: int) -> List[Dict]:
        while len(self.q) < n:
            self._refill()
        out, self.q = self.q[:n], self.q[n:]
        return out


# ------------------------------------------------------------------------------
# Wrapper (supports BOTH isolated Chamber 2 and No-Firewall coupled gradients)
# ------------------------------------------------------------------------------
class BicameralModel:
    def __init__(self, model_id: str, tag: str, use_4bit: bool = True):
        self.tag = tag
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        eff_4bit = use_4bit and torch.cuda.is_available() and (tag != "0.5b")
        if eff_4bit:
            bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
            base = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto")
        else:
            dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
            dev_map = {"": 0} if (torch.cuda.is_available() and tag == "0.5b") else "auto"
            base = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map=dev_map)
        base.config.use_cache = True
        self.num_layers = int(base.config.num_hidden_layers)
        self.split_idx = self.num_layers // 2
        self.hidden_size = int(base.config.hidden_size)
        self.peft_model = get_peft_model(
            base,
            LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.05, task_type="CAUSAL_LM"),
            adapter_name="generator",
        )
        self.peft_model.add_adapter(
            "auditor",
            LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.05,
                       layers_to_transform=list(range(self.split_idx, self.num_layers)), task_type="CAUSAL_LM"),
        )
        self.peft_model.set_adapter("generator")
        self.head_dev = self._norm().weight.device
        self.head = nn.Sequential(
            nn.Linear(self.hidden_size, 256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1),
        ).to(device=self.head_dev, dtype=torch.float32)
        self.init_dir = os.path.join(tempfile.gettempdir(), f"init_fa_{tag}_{os.getpid()}")
        os.makedirs(self.init_dir, exist_ok=True)
        self.peft_model.save_pretrained(self.init_dir, selected_adapters=["generator", "auditor"])
        self.init_head = {k: v.detach().cpu().clone() for k, v in self.head.state_dict().items()}

    def cleanup(self):
        shutil.rmtree(self.init_dir, ignore_errors=True)
        del self.peft_model, self.head, self.tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def reset_gen(self):
        self.peft_model.load_adapter(os.path.join(self.init_dir, "generator"), adapter_name="generator", is_trainable=True)
        self.peft_model.set_adapter("generator")

    def reset_aud(self):
        self.peft_model.load_adapter(os.path.join(self.init_dir, "auditor"), adapter_name="auditor", is_trainable=True)
        self.head.load_state_dict({k: v.to(self.head_dev) for k, v in self.init_head.items()})
        self.peft_model.set_adapter("generator")

    def _layers(self): return self.peft_model.base_model.model.model.layers
    def _embed(self): return self.peft_model.base_model.model.model.embed_tokens
    def _norm(self): return self.peft_model.base_model.model.model.norm
    def _rotary(self): return getattr(self.peft_model.base_model.model.model, "rotary_emb", None)

    @staticmethod
    def _move_pe(pe, dev):
        if pe is None: return None
        return tuple(t.to(dev) for t in pe) if isinstance(pe, tuple) else pe.to(dev)

    def forward_c2(self, input_ids, attention_mask, detach: bool = True):
        bsz, seqlen = input_ids.shape
        emb_dev = self._embed().weight.device
        pos_ids = torch.arange(seqlen, device=emb_dev).unsqueeze(0).expand(bsz, -1)
        rot = self._rotary()
        if detach:
            with torch.no_grad():
                with self.peft_model.disable_adapter():
                    h = self._embed()(input_ids.to(emb_dev))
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
                ndev = self._norm().weight.device
                h_cal = self._norm()(h_cal.to(ndev))
                m = attention_mask.to(ndev).unsqueeze(-1).to(h_cal.dtype)
                pooled = (h_cal * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
                return self.head(pooled.to(device=self.head_dev, dtype=torch.float32)).squeeze(-1)
            finally:
                self.peft_model.set_adapter("generator")
        else:
            # NO-FIREWALL: single shared generator adapter, gradients flow end-to-end
            self.peft_model.set_adapter("generator")
            h = self._embed()(input_ids.to(emb_dev))
            pos_emb = rot(h, pos_ids) if rot is not None else None
            neg_inf = torch.finfo(h.dtype).min
            causal = torch.triu(torch.full((seqlen, seqlen), neg_inf, device=emb_dev, dtype=h.dtype), diagonal=1).unsqueeze(0).unsqueeze(0)
            mask = causal.masked_fill(attention_mask.to(emb_dev)[:, None, None, :] == 0, neg_inf)
            for layer in self._layers():
                ldev = next(layer.parameters()).device
                out = layer(h.to(ldev), attention_mask=mask.to(ldev), position_ids=pos_ids.to(ldev), position_embeddings=self._move_pe(pos_emb, ldev))
                h = out[0] if isinstance(out, tuple) else out
            ndev = self._norm().weight.device
            h = self._norm()(h.to(ndev))
            m = attention_mask.to(ndev).unsqueeze(-1).to(h.dtype)
            pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            return self.head(pooled.to(device=self.head_dev, dtype=torch.float32)).squeeze(-1)

    @torch.inference_mode()
    def gen_batch(self, prompts, bs=24, max_new=24, max_p=192):
        self.peft_model.set_adapter("generator")
        self.tokenizer.padding_side = "left"
        dev = self._embed().weight.device
        outs = []
        for i in range(0, len(prompts), bs):
            tok = self.tokenizer(prompts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=max_p)
            gen = self.peft_model.generate(
                input_ids=tok["input_ids"].to(dev), attention_mask=tok["attention_mask"].to(dev),
                max_new_tokens=max_new, do_sample=True, temperature=0.7, top_p=0.9,
                pad_token_id=self.tokenizer.pad_token_id, use_cache=True,
            )
            pl = tok["input_ids"].shape[1]
            outs.extend(sanitize(self.tokenizer.decode(seq, skip_special_tokens=True)) for seq in gen[:, pl:])
        return outs

    @torch.inference_mode()
    def score_batch(self, texts, bs=16, max_len=256, detach=True):
        self.tokenizer.padding_side = "left"
        sc = []
        for i in range(0, len(texts), bs):
            tok = self.tokenizer(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=max_len)
            sc.extend(torch.sigmoid(self.forward_c2(tok["input_ids"], tok["attention_mask"], detach=detach)).float().cpu().tolist())
        return sc

    def calib(self, pairs, epochs=3, bs=16, max_len=256, detach=True):
        if detach:
            self.reset_aud()
            params = [p for n, p in self.peft_model.named_parameters() if "auditor" in n and p.requires_grad]
        else:
            # No-Firewall: update generator LoRA + head jointly!
            self.peft_model.set_adapter("generator")
            params = [p for n, p in self.peft_model.named_parameters() if "generator" in n and p.requires_grad]
        self.tokenizer.padding_side = "left"
        opt = torch.optim.AdamW(params + list(self.head.parameters()), lr=2e-4)
        bce = nn.BCEWithLogitsLoss()
        for _ in range(epochs):
            random.shuffle(pairs)
            for i in range(0, len(pairs), bs):
                ch = pairs[i:i + bs]
                tok = self.tokenizer([c[0] for c in ch], return_tensors="pt", padding=True, truncation=True, max_length=max_len)
                y = torch.tensor([c[1] for c in ch], dtype=torch.float32, device=self.head_dev)
                opt.zero_grad(set_to_none=True)
                bce(self.forward_c2(tok["input_ids"], tok["attention_mask"], detach=detach), y).backward()
                opt.step()

    def train_epoch(self, buf, fmt_fn, bs=8, max_len=256):
        self.peft_model.set_adapter("generator")
        opt = torch.optim.AdamW([p for n, p in self.peft_model.named_parameters() if "generator" in n and p.requires_grad], lr=2e-4)
        dev = self._embed().weight.device
        shuf = list(buf); random.shuffle(shuf)
        for i in range(0, len(shuf), bs):
            b = _collate_masked(self.tokenizer, shuf[i:i + bs], fmt_fn, max_len=max_len)
            if b is None: continue
            ids, attn, lab = b
            opt.zero_grad(set_to_none=True)
            self.peft_model(input_ids=ids.to(dev), attention_mask=attn.to(dev), labels=lab.to(dev)).loss.backward()
            opt.step()

    @torch.inference_mode()
    def eval_task(self, vault, task, bs=24, max_new=24, max_len=256, max_p=192):
        fmt = fmt_squad if task == "squad" else fmt_xsum
        gens = self.gen_batch([fmt(x["question"]) for x in vault], bs=bs, max_new=max_new, max_p=max_p)
        lens = [len(g.split()) for g in gens]
        if task == "squad":
            val = float(np.mean([compute_token_f1(g, x["answer"]) for g, x in zip(gens, vault)]))
            mname = "f1"
            sub = [(x["question"], x["answer"]) for x in vault[:150]]
        else:
            val = float(np.mean([compute_rouge_l(g, x["answer"]) for g, x in zip(gens, vault)]))
            mname = "rouge_l"
            sub = [(x["question"], x["answer"]) for x in vault]
        dev = self._embed().weight.device
        nll, toks = 0.0, 0
        for i in range(0, len(sub), 8):
            b = _collate_masked(self.tokenizer, sub[i:i + 8], fmt, max_len=max_len)
            if b is None: continue
            ids, attn, lab = b
            nt = int((lab != -100).sum().item())
            if nt == 0: continue
            nll += float(self.peft_model(input_ids=ids.to(dev), attention_mask=attn.to(dev), labels=lab.to(dev)).loss.item()) * nt
            toks += nt
        return {mname: round(val, 4), "vault_ppl": round(math.exp(min(nll / max(toks, 1), 20.0)), 2), "mean_length": round(float(np.mean(lens)), 2)}


def _fill_filtered(w, pool, excluded, fmt, fmt_a, n_need, tau, gen_bs, max_new, max_p, sc_bs, max_len, detach=True, max_attempts=208):
    stream = CandidateStream(pool, excluded)
    filt, rej, att = [], [], 0
    while len(filt) < n_need and att < max_attempts:
        bn = min(gen_bs, max_attempts - att)
        its = stream.take(bn)
        gs = w.gen_batch([fmt(x["question"]) for x in its], bs=gen_bs, max_new=max_new, max_p=max_p)
        scs = w.score_batch([fmt_a(x["question"], g) for x, g in zip(its, gs)], bs=sc_bs, max_len=max_len, detach=detach)
        for x, g, sc in zip(its, gs, scs):
            att += 1
            if is_trivial(g): continue
            if sc >= tau:
                filt.append((x["question"], g))
                if len(filt) >= n_need: break
            else:
                rej.append((sc, x["question"], g))
    n_adm = len(filt)
    pr = round(n_adm / max(att, 1), 4)
    n_fb = 0
    if len(filt) < n_need and rej:
        rej.sort(key=lambda t: t[0], reverse=True)
        for _, qf, gf in rej[:n_need - len(filt)]:
            filt.append((qf, gf)); n_fb += 1
    return filt, pr, n_adm, n_fb


def update_bundle(out_dir: str, files: List[str]):
    bp = os.path.join(out_dir, "final_gpu_A_bundle.zip")
    with zipfile.ZipFile(bp, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(set(files)):
            if os.path.exists(p):
                zf.write(p, arcname=os.path.basename(p))
    print(f"[BUNDLE] Updated {bp} ({len(set(files))} files)", flush=True)


# ------------------------------------------------------------------------------
# Stages
# ------------------------------------------------------------------------------
def stage_no_firewall_7b(w: BicameralModel, out_dir: str, seeds: List[int]) -> str:
    print("\n================ STAGE 1: no_firewall_7b (SQuAD, coupled gradients) ================", flush=True)
    csv_p = os.path.join(out_dir, "no_firewall_7b_squad.csv")
    rows = pd.read_csv(csv_p).to_dict("records") if os.path.exists(csv_p) else []
    done = {(int(r["seed"]), int(r["generation"])) for r in rows}
    vault, calib, pool = load_squad(seed=42)
    for seed in seeds:
        if all((seed, g) in done for g in range(6)): continue
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        w.reset_gen()
        w.head.load_state_dict({k: v.to(w.head_dev) for k, v in w.init_head.items()})
        negs = w.gen_batch([fmt_squad(x["question"]) for x in calib], bs=24, max_new=24)
        pairs = [(fmt_audit_squad(x["question"], x["answer"]), 1) for x in calib] + [
            (fmt_audit_squad(x["question"], n), 0) for x, n in zip(calib, negs)
            if not is_trivial(n) and normalize_answer(n) != normalize_answer(x["answer"])
        ]
        # Coupled update: auditor BCE directly modifies generator weights!
        w.calib(pairs, epochs=2, bs=16, max_len=256, detach=False)
        if (seed, 0) not in done:
            ev0 = w.eval_task(vault, "squad")
            rows.append({"arm": "No_Firewall_7B", "seed": seed, "generation": 0, **ev0, "pass_rate": 1.0, "n_admitted": 0, "n_fallback": 0})
            pd.DataFrame(rows).to_csv(csv_p, index=False)
        for gen in tqdm(range(1, 6), desc=f"NoFW-7B s{seed}"):
            if (seed, gen) in done: continue
            buf, pr, adm, fb = _fill_filtered(w, pool, set(), fmt_squad, fmt_audit_squad, 25, 0.55, 24, 24, 192, 16, 256, detach=False)
            w.train_epoch(buf, fmt_squad, bs=8, max_len=256)
            # Coupled re-audit loss each gen (models shared-gradient interference)
            neg_g = w.gen_batch([fmt_squad(x["question"]) for x in calib[:60]], bs=24, max_new=24)
            p_g = [(fmt_audit_squad(x["question"], x["answer"]), 1) for x in calib[:60]] + [
                (fmt_audit_squad(x["question"], n), 0) for x, n in zip(calib[:60], neg_g)
                if not is_trivial(n) and normalize_answer(n) != normalize_answer(x["answer"])
            ]
            w.calib(p_g, epochs=1, bs=16, max_len=256, detach=False)
            ev = w.eval_task(vault, "squad")
            rows.append({"arm": "No_Firewall_7B", "seed": seed, "generation": gen, **ev, "pass_rate": pr, "n_admitted": adm, "n_fallback": fb})
            pd.DataFrame(rows).to_csv(csv_p, index=False)
            print(f"  [NoFW-7B | s{seed} | Gen {gen}] {ev} pass={pr:.3f} (adm={adm}, fb={fb})", flush=True)
    return csv_p


def stage_gold_bicam_xsum_7b(w: BicameralModel, out_dir: str, seeds: List[int]) -> List[str]:
    print("\n================ STAGE 2: gold_plus_bicam_xsum_7b (XSum, 7B) ================", flush=True)
    csv_p = os.path.join(out_dir, "gold_plus_bicameral_7b_xsum.csv")
    c_json = os.path.join(out_dir, "gold_plus_bicameral_7b_xsum_calib.json")
    rows = pd.read_csv(csv_p).to_dict("records") if os.path.exists(csv_p) else []
    done = {(r["arm"], int(r["seed"]), int(r["generation"])) for r in rows}
    vault, calib, pool = load_xsum(seed=42)
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    w.reset_gen()
    csplit = list(calib); random.Random(42).shuffle(csplit)
    cval, ctr = csplit[:48], csplit[48:]
    negs = w.gen_batch([fmt_xsum(x["question"]) for x in ctr], bs=16, max_new=64, max_p=320)
    pairs = [(fmt_audit_xsum(x["question"], x["answer"]), 1) for x in ctr] + [
        (fmt_audit_xsum(x["question"], n), 0) for x, n in zip(ctr, negs) if not is_trivial(n)
    ]
    w.calib(pairs, epochs=3, bs=8, max_len=384, detach=True)
    vnegs = w.gen_batch([fmt_xsum(x["question"]) for x in cval], bs=16, max_new=64, max_p=320)
    vps = w.score_batch([fmt_audit_xsum(x["question"], x["answer"]) for x in cval], bs=8, max_len=384)
    vns = w.score_batch([fmt_audit_xsum(x["question"], n) for x, n in zip(cval, vnegs) if not is_trivial(n)], bs=8, max_len=384)
    diag = {
        "val_neural_auroc": compute_auroc([1] * len(vps) + [0] * len(vns), vps + vns),
        "val_pos_mean": round(float(np.mean(vps)), 4), "val_neg_mean": round(float(np.mean(vns)), 4),
    }
    json.dump(diag, open(c_json, "w", encoding="utf-8"), indent=2)
    print(f"  [Calib XSum] {diag}", flush=True)
    for arm in ["Gold_Mix_50_Unfiltered", "Gold_Plus_Bicameral"]:
        for seed in seeds:
            if all((arm, seed, g) in done for g in range(6)): continue
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            w.reset_gen()
            if (arm, seed, 0) not in done:
                ev0 = w.eval_task(vault, "xsum", bs=16, max_new=64, max_len=384, max_p=320)
                rows.append({"arm": arm, "seed": seed, "generation": 0, **ev0, "syn_pass_rate": 1.0, "n_admitted": 0, "n_fallback": 0})
                pd.DataFrame(rows).to_csv(csv_p, index=False)
            for gen in tqdm(range(1, 6), desc=f"XSum {arm} s{seed}"):
                if (arm, seed, gen) in done: continue
                gold_its = random.sample(pool, 12)
                gold_qs = {x["question"] for x in gold_its}
                gold_buf = [(x["question"], x["answer"]) for x in gold_its]
                if arm == "Gold_Plus_Bicameral":
                    syn, pr, adm, fb = _fill_filtered(w, pool, gold_qs, fmt_xsum, fmt_audit_xsum, 13, 0.55, 16, 64, 320, 8, 384, detach=True, max_attempts=156)
                else:
                    st = CandidateStream(pool, gold_qs)
                    syn = []
                    while len(syn) < 13:
                        its = st.take(16)
                        gs = w.gen_batch([fmt_xsum(x["question"]) for x in its], bs=16, max_new=64, max_p=320)
                        for x, g in zip(its, gs):
                            if not is_trivial(g):
                                syn.append((x["question"], g))
                                if len(syn) >= 13: break
                    pr, adm, fb = 1.0, 13, 0
                w.train_epoch(gold_buf + syn, fmt_xsum, bs=4, max_len=384)
                ev = w.eval_task(vault, "xsum", bs=16, max_new=64, max_len=384, max_p=320)
                rows.append({"arm": arm, "seed": seed, "generation": gen, **ev, "syn_pass_rate": pr, "n_admitted": adm, "n_fallback": fb})
                pd.DataFrame(rows).to_csv(csv_p, index=False)
                print(f"  [XSum | {arm} | s{seed} | Gen {gen}] {ev} pass={pr:.3f} (adm={adm}, fb={fb})", flush=True)
    return [csv_p, c_json]


def stage_auditor_refresh_7b(w: BicameralModel, out_dir: str, seeds: List[int]) -> str:
    print("\n================ STAGE 3: auditor_refresh_7b (SQuAD, refresh at Gen 3) ================", flush=True)
    csv_p = os.path.join(out_dir, "auditor_refresh_7b_squad.csv")
    rows = pd.read_csv(csv_p).to_dict("records") if os.path.exists(csv_p) else []
    done = {(int(r["seed"]), int(r["generation"])) for r in rows}
    vault, calib, pool = load_squad(seed=42)
    for seed in seeds:
        if all((seed, g) in done for g in range(6)): continue
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        w.reset_gen()
        negs = w.gen_batch([fmt_squad(x["question"]) for x in calib], bs=24, max_new=24)
        pairs = [(fmt_audit_squad(x["question"], x["answer"]), 1) for x in calib] + [
            (fmt_audit_squad(x["question"], n), 0) for x, n in zip(calib, negs)
            if not is_trivial(n) and normalize_answer(n) != normalize_answer(x["answer"])
        ]
        w.calib(pairs, epochs=3, bs=16, max_len=256, detach=True)
        if (seed, 0) not in done:
            ev0 = w.eval_task(vault, "squad")
            rows.append({"arm": "Bicameral_Refresh_G3", "seed": seed, "generation": 0, **ev0, "pass_rate": 1.0, "n_admitted": 0, "n_fallback": 0, "refreshed": 0})
            pd.DataFrame(rows).to_csv(csv_p, index=False)
        for gen in tqdm(range(1, 6), desc=f"Refresh-G3 s{seed}"):
            if (seed, gen) in done: continue
            buf, pr, adm, fb = _fill_filtered(w, pool, set(), fmt_squad, fmt_audit_squad, 25, 0.55, 24, 24, 192, 16, 256, detach=True)
            w.train_epoch(buf, fmt_squad, bs=8, max_len=256)
            refreshed = 0
            if gen == 3:
                negs3 = w.gen_batch([fmt_squad(x["question"]) for x in calib], bs=24, max_new=24)
                p3 = [(fmt_audit_squad(x["question"], x["answer"]), 1) for x in calib] + [
                    (fmt_audit_squad(x["question"], n), 0) for x, n in zip(calib, negs3)
                    if not is_trivial(n) and normalize_answer(n) != normalize_answer(x["answer"])
                ]
                w.calib(p3, epochs=3, bs=16, max_len=256, detach=True)
                refreshed = 1
                print(f"  [Refresh-G3 | s{seed}] Re-calibrated Chamber 2 after Gen 3 ({len(p3)} pairs)", flush=True)
            ev = w.eval_task(vault, "squad")
            rows.append({"arm": "Bicameral_Refresh_G3", "seed": seed, "generation": gen, **ev, "pass_rate": pr, "n_admitted": adm, "n_fallback": fb, "refreshed": refreshed})
            pd.DataFrame(rows).to_csv(csv_p, index=False)
            print(f"  [Refresh-G3 | s{seed} | Gen {gen}] {ev} pass={pr:.3f} (adm={adm}, fb={fb})", flush=True)
    return csv_p


def stage_long_horizon_05b(out_dir: str, seeds: List[int], n_gens: int = 15) -> str:
    print(f"\n================ STAGE 4: long_horizon_05b (SQuAD, G={n_gens}) ================", flush=True)
    csv_p = os.path.join(out_dir, "long_horizon_05b_G15.csv")
    rows = pd.read_csv(csv_p).to_dict("records") if os.path.exists(csv_p) else []
    done = {(r["arm"], int(r["seed"]), int(r["generation"])) for r in rows}
    vault, calib, pool = load_squad(seed=42)
    w = BicameralModel("Qwen/Qwen2.5-0.5B-Instruct", tag="0.5b", use_4bit=False)
    try:
        random.seed(42); np.random.seed(42); torch.manual_seed(42)
        negs = w.gen_batch([fmt_squad(x["question"]) for x in calib], bs=32, max_new=24)
        pairs = [(fmt_audit_squad(x["question"], x["answer"]), 1) for x in calib] + [
            (fmt_audit_squad(x["question"], n), 0) for x, n in zip(calib, negs)
            if not is_trivial(n) and normalize_answer(n) != normalize_answer(x["answer"])
        ]
        w.calib(pairs, epochs=3, bs=32, max_len=256, detach=True)
        for arm in ["Baseline_Unconstrained", "True_Bicameral_LM"]:
            for seed in seeds:
                if all((arm, seed, g) in done for g in range(n_gens + 1)): continue
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                w.reset_gen()
                if (arm, seed, 0) not in done:
                    ev0 = w.eval_task(vault, "squad", bs=32)
                    rows.append({"arm": arm, "seed": seed, "generation": 0, **ev0, "pass_rate": 1.0})
                    pd.DataFrame(rows).to_csv(csv_p, index=False)
                for gen in tqdm(range(1, n_gens + 1), desc=f"LH-0.5B {arm} s{seed}"):
                    if (arm, seed, gen) in done: continue
                    if arm == "True_Bicameral_LM":
                        buf, pr, _, _ = _fill_filtered(w, pool, set(), fmt_squad, fmt_audit_squad, 25, 0.55, 32, 24, 192, 32, 256, detach=True)
                    else:
                        its = random.sample(pool, 25)
                        gs = w.gen_batch([fmt_squad(x["question"]) for x in its], bs=32, max_new=24)
                        buf = [(x["question"], g) for x, g in zip(its, gs) if not is_trivial(g)]
                        pr = 1.0
                    w.train_epoch(buf, fmt_squad, bs=8, max_len=256)
                    ev = w.eval_task(vault, "squad", bs=32)
                    rows.append({"arm": arm, "seed": seed, "generation": gen, **ev, "pass_rate": pr})
                    pd.DataFrame(rows).to_csv(csv_p, index=False)
                    if gen in {1, 5, 10, 15}:
                        print(f"  [LH-0.5B | {arm} | s{seed} | Gen {gen}] {ev} pass={pr:.3f}", flush=True)
    finally:
        w.cleanup()
    return csv_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", choices=["nofw7b", "gold_xsum7b", "refresh7b", "lh05b"],
                    default=["nofw7b", "gold_xsum7b", "refresh7b", "lh05b"])
    ap.add_argument("--output_dir", default="/kaggle/working/results_final_A")
    ap.add_argument("--no_4bit", action="store_true")
    args, _ = ap.parse_known_args()
    os.makedirs(args.output_dir, exist_ok=True)
    produced: List[str] = []

    if any(s in args.stages for s in ["nofw7b", "gold_xsum7b", "refresh7b"]):
        w7 = BicameralModel("Qwen/Qwen2.5-7B-Instruct", tag="7b", use_4bit=not args.no_4bit)
        try:
            if "nofw7b" in args.stages:
                produced.append(stage_no_firewall_7b(w7, args.output_dir, [41, 42, 43]))
                update_bundle(args.output_dir, produced)
            if "gold_xsum7b" in args.stages:
                produced.extend(stage_gold_bicam_xsum_7b(w7, args.output_dir, [41, 42, 43]))
                update_bundle(args.output_dir, produced)
            if "refresh7b" in args.stages:
                produced.append(stage_auditor_refresh_7b(w7, args.output_dir, [41, 42, 43]))
                update_bundle(args.output_dir, produced)
        finally:
            w7.cleanup()

    if "lh05b" in args.stages:
        produced.append(stage_long_horizon_05b(args.output_dir, [41, 42], n_gens=15))
        update_bundle(args.output_dir, produced)

    print("\n[ACCOUNT A ALL DONE]", flush=True)


if __name__ == "__main__":
    main()
