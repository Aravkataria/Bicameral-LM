"""
================================================================================
Bicameral-LM Final GPU Batch — Account B (~140 min on Kaggle T4 x2)
================================================================================
Balanced to finish at almost the same time as run_final_gpu_A.py (~140 min).

  Stage 1 (~55 min): llama3b_lm_probe
    - meta-llama/Llama-3.2-3B-Instruct (uses HF_TOKEN from env / Kaggle Secret;
      never hardcoded! Skips gracefully if token is absent).
    - Computes frozen h_{L/2} linear-probe AUROC (unmatched vs length-matched)
      + runs Bicameral_Unmatched vs Bicameral_LengthMatched recursive loop
      (SQuAD, N_train=25, G=5, seeds [41, 42, 43], tau=0.55).

  Stage 2 (~85 min): smollm2_17b_full
    - HuggingFaceTB/SmolLM2-1.7B-Instruct (public, no HF token required).
    - Adds a 5th full-loop scale point to the empirical scaling curve:
      Baseline_Unconstrained vs Length_Control_6w vs True_Bicameral_LM
      (SQuAD, N_train=25, G=5, seeds [41, 42, 43], tau=0.55).

Updates /kaggle/working/results_final_B/final_gpu_B_bundle.zip after EVERY stage.

Usage on Kaggle (T4 x2):
  !python /kaggle/working/run_final_gpu_B.py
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
# Helpers
# ------------------------------------------------------------------------------
def get_hf_token():
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return None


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
    for m in ["\nQuestion:", "\nUser:", "<|im_end|>", "<|eot_id|>", "<|endoftext|>"]:
        if m in text:
            text = text.split(m)[0]
    return text.strip()


def is_trivial(text: str) -> bool:
    c = text.strip().lower()
    return not c or c in {"none", "null", "n/a", "na", "unknown"}


def fmt_squad(q: str) -> str: return f"Question: {q}\nAnswer:"
def fmt_audit(q: str, a: str) -> str: return f"Question: {q}\nProposed Answer: {a}"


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


def build_length_matched_pairs(items: List[Dict], seed: int = 123) -> List[Tuple[str, str, int]]:
    rng = random.Random(seed)
    by_len: Dict[int, List[str]] = {}
    for it in items:
        by_len.setdefault(max(1, len(it["answer"].split())), []).append(it["answer"])
    pairs = []
    for it in items:
        q, gold = it["question"], it["answer"]
        wc = max(1, len(gold.split()))
        cands = [a for a in by_len.get(wc, []) if normalize_answer(a) != normalize_answer(gold)]
        if not cands:
            for d in (1, -1, 2, -2):
                cands = [a for a in by_len.get(wc + d, []) if normalize_answer(a) != normalize_answer(gold)]
                if cands: break
        if not cands: continue
        pairs.append((q, gold, 1))
        pairs.append((q, rng.choice(cands), 0))
    return pairs


def _collate_masked(tokenizer, pairs: List[Tuple[str, str]], max_len: int = 256):
    seqs, labs = [], []
    for x, y in pairs:
        p = fmt_squad(x)
        p_ids = tokenizer(p, add_special_tokens=True)["input_ids"]
        f_ids = tokenizer(p + " " + y, add_special_tokens=True, truncation=True, max_length=max_len)["input_ids"]
        if len(f_ids) <= len(p_ids): continue
        seqs.append(f_ids)
        labs.append([-100] * len(p_ids) + f_ids[len(p_ids):])
    if not seqs: return None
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
    def __init__(self, pool: List[Dict]):
        self.base = list(pool); self.q: List[Dict] = []; self._refill()

    def _refill(self):
        c = list(self.base); random.shuffle(c); self.q.extend(c)

    def take(self, n: int) -> List[Dict]:
        while len(self.q) < n: self._refill()
        out, self.q = self.q[:n], self.q[n:]
        return out


# ------------------------------------------------------------------------------
# Wrapper
# ------------------------------------------------------------------------------
class BicameralModel:
    def __init__(self, model_id: str, tag: str, use_4bit: bool = True, token: str = None):
        self.tag = tag
        tok_kw = {"token": token} if token else {}
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, **tok_kw)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        if use_4bit and torch.cuda.is_available():
            bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
            base = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto", **tok_kw)
        else:
            dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
            base = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map="auto", **tok_kw)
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
        self.init_dir = os.path.join(tempfile.gettempdir(), f"init_fb_{tag}_{os.getpid()}")
        os.makedirs(self.init_dir, exist_ok=True)
        self.peft_model.save_pretrained(self.init_dir, selected_adapters=["generator", "auditor"])
        self.init_head = {k: v.detach().cpu().clone() for k, v in self.head.state_dict().items()}

    def cleanup(self):
        shutil.rmtree(self.init_dir, ignore_errors=True)
        del self.peft_model, self.head, self.tokenizer
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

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

    @torch.inference_mode()
    def extract_mid_hidden(self, texts: List[str], bs: int = 16, max_len: int = 256) -> np.ndarray:
        """Mean-pooled frozen h_{L/2} states for linear-probe check."""
        self.tokenizer.padding_side = "left"
        emb_dev = self._embed().weight.device
        rot = self._rotary()
        feats = []
        with self.peft_model.disable_adapter():
            for i in range(0, len(texts), bs):
                tok = self.tokenizer(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=max_len)
                ids, attn = tok["input_ids"], tok["attention_mask"]
                bsz, seqlen = ids.shape
                pos_ids = torch.arange(seqlen, device=emb_dev).unsqueeze(0).expand(bsz, -1)
                h = self._embed()(ids.to(emb_dev))
                pos_emb = rot(h, pos_ids) if rot is not None else None
                neg_inf = torch.finfo(h.dtype).min
                causal = torch.triu(torch.full((seqlen, seqlen), neg_inf, device=emb_dev, dtype=h.dtype), diagonal=1).unsqueeze(0).unsqueeze(0)
                mask = causal.masked_fill(attn.to(emb_dev)[:, None, None, :] == 0, neg_inf)
                for layer in self._layers()[:self.split_idx]:
                    ldev = next(layer.parameters()).device
                    out = layer(h.to(ldev), attention_mask=mask.to(ldev), position_ids=pos_ids.to(ldev), position_embeddings=self._move_pe(pos_emb, ldev))
                    h = out[0] if isinstance(out, tuple) else out
                m = attn.to(h.device).unsqueeze(-1).to(h.dtype)
                pooled = ((h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)).float().cpu().numpy()
                feats.append(pooled)
        return np.vstack(feats)

    def forward_c2(self, input_ids, attention_mask):
        bsz, seqlen = input_ids.shape
        emb_dev = self._embed().weight.device
        pos_ids = torch.arange(seqlen, device=emb_dev).unsqueeze(0).expand(bsz, -1)
        rot = self._rotary()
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
    def score_batch(self, texts, bs=16, max_len=256):
        self.tokenizer.padding_side = "left"
        sc = []
        for i in range(0, len(texts), bs):
            tok = self.tokenizer(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=max_len)
            sc.extend(torch.sigmoid(self.forward_c2(tok["input_ids"], tok["attention_mask"])).float().cpu().tolist())
        return sc

    def calib(self, pairs, epochs=3, bs=16, max_len=256):
        self.reset_aud()
        params = [p for n, p in self.peft_model.named_parameters() if "auditor" in n and p.requires_grad]
        opt = torch.optim.AdamW(params + list(self.head.parameters()), lr=2e-4)
        bce = nn.BCEWithLogitsLoss()
        for _ in range(epochs):
            random.shuffle(pairs)
            for i in range(0, len(pairs), bs):
                ch = pairs[i:i + bs]
                tok = self.tokenizer([c[0] for c in ch], return_tensors="pt", padding=True, truncation=True, max_length=max_len)
                y = torch.tensor([c[1] for c in ch], dtype=torch.float32, device=self.head_dev)
                opt.zero_grad(set_to_none=True)
                bce(self.forward_c2(tok["input_ids"], tok["attention_mask"]), y).backward()
                opt.step()

    def train_epoch(self, buf, bs=8, max_len=256):
        self.peft_model.set_adapter("generator")
        opt = torch.optim.AdamW([p for n, p in self.peft_model.named_parameters() if "generator" in n and p.requires_grad], lr=2e-4)
        dev = self._embed().weight.device
        shuf = list(buf); random.shuffle(shuf)
        for i in range(0, len(shuf), bs):
            b = _collate_masked(self.tokenizer, shuf[i:i + bs], max_len=max_len)
            if b is None: continue
            ids, attn, lab = b
            opt.zero_grad(set_to_none=True)
            self.peft_model(input_ids=ids.to(dev), attention_mask=attn.to(dev), labels=lab.to(dev)).loss.backward()
            opt.step()

    @torch.inference_mode()
    def eval_squad(self, vault, bs=24):
        gens = self.gen_batch([fmt_squad(x["question"]) for x in vault], bs=bs, max_new=24)
        lens = [len(g.split()) for g in gens]
        f1 = float(np.mean([compute_token_f1(g, x["answer"]) for g, x in zip(gens, vault)]))
        sub = [(x["question"], x["answer"]) for x in vault[:150]]
        dev = self._embed().weight.device
        nll, toks = 0.0, 0
        for i in range(0, len(sub), 8):
            b = _collate_masked(self.tokenizer, sub[i:i + 8], max_len=256)
            if b is None: continue
            ids, attn, lab = b
            nt = int((lab != -100).sum().item())
            if nt == 0: continue
            nll += float(self.peft_model(input_ids=ids.to(dev), attention_mask=attn.to(dev), labels=lab.to(dev)).loss.item()) * nt
            toks += nt
        return {"f1": round(f1, 4), "vault_ppl": round(math.exp(min(nll / max(toks, 1), 20.0)), 2), "mean_length": round(float(np.mean(lens)), 2)}


def _fill_filtered(w, pool, mode, n_need=25, tau=0.55, gen_bs=24, max_attempts=208):
    stream = CandidateStream(pool)
    filt, rej, att = [], [], 0
    while len(filt) < n_need and att < max_attempts:
        its = stream.take(min(gen_bs, max_attempts - att))
        gs = w.gen_batch([fmt_squad(x["question"]) for x in its], bs=gen_bs, max_new=24)
        if mode == "length6":
            scs = [1.0 if (not is_trivial(g) and len(g.split()) <= 6) else 0.0 for g in gs]
        else:
            scs = w.score_batch([fmt_audit(x["question"], g) for x, g in zip(its, gs)], bs=16)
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
    if len(filt) < n_need and mode != "length6" and rej:
        rej.sort(key=lambda t: t[0], reverse=True)
        for _, qf, gf in rej[:n_need - len(filt)]:
            filt.append((qf, gf)); n_fb += 1
    return filt, pr, n_adm, n_fb


def update_bundle(out_dir: str, files: List[str]):
    bp = os.path.join(out_dir, "final_gpu_B_bundle.zip")
    with zipfile.ZipFile(bp, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(set(files)):
            if os.path.exists(p):
                zf.write(p, arcname=os.path.basename(p))
    print(f"[BUNDLE] Updated {bp} ({len(set(files))} files)", flush=True)


# ------------------------------------------------------------------------------
# Stages
# ------------------------------------------------------------------------------
def stage_llama3b(out_dir: str, use_4bit: bool) -> List[str]:
    print("\n================ STAGE 1: llama3b_lm_probe (Llama-3.2-3B-Instruct) ================", flush=True)
    tok = get_hf_token()
    if not tok:
        print("  [SKIP] No HF_TOKEN found in env or Kaggle Secrets (meta-llama/Llama-3.2-3B-Instruct is gated).", flush=True)
        return []
    csv_p = os.path.join(out_dir, "llama3b_lm_recursive.csv")
    json_p = os.path.join(out_dir, "llama3b_probe_summary.json")
    rows = pd.read_csv(csv_p).to_dict("records") if os.path.exists(csv_p) else []
    done = {(r["arm"], int(r["seed"]), int(r["generation"])) for r in rows}
    vault, calib, pool = load_squad(seed=42)
    w = BicameralModel("meta-llama/Llama-3.2-3B-Instruct", tag="llama3b", use_4bit=use_4bit, token=tok)
    try:
        csplit = list(calib); random.Random(42).shuffle(csplit)
        cval, ctr = csplit[:60], csplit[60:]
        # Linear probe on frozen h_{L/2}
        lm_tr = build_length_matched_pairs(ctr, seed=101)
        lm_va = build_length_matched_pairs(cval, seed=202)
        Xtr = w.extract_mid_hidden([fmt_audit(q, a) for q, a, _ in lm_tr])
        ytr = np.array([y for _, _, y in lm_tr])
        Xva = w.extract_mid_hidden([fmt_audit(q, a) for q, a, _ in lm_va])
        yva = [y for _, _, y in lm_va]
        # Ridge-closed-form linear probe (no sklearn dependency)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xn, Xvn = (Xtr - mu) / sd, (Xva - mu) / sd
        wt = np.linalg.solve(Xn.T @ Xn + 10.0 * np.eye(Xn.shape[1]), Xn.T @ (ytr - 0.5))
        probe_auc = compute_auroc(yva, (Xvn @ wt).tolist())
        probe_len_auc = compute_auroc(yva, [-len(a.split()) for _, a, _ in lm_va])
        summary = {"model": "Llama-3.2-3B-Instruct", "h_mid_lm_probe_auroc": probe_auc, "h_mid_lm_length_auroc": probe_len_auc}

        for arm in ["Bicameral_Unmatched", "Bicameral_LengthMatched"]:
            random.seed(42); np.random.seed(42); torch.manual_seed(42)
            w.reset_gen()
            if arm == "Bicameral_LengthMatched":
                tr_pairs = [(fmt_audit(q, a), y) for q, a, y in lm_tr]
            else:
                negs = w.gen_batch([fmt_squad(x["question"]) for x in ctr], bs=24, max_new=24)
                tr_pairs = [(fmt_audit(x["question"], x["answer"]), 1) for x in ctr] + [
                    (fmt_audit(x["question"], n), 0) for x, n in zip(ctr, negs)
                    if not is_trivial(n) and normalize_answer(n) != normalize_answer(x["answer"])
                ]
            w.calib(tr_pairs, epochs=3, bs=16, max_len=256)
            lm_sc = w.score_batch([fmt_audit(q, a) for q, a, _ in lm_va], bs=16)
            pr_A = w.score_batch([fmt_audit(x["question"], "A") for x in cval[:20]], bs=16)
            summary[arm] = {
                "lm_val_neural_auroc": compute_auroc(yva, lm_sc),
                "probe_A_mean": round(float(np.mean(pr_A)), 4),
                "probe_A_pass_rate": round(float(np.mean([s >= 0.55 for s in pr_A])), 4),
            }
            json.dump(summary, open(json_p, "w", encoding="utf-8"), indent=2)
            for seed in [41, 42, 43]:
                if all((arm, seed, g) in done for g in range(6)): continue
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                w.reset_gen()
                if (arm, seed, 0) not in done:
                    ev0 = w.eval_squad(vault)
                    rows.append({"model": "Llama-3.2-3B", "arm": arm, "seed": seed, "generation": 0, **ev0, "pass_rate": 1.0, "n_admitted": 0, "n_fallback": 0})
                    pd.DataFrame(rows).to_csv(csv_p, index=False)
                for gen in tqdm(range(1, 6), desc=f"Llama3B {arm} s{seed}"):
                    if (arm, seed, gen) in done: continue
                    buf, pr, adm, fb = _fill_filtered(w, pool, "neural", 25, 0.55, 24, 208)
                    w.train_epoch(buf, bs=8, max_len=256)
                    ev = w.eval_squad(vault)
                    rows.append({"model": "Llama-3.2-3B", "arm": arm, "seed": seed, "generation": gen, **ev, "pass_rate": pr, "n_admitted": adm, "n_fallback": fb})
                    pd.DataFrame(rows).to_csv(csv_p, index=False)
                    print(f"  [Llama3B | {arm} | s{seed} | Gen {gen}] {ev} pass={pr:.3f}", flush=True)
    finally:
        w.cleanup()
    return [csv_p, json_p]


def stage_smollm2_17b(out_dir: str, use_4bit: bool) -> str:
    print("\n================ STAGE 2: smollm2_17b_full (SmolLM2-1.7B-Instruct, Gen 0-5) ================", flush=True)
    csv_p = os.path.join(out_dir, "smollm2_17b_full.csv")
    rows = pd.read_csv(csv_p).to_dict("records") if os.path.exists(csv_p) else []
    done = {(r["arm"], int(r["seed"]), int(r["generation"])) for r in rows}
    vault, calib, pool = load_squad(seed=42)
    w = BicameralModel("HuggingFaceTB/SmolLM2-1.7B-Instruct", tag="smollm2_17b", use_4bit=use_4bit)
    try:
        random.seed(42); np.random.seed(42); torch.manual_seed(42)
        negs = w.gen_batch([fmt_squad(x["question"]) for x in calib], bs=24, max_new=24)
        pairs = [(fmt_audit(x["question"], x["answer"]), 1) for x in calib] + [
            (fmt_audit(x["question"], n), 0) for x, n in zip(calib, negs)
            if not is_trivial(n) and normalize_answer(n) != normalize_answer(x["answer"])
        ]
        w.calib(pairs, epochs=3, bs=16, max_len=256)
        for arm in ["Baseline_Unconstrained", "Length_Control_6w", "True_Bicameral_LM"]:
            for seed in [41, 42, 43]:
                if all((arm, seed, g) in done for g in range(6)): continue
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                w.reset_gen()
                if (arm, seed, 0) not in done:
                    ev0 = w.eval_squad(vault)
                    rows.append({"model": "SmolLM2-1.7B", "arm": arm, "seed": seed, "generation": 0, **ev0, "pass_rate": 1.0, "n_admitted": 0, "n_fallback": 0})
                    pd.DataFrame(rows).to_csv(csv_p, index=False)
                for gen in tqdm(range(1, 6), desc=f"SmolLM2-1.7B {arm} s{seed}"):
                    if (arm, seed, gen) in done: continue
                    if arm == "Baseline_Unconstrained":
                        its = random.sample(pool, 25)
                        gs = w.gen_batch([fmt_squad(x["question"]) for x in its], bs=24, max_new=24)
                        buf = [(x["question"], g) for x, g in zip(its, gs) if not is_trivial(g)]
                        pr, adm, fb = 1.0, len(buf), 0
                    elif arm == "Length_Control_6w":
                        buf, pr, adm, fb = _fill_filtered(w, pool, "length6", 25, 0.55, 24, 208)
                    else:
                        buf, pr, adm, fb = _fill_filtered(w, pool, "neural", 25, 0.55, 24, 208)
                    if buf:
                        w.train_epoch(buf, bs=8, max_len=256)
                    ev = w.eval_squad(vault)
                    rows.append({"model": "SmolLM2-1.7B", "arm": arm, "seed": seed, "generation": gen, **ev, "pass_rate": pr, "n_admitted": adm, "n_fallback": fb})
                    pd.DataFrame(rows).to_csv(csv_p, index=False)
                    print(f"  [SmolLM2-1.7B | {arm} | s{seed} | Gen {gen}] {ev} pass={pr:.3f}", flush=True)
    finally:
        w.cleanup()
    return csv_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", choices=["llama3b", "smollm2"], default=["llama3b", "smollm2"])
    ap.add_argument("--output_dir", default="/kaggle/working/results_final_B")
    ap.add_argument("--no_4bit", action="store_true")
    args, _ = ap.parse_known_args()
    os.makedirs(args.output_dir, exist_ok=True)
    produced: List[str] = []

    if "llama3b" in args.stages:
        produced.extend(stage_llama3b(args.output_dir, use_4bit=not args.no_4bit))
        update_bundle(args.output_dir, produced)
    if "smollm2" in args.stages:
        produced.append(stage_smollm2_17b(args.output_dir, use_4bit=not args.no_4bit))
        update_bundle(args.output_dir, produced)

    print("\n[ACCOUNT B ALL DONE]", flush=True)


if __name__ == "__main__":
    main()
