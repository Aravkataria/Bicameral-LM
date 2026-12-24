"""
================================================================================
Bicameral-LM Priority 1 (~25-35 min on Kaggle T4):
  (A) Length-Matched Negative Test (Qwen2.5-7B-Instruct & Llama-3.2-3B-Instruct)
  (B) Middle-Layer (h_{L/2}) Linear Probe (Qwen2.5 0.5B -> 1.5B -> 3B -> 7B)
================================================================================
Directly addresses the two sharpest reviewer questions:
  1. Does Chamber 2 separate correct vs. wrong answers when token length is
     strictly matched (eliminating the conciseness shortcut)?
  2. Why does N_crit appear around 0.66B-0.82B? Does linear separability of
     semantic correctness in h_{L/2} increase across 0.5B -> 7B?

Usage on Kaggle (after `!pip install -q -U bitsandbytes>=0.46.1` + HF_TOKEN):
  !python /kaggle/working/kaggle_length_matched_and_probe.py
  # Optional fast subset:
  !python /kaggle/working/kaggle_length_matched_and_probe.py --skip_llama
================================================================================
"""

import os
import re
import gc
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

import sys

if "--no_4bit" not in sys.argv:
    try:
        _bnb_ver = importlib.metadata.version("bitsandbytes")
        _bnb_parts = tuple(int(x) for x in _bnb_ver.split(".")[:3] if x.isdigit())
        if _bnb_parts < (0, 46, 1):
            raise RuntimeError(
                f"bitsandbytes {_bnb_ver} < 0.46.1 is preinstalled. "
                "Run `!pip install -q -U bitsandbytes>=0.46.1` and restart the kernel."
            )
    except importlib.metadata.PackageNotFoundError:
        raise RuntimeError("bitsandbytes not installed. Run `!pip install -q -U bitsandbytes>=0.46.1` first.")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model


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


def compute_auroc(y_true: List[int], y_score: List[float]) -> float:
    clean = [0.0 if (isinstance(s, float) and math.isnan(s)) else float(s) for s in y_score]
    pairs = sorted(zip(clean, y_true), key=lambda x: x[0])
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum, i = 0.0, 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        rank_sum += sum(pairs[k][1] for k in range(i, j)) * avg_rank
        i = j
    return round((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg), 4)


def sanitize_generation(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"</?think>", "", text)
    for marker in ["\nQuestion:", "\nUser:", "<|im_end|>", "<|endoftext|>"]:
        if marker in text:
            text = text.split(marker)[0]
    return text.strip()


def format_qa_prompt(q: str) -> str:
    return f"Question: {q}\nAnswer:"


def format_audit_pair(q: str, a: str) -> str:
    return f"Question: {q}\nProposed Answer: {a}"


def load_squad_splits(seed: int = 42, n_vault: int = 200, n_calib: int = 300):
    url = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
    local_p = os.path.join(tempfile.gettempdir(), "squad_dev_v1.1.json")
    if not os.path.exists(local_p):
        urllib.request.urlretrieve(url, local_p)
    raw = json.load(open(local_p, "r", encoding="utf-8"))
    articles = []
    for art in raw["data"]:
        qas = []
        for para in art["paragraphs"]:
            for qa in para["qas"]:
                if qa["answers"]:
                    qas.append({"question": qa["question"].strip(), "answer": qa["answers"][0]["text"].strip()})
        if qas:
            articles.append(qas)
    rng = random.Random(seed)
    rng.shuffle(articles)
    mid = len(articles) // 2
    vault = [x for a in articles[:mid] for x in a][:n_vault]
    calib = [x for a in articles[mid:] for x in a][:n_calib]
    return vault, calib


def build_length_matched_eval(items: List[Dict], seed: int = 123) -> List[Tuple[str, str, int]]:
    """Pair each gold answer with a wrong answer from another question having exact/near-exact word count."""
    rng = random.Random(seed)
    by_len: Dict[int, List[str]] = {}
    for it in items:
        wc = max(1, len(it["answer"].split()))
        by_len.setdefault(wc, []).append(it["answer"])
    pairs = []
    for it in items:
        q, gold = it["question"], it["answer"]
        wc = max(1, len(gold.split()))
        cands = [a for a in by_len.get(wc, []) if normalize_answer(a) != normalize_answer(gold)]
        if not cands:
            for d in (1, -1, 2, -2):
                cands = [a for a in by_len.get(wc + d, []) if normalize_answer(a) != normalize_answer(gold)]
                if cands:
                    break
        if not cands:
            continue
        neg = rng.choice(cands)
        pairs.append((q, gold, 1))
        pairs.append((q, neg, 0))
    return pairs


class BicameralProbeWrapper:
    def __init__(self, model_id: str, use_4bit: bool = True):
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        if use_4bit:
            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            base = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto")
        else:
            dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
            base = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map="auto")
        cfg = base.config
        self.num_layers = int(cfg.num_hidden_layers)
        self.split_idx = self.num_layers // 2
        self.hidden_size = int(cfg.hidden_size)

        gen_lora = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.05, task_type="CAUSAL_LM")
        self.peft_model = get_peft_model(base, gen_lora, adapter_name="generator")
        aud_lora = LoraConfig(
            r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.05,
            layers_to_transform=list(range(self.split_idx, self.num_layers)), task_type="CAUSAL_LM",
        )
        self.peft_model.add_adapter("auditor", aud_lora)
        self.peft_model.set_adapter("generator")

        head_dev = self._norm().weight.device
        self.head = nn.Sequential(
            nn.Linear(self.hidden_size, 256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1),
        ).to(device=head_dev, dtype=torch.float32)

    def _layers(self): return self.peft_model.base_model.model.model.layers
    def _embed(self): return self.peft_model.base_model.model.model.embed_tokens
    def _norm(self): return self.peft_model.base_model.model.model.norm
    def _rotary(self): return getattr(self.peft_model.base_model.model.model, "rotary_emb", None)

    @staticmethod
    def _move_pe(pe, dev):
        if pe is None: return None
        return tuple(t.to(dev) for t in pe) if isinstance(pe, tuple) else pe.to(dev)

    def _forward_trunk(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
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
        return h.detach(), mask, pos_ids, pos_emb

    def forward_chamber_2(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h_cal, mask, pos_ids, pos_emb = self._forward_trunk(input_ids, attention_mask)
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
            head_dev = next(self.head.parameters()).device
            return self.head(pooled.to(device=head_dev, dtype=torch.float32)).squeeze(-1)
        finally:
            self.peft_model.set_adapter("generator")

    @torch.no_grad()
    def extract_mid_hidden(self, texts: List[str], batch_size: int = 8) -> np.ndarray:
        self.tokenizer.padding_side = "left"
        feats = []
        for i in range(0, len(texts), batch_size):
            tok = self.tokenizer(texts[i:i+batch_size], return_tensors="pt", padding=True, truncation=True, max_length=256)
            h_cal, _, _, _ = self._forward_trunk(tok["input_ids"], tok["attention_mask"])
            m = tok["attention_mask"].to(h_cal.device).unsqueeze(-1).to(h_cal.dtype)
            pooled = (h_cal * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            feats.append(pooled.float().cpu().numpy())
        return np.vstack(feats)

    @torch.no_grad()
    def generate_batch(self, prompts: List[str], batch_size: int = 16, max_new_tokens: int = 24) -> List[str]:
        self.peft_model.set_adapter("generator")
        self.tokenizer.padding_side = "left"
        outs = []
        for i in range(0, len(prompts), batch_size):
            tok = self.tokenizer(prompts[i:i+batch_size], return_tensors="pt", padding=True, truncation=True, max_length=192)
            dev = self._embed().weight.device
            gen = self.peft_model.generate(
                input_ids=tok["input_ids"].to(dev),
                attention_mask=tok["attention_mask"].to(dev),
                max_new_tokens=max_new_tokens,
                do_sample=True, temperature=0.7, top_p=0.9,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            prompt_len = tok["input_ids"].shape[1]
            for seq in gen[:, prompt_len:]:
                outs.append(sanitize_generation(self.tokenizer.decode(seq, skip_special_tokens=True)))
        return outs

    @torch.no_grad()
    def score_pairs(self, texts: List[str], batch_size: int = 8) -> List[float]:
        self.tokenizer.padding_side = "left"
        scores = []
        for i in range(0, len(texts), batch_size):
            tok = self.tokenizer(texts[i:i+batch_size], return_tensors="pt", padding=True, truncation=True, max_length=256)
            logits = self.forward_chamber_2(tok["input_ids"], tok["attention_mask"])
            scores.extend(torch.sigmoid(logits).float().cpu().tolist())
        return scores


def calibrate_auditor(wrapper: BicameralProbeWrapper, calib: List[Dict], epochs: int = 3, batch_size: int = 4):
    prompts = [format_qa_prompt(x["question"]) for x in calib]
    negs = wrapper.generate_batch(prompts, batch_size=16, max_new_tokens=24)
    pairs = []
    for x, n in zip(calib, negs):
        pairs.append((format_audit_pair(x["question"], x["answer"]), 1))
        if normalize_answer(n) != normalize_answer(x["answer"]):
            pairs.append((format_audit_pair(x["question"], n), 0))
    random.shuffle(pairs)
    split = int(0.8 * len(pairs))
    tr, va = pairs[:split], pairs[split:]

    aud_params = [p for n, p in wrapper.peft_model.named_parameters() if "auditor" in n and p.requires_grad]
    opt = torch.optim.AdamW(list(aud_params) + list(wrapper.head.parameters()), lr=2e-4)
    bce = nn.BCEWithLogitsLoss()

    for _ in range(epochs):
        random.shuffle(tr)
        for i in range(0, len(tr), batch_size):
            chunk = tr[i:i+batch_size]
            tok = wrapper.tokenizer([c[0] for c in chunk], return_tensors="pt", padding=True, truncation=True, max_length=256)
            y = torch.tensor([c[1] for c in chunk], dtype=torch.float32, device=next(wrapper.head.parameters()).device)
            opt.zero_grad()
            logits = wrapper.forward_chamber_2(tok["input_ids"], tok["attention_mask"])
            loss = bce(logits, y)
            loss.backward()
            opt.step()

    va_scores = wrapper.score_pairs([v[0] for v in va], batch_size=8)
    va_y = [v[1] for v in va]
    va_len = [-len(v[0].split("Proposed Answer:")[-1].split()) for v in va]
    return compute_auroc(va_y, va_scores), compute_auroc(va_y, va_len)


def eval_linear_probe(X: np.ndarray, y: np.ndarray) -> float:
    if len(np.unique(y)) < 2 or min((y == 0).sum(), (y == 1).sum()) < 5:
        return 0.5
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    aucs = []
    for tr_idx, va_idx in skf.split(X, y):
        clf = LogisticRegression(C=0.5, max_iter=500)
        clf.fit(X[tr_idx], y[tr_idx])
        probs = clf.predict_proba(X[va_idx])[:, 1]
        aucs.append(compute_auroc(y[va_idx].tolist(), probs.tolist()))
    return round(float(np.mean(aucs)), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", default="/kaggle/working/results_priority1")
    ap.add_argument("--skip_llama", action="store_true")
    ap.add_argument("--no_4bit", action="store_true")
    ap.add_argument("--only_probe_small", action="store_true")
    ap.add_argument("--skip_probe_small", action="store_true")
    args, _ = ap.parse_known_args()
    os.makedirs(args.output_dir, exist_ok=True)

    vault, calib = load_squad_splits(seed=42, n_vault=200, n_calib=300)
    lm_pairs = build_length_matched_eval(vault, seed=123)
    print(f"[DATA] vault={len(vault)}, calib={len(calib)}, length_matched_pairs={len(lm_pairs)}", flush=True)

    summary = {"length_matched": {}, "mid_layer_probe": {}}
    rows = []

    # (A) Length-Matched Negative Test
    lm_targets = [] if args.only_probe_small else [("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B")]
    if not args.skip_llama and not args.only_probe_small:
        lm_targets.append(("meta-llama/Llama-3.2-3B-Instruct", "Llama-3.2-3B"))

    for model_id, label in lm_targets:
        print(f"\n=== (A) Length-Matched Test: {model_id} ===", flush=True)
        w = BicameralProbeWrapper(model_id, use_4bit=not args.no_4bit)
        std_auroc, std_len_auroc = calibrate_auditor(w, calib, epochs=3, batch_size=4)
        lm_texts = [format_audit_pair(q, a) for q, a, _ in lm_pairs]
        lm_y = [y for _, _, y in lm_pairs]
        lm_scores = w.score_pairs(lm_texts, batch_size=8)
        lm_len = [-len(a.split()) for _, a, _ in lm_pairs]

        lm_auroc = compute_auroc(lm_y, lm_scores)
        lm_len_auroc = compute_auroc(lm_y, lm_len)
        pos_mean = float(np.mean([s for s, y in zip(lm_scores, lm_y) if y == 1]))
        neg_mean = float(np.mean([s for s, y in zip(lm_scores, lm_y) if y == 0]))

        res = {
            "std_neural_auroc": std_auroc,
            "std_length_auroc": std_len_auroc,
            "lm_neural_auroc": lm_auroc,
            "lm_length_auroc": lm_len_auroc,
            "lm_pos_mean_p": round(pos_mean, 4),
            "lm_neg_mean_p": round(neg_mean, 4),
            "n_eval_pairs": len(lm_pairs),
        }
        summary["length_matched"][label] = res
        print(f"  [{label}] {res}", flush=True)
        rows.append({"exp": "length_matched", "model": label, **res})
        del w; gc.collect(); torch.cuda.empty_cache()

    # (B) Middle-Layer (h_{L/2}) Linear Probe across Qwen2.5 0.5B -> 7B
    probe_targets = []
    if not args.skip_probe_small:
        probe_targets += [
            ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B"),
            ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B"),
        ]
    if not args.only_probe_small:
        probe_targets += [
            ("Qwen/Qwen2.5-3B-Instruct", "Qwen2.5-3B"),
            ("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B"),
        ]
    for model_id, label in probe_targets:
        print(f"\n=== (B) h_{{L/2}} Linear Probe: {model_id} ===", flush=True)
        w = BicameralProbeWrapper(model_id, use_4bit=not args.no_4bit)
        gens = w.generate_batch([format_qa_prompt(x["question"]) for x in vault], batch_size=16, max_new_tokens=24)
        f1s = np.array([compute_token_f1(g, x["answer"]) for g, x in zip(gens, vault)])
        lens = np.array([len(g.split()) for g in gens])
        y_f1_gt0 = (f1s > 0).astype(int)
        y_f1_ge03 = (f1s >= 0.3).astype(int)
        y_short = (lens <= np.median(lens)).astype(int)

        X_mid = w.extract_mid_hidden([format_audit_pair(x["question"], g) for x, g in zip(vault, gens)], batch_size=8)
        auc_gt0 = eval_linear_probe(X_mid, y_f1_gt0)
        auc_ge03 = eval_linear_probe(X_mid, y_f1_ge03)
        auc_short = eval_linear_probe(X_mid, y_short)

        res_p = {
            "gen0_mean_f1": round(float(f1s.mean()), 4),
            "gen0_mean_len": round(float(lens.mean()), 2),
            "probe_auroc_f1_gt0": auc_gt0,
            "probe_auroc_f1_ge03": auc_ge03,
            "probe_auroc_is_short": auc_short,
            "n_f1_gt0": int(y_f1_gt0.sum()),
            "n_f1_ge03": int(y_f1_ge03.sum()),
        }
        summary["mid_layer_probe"][label] = res_p
        print(f"  [{label}] {res_p}", flush=True)
        rows.append({"exp": "mid_layer_probe", "model": label, **res_p})
        del w; gc.collect(); torch.cuda.empty_cache()

    json_p = os.path.join(args.output_dir, "length_matched_and_probe_summary.json")
    csv_p = os.path.join(args.output_dir, "length_matched_and_probe_results.csv")
    json.dump(summary, open(json_p, "w"), indent=2)
    pd.DataFrame(rows).to_csv(csv_p, index=False)

    bundle = os.path.join(args.output_dir, "priority1_bundle.zip")
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(json_p, arcname=os.path.basename(json_p))
        zf.write(csv_p, arcname=os.path.basename(csv_p))
    print(f"\n[DONE] Saved bundle: {bundle}", flush=True)


if __name__ == "__main__":
    main()
