"""
================================================================================
Bicameral-LM: Quick Eval #3 — Chamber 2 Score vs. True Semantic Correctness
================================================================================
Lightweight evaluation script (no multi-generation training) that calibrates
Chamber 2 once per scale on SQuAD v1.1, generates Gen 0 outputs on n_vault=200
held-out prompts, and measures how well Chamber 2's score predicts true SQuAD
Token F1 (Spearman rho, Pearson r, AUROC for F1 > 0 and F1 >= 0.3, and mean
score separation between F1 > 0 vs. F1 == 0).

Outputs saved to `--output_dir` (default `/kaggle/working/results_eval3`):
  - chamber2_correctness_summary.csv
  - chamber2_correctness_per_item.csv
  - chamber2_correctness_eval.zip
================================================================================
"""

import os
import re
import gc
import math
import json
import string
import random
import tempfile
import zipfile
import argparse
import urllib.request
from typing import List, Dict, Any, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model


# ------------------------------------------------------------------------------
# 1. Metrics & Text Helpers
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


def compute_auroc(y_true: List[int], y_score: List[float]) -> float:
    clean_scores = [0.0 if (isinstance(s, float) and math.isnan(s)) else float(s) for s in y_score]
    pairs = sorted(zip(clean_scores, y_true), key=lambda x: x[0])
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        pos_in_tie = sum(pairs[k][1] for k in range(i, j))
        rank_sum += pos_in_tie * avg_rank
        i = j
    return round((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg), 4)


def pearson_r(x: List[float], y: List[float]) -> float:
    xa, ya = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if xa.size < 2 or xa.std() == 0 or ya.std() == 0:
        return 0.0
    return round(float(np.corrcoef(xa, ya)[0, 1]), 4)


def spearman_rho(x: List[float], y: List[float]) -> float:
    rx = pd.Series(x).rank(method="average").to_numpy(dtype=np.float64)
    ry = pd.Series(y).rank(method="average").to_numpy(dtype=np.float64)
    return pearson_r(rx.tolist(), ry.tolist())


def sanitize_generation(text: str) -> str:
    for marker in ["\nQuestion:", "\nUser:", "<|im_end|>", "<|endoftext|>"]:
        if marker in text:
            text = text.split(marker)[0]
    return text.strip()


def format_qa_prompt(q: str) -> str:
    return f"Question: {q}\nAnswer:"


def format_audit_pair(q: str, a: str) -> str:
    return f"Question: {q}\nProposed Answer: {a}"


# ------------------------------------------------------------------------------
# 2. Disjoint SQuAD v1.1 Split
# ------------------------------------------------------------------------------
def load_squad_splits(seed: int = 42, n_vault: int = 200, n_calib: int = 300):
    os.makedirs("data", exist_ok=True)
    squad_path = "data/squad_train_v1.1.json"
    if not os.path.exists(squad_path):
        urllib.request.urlretrieve("https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json", squad_path)
    with open(squad_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    articles = []
    for art in raw["data"]:
        qas = []
        for para in art["paragraphs"]:
            for qa in para["qas"]:
                if qa["answers"]:
                    qas.append({"question": qa["question"], "answer": qa["answers"][0]["text"]})
        if qas:
            articles.append(qas)
    rng = random.Random(seed)
    rng.shuffle(articles)
    flat = [qa for art in articles for qa in art]
    vault = flat[:n_vault]
    calib = flat[n_vault : n_vault + n_calib]
    return vault, calib


# ------------------------------------------------------------------------------
# 3. Zero-Copy Dual-Adapter Bicameral Wrapper
# ------------------------------------------------------------------------------
class ZeroCopyBicameralWrapper(nn.Module):
    def __init__(self, model_id: str, use_4bit: bool = True):
        super().__init__()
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
            base = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, device_map="auto")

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
            nn.Linear(self.hidden_size, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        ).to(device=head_dev, dtype=torch.float32)

    def _layers(self):
        return self.peft_model.base_model.model.model.layers

    def _embed(self):
        return self.peft_model.base_model.model.model.embed_tokens

    def _norm(self):
        return self.peft_model.base_model.model.model.norm

    def _rotary(self):
        return getattr(self.peft_model.base_model.model.model, "rotary_emb", None)

    @staticmethod
    def _move_pe(pos_emb, dev):
        if pos_emb is None:
            return None
        if isinstance(pos_emb, tuple):
            return tuple(t.to(dev) for t in pos_emb)
        return pos_emb.to(dev)

    def forward_chamber_2(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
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
                for layer in self._layers()[: self.split_idx]:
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
            for layer in self._layers()[self.split_idx :]:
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
            head_dev = next(self.head.parameters()).device
            return self.head(pooled.to(device=head_dev, dtype=torch.float32)).squeeze(-1)
        finally:
            self.peft_model.set_adapter("generator")

    @torch.no_grad()
    def generate_batch(self, prompts: List[str], max_new_tokens: int = 48) -> List[str]:
        self.peft_model.set_adapter("generator")
        self.peft_model.eval()
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=384)
        dev = self._embed().weight.device
        out = self.peft_model.generate(
            input_ids=enc["input_ids"].to(dev),
            attention_mask=enc["attention_mask"].to(dev),
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        plen = enc["input_ids"].shape[1]
        return [sanitize_generation(self.tokenizer.decode(out[i, plen:], skip_special_tokens=True)) for i in range(len(prompts))]

    @torch.no_grad()
    def score_batch(self, pairs: List[str]) -> List[float]:
        self.peft_model.eval()
        self.head.eval()
        enc = self.tokenizer(pairs, return_tensors="pt", padding=True, truncation=True, max_length=320)
        logits = self.forward_chamber_2(enc["input_ids"], enc["attention_mask"])
        return torch.sigmoid(logits).cpu().tolist()


# ------------------------------------------------------------------------------
# 4. Chamber 2 Calibration
# ------------------------------------------------------------------------------
class PairDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int]):
        self.texts = texts
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.texts[idx], self.labels[idx]


def calibrate_auditor(wrapper: ZeroCopyBicameralWrapper, calib: List[Dict[str, str]], max_new_tokens: int = 48, epochs: int = 3) -> Dict[str, float]:
    texts, labels, lens = [], [], []
    n_train_cal = int(len(calib) * 0.8)
    for i in tqdm(range(0, len(calib), 16), desc="Mining Calib Negatives", leave=False):
        batch = calib[i : i + 16]
        gens = wrapper.generate_batch([format_qa_prompt(x["question"]) for x in batch], max_new_tokens=max_new_tokens)
        for item, g in zip(batch, gens):
            texts.append(format_audit_pair(item["question"], item["answer"]))
            labels.append(1)
            lens.append(len(item["answer"].split()))
            neg = g if (g and compute_token_f1(g, item["answer"]) < 0.35) else "I cannot verify that answer."
            texts.append(format_audit_pair(item["question"], neg))
            labels.append(0)
            lens.append(len(neg.split()))

    tr_texts, tr_labels = texts[: 2 * n_train_cal], labels[: 2 * n_train_cal]
    va_texts, va_labels, va_lens = texts[2 * n_train_cal :], labels[2 * n_train_cal :], lens[2 * n_train_cal :]

    aud_params = [p for n, p in wrapper.peft_model.named_parameters() if "auditor" in n and p.requires_grad] + list(wrapper.head.parameters())
    opt = torch.optim.AdamW(aud_params, lr=2e-4)
    bce = nn.BCEWithLogitsLoss()

    def collate(b):
        tx, lb = zip(*b)
        enc = wrapper.tokenizer(list(tx), return_tensors="pt", padding=True, truncation=True, max_length=320)
        return enc["input_ids"], enc["attention_mask"], torch.tensor(lb, dtype=torch.float32)

    dl = DataLoader(PairDataset(tr_texts, tr_labels), batch_size=16, shuffle=True, collate_fn=collate)
    wrapper.peft_model.train()
    wrapper.head.train()
    for _ in tqdm(range(epochs), desc="Auditor Epochs", leave=False):
        for ids, mask, y in dl:
            opt.zero_grad()
            logits = wrapper.forward_chamber_2(ids, mask)
            loss = bce(logits, y.to(logits.device))
            loss.backward()
            opt.step()

    preds = []
    for i in range(0, len(va_texts), 16):
        preds.extend(wrapper.score_batch(va_texts[i : i + 16]))
    return {
        "cal_neural_auroc": compute_auroc(va_labels, preds),
        "cal_length_auroc": compute_auroc(va_labels, va_lens),
    }


# ------------------------------------------------------------------------------
# 5. Main Evaluation
# ------------------------------------------------------------------------------
MODEL_MAP = {
    "0.5b": ("Qwen/Qwen2.5-0.5B-Instruct", "0.5B"),
    "1.5b": ("Qwen/Qwen2.5-1.5B-Instruct", "1.5B"),
    "3b": ("Qwen/Qwen2.5-3B-Instruct", "3.0B"),
    "7b": ("Qwen/Qwen2.5-7B-Instruct", "7.0B"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", default="/kaggle/working/results_eval3")
    ap.add_argument("--scales", nargs="+", default=["0.5b", "1.5b", "3b", "7b"], choices=list(MODEL_MAP.keys()))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_vault", type=int, default=200)
    ap.add_argument("--n_calib", type=int, default=300)
    ap.add_argument("--max_new_tokens", type=int, default=48)
    ap.add_argument("--no_4bit", action="store_true")
    args, _ = ap.parse_known_args()

    os.makedirs(args.output_dir, exist_ok=True)
    vault, calib = load_squad_splits(seed=args.seed, n_vault=args.n_vault, n_calib=args.n_calib)

    summary_rows, item_rows = [], []
    summary_csv = os.path.join(args.output_dir, "chamber2_correctness_summary.csv")
    items_csv = os.path.join(args.output_dir, "chamber2_correctness_per_item.csv")

    for skey in args.scales:
        model_id, scale_label = MODEL_MAP[skey]
        print(f"\n=== Quick Eval #3 (SQuAD Gen 0): {model_id} ===", flush=True)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

        wrapper = ZeroCopyBicameralWrapper(model_id, use_4bit=not args.no_4bit)
        cal_stats = calibrate_auditor(wrapper, calib, max_new_tokens=args.max_new_tokens, epochs=3)

        f1s, probs, lens = [], [], []
        for i in tqdm(range(0, len(vault), 16), desc=f"Eval {scale_label}", leave=False):
            batch = vault[i : i + 16]
            preds = wrapper.generate_batch([format_qa_prompt(x["question"]) for x in batch], max_new_tokens=args.max_new_tokens)
            pairs = [format_audit_pair(x["question"], p) for x, p in zip(batch, preds)]
            p_scores = wrapper.score_batch(pairs)
            for idx, (x, pred, sc) in enumerate(zip(batch, preds, p_scores)):
                f1 = compute_token_f1(pred, x["answer"])
                wlen = len(pred.split())
                f1s.append(f1)
                probs.append(float(sc))
                lens.append(wlen)
                item_rows.append({
                    "scale": scale_label,
                    "item_idx": i + idx,
                    "token_f1": f1,
                    "auditor_prob": round(float(sc), 6),
                    "length_words": wlen,
                })

        y_pos0 = [1 if f > 0.0 else 0 for f in f1s]
        y_pos3 = [1 if f >= 0.3 else 0 for f in f1s]
        pos_probs = [p for p, y in zip(probs, y_pos0) if y == 1]
        neg_probs = [p for p, y in zip(probs, y_pos0) if y == 0]

        row = {
            "scale": scale_label,
            "model_id": model_id,
            "n_vault": len(vault),
            "cal_neural_auroc": cal_stats["cal_neural_auroc"],
            "cal_length_auroc": cal_stats["cal_length_auroc"],
            "mean_f1": round(float(np.mean(f1s)), 4),
            "frac_f1_gt_0": round(float(np.mean(y_pos0)), 4),
            "auroc_vs_f1_gt_0": compute_auroc(y_pos0, probs),
            "auroc_vs_f1_ge_03": compute_auroc(y_pos3, probs),
            "len_auroc_vs_f1_gt_0": compute_auroc(y_pos0, lens),
            "spearman_rho_f1": spearman_rho(probs, f1s),
            "pearson_r_f1": pearson_r(probs, f1s),
            "mean_prob_f1_gt_0": round(float(np.mean(pos_probs)), 4) if pos_probs else 0.0,
            "mean_prob_f1_eq_0": round(float(np.mean(neg_probs)), 4) if neg_probs else 0.0,
        }
        summary_rows.append(row)
        print(" ", row, flush=True)

        pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
        pd.DataFrame(item_rows).to_csv(items_csv, index=False)

        del wrapper
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    zip_path = os.path.join(args.output_dir, "chamber2_correctness_eval.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in ["chamber2_correctness_summary.csv", "chamber2_correctness_per_item.csv"]:
            fp = os.path.join(args.output_dir, fn)
            if os.path.exists(fp):
                zf.write(fp, fn)
    print(f"\nDone! Bundle saved to: {zip_path}", flush=True)


if __name__ == "__main__":
    main()
