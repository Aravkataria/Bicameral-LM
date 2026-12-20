"""
================================================================================
Bicameral-LM: Reviewer-Proofing Generalization & Unfrozen-Auditor Ablation
================================================================================
Self-contained Kaggle (T4 / P100 16GB) script running two targeted experiments:

  Exp A (GSM8K Reasoning Generalization):
    Evaluates Qwen2.5-0.5B-Instruct and Qwen2.5-7B-Instruct (3 seeds, 5 gens,
    N_train=25) on openai/gsm8k across 4 arms:
      - Baseline_Unconstrained
      - Length_Control (<= 6 words; tests if hard truncation fails on reasoning)
      - True_Bicameral_LM (tau = 0.55)
      - Gold_Mix (50% ground-truth reasoning)
    Tracks GSM8K Final-Number Accuracy, Vault Perplexity, Mean Length, Pass Rate,
    and Neural vs. Length-Only AUROC.

  Exp B (Unfrozen / Periodically Re-Calibrated Auditor at 0.5B on SQuAD):
    Compares Frozen Chamber 2 vs. Re-Calibrated Chamber 2 (re-mining negatives
    from the current generator before each generation) across 3 seeds, 5 gens.

Outputs written incrementally to `--output_dir` (default `/kaggle/working/results_gen`):
  - gsm8k_generalization_results.csv
  - gsm8k_auditor_calibration.json
  - unfrozen_auditor_squad_results.csv
  - generalization_ablation_bundle.zip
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
# 1. Text / Math Metrics & Helpers
# ------------------------------------------------------------------------------
def extract_gsm8k_number(text: str) -> str:
    m = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip() if nums else ""


def compute_gsm8k_acc(pred: str, gold: str) -> float:
    p_num = extract_gsm8k_number(pred)
    g_num = extract_gsm8k_number(gold)
    if not p_num or not g_num:
        return 0.0
    try:
        return float(abs(float(p_num) - float(g_num)) < 1e-4)
    except ValueError:
        return float(p_num == g_num)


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


def is_trivial_output(text: str) -> bool:
    clean = text.strip().lower()
    return not clean or clean in {"none", "null", "n/a", "na", "unknown"}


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
# 2. Datasets: GSM8K & SQuAD v1.1 (Disjoint Splits)
# ------------------------------------------------------------------------------
def load_gsm8k_splits(seed: int = 42, n_vault: int = 200, n_calib: int = 300, n_pool: int = 300):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main")
    train_items = [{"question": r["question"], "answer": r["answer"]} for r in ds["train"]]
    test_items = [{"question": r["question"], "answer": r["answer"]} for r in ds["test"]]
    rng = random.Random(seed)
    rng.shuffle(train_items)
    rng.shuffle(test_items)
    vault = test_items[:n_vault]
    calib = train_items[:n_calib]
    pool = train_items[n_calib : n_calib + n_pool]
    return vault, calib, pool


def load_squad_splits(seed: int = 42, n_vault: int = 300, n_calib: int = 400, n_pool: int = 400):
    url = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
    local_p = "/tmp/squad_dev_v1.1.json"
    if not os.path.exists(local_p):
        urllib.request.urlretrieve(url, local_p)
    raw = json.load(open(local_p, "r", encoding="utf-8"))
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
    pool = flat[n_vault + n_calib : n_vault + n_calib + n_pool]
    return vault, calib, pool


# ------------------------------------------------------------------------------
# 3. Zero-Copy Dual-Adapter 4-Bit Bicameral Wrapper
# ------------------------------------------------------------------------------
class ZeroCopyBicameralWrapper(nn.Module):
    def __init__(self, model_id: str):
        super().__init__()
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        base = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto")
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

        self.save_dir = f"/tmp/init_gen_{abs(hash(model_id))}"
        self.peft_model.save_pretrained(self.save_dir, selected_adapters=["generator"])

    def reset_generator(self):
        self.peft_model.load_adapter(os.path.join(self.save_dir, "generator"), adapter_name="generator", is_trainable=True)
        self.peft_model.set_adapter("generator")

    def save_state(self, ckpt_dir: str, include_auditor: bool = True):
        os.makedirs(ckpt_dir, exist_ok=True)
        adapters = ["generator", "auditor"] if include_auditor else ["generator"]
        self.peft_model.save_pretrained(ckpt_dir, selected_adapters=adapters)
        if include_auditor:
            torch.save(self.head.state_dict(), os.path.join(ckpt_dir, "head.pt"))

    def load_state(self, ckpt_dir: str, load_generator: bool = True, load_auditor: bool = False):
        if load_generator and os.path.exists(os.path.join(ckpt_dir, "generator")):
            self.peft_model.load_adapter(os.path.join(ckpt_dir, "generator"), adapter_name="generator", is_trainable=True)
        if load_auditor and os.path.exists(os.path.join(ckpt_dir, "auditor")):
            self.peft_model.load_adapter(os.path.join(ckpt_dir, "auditor"), adapter_name="auditor", is_trainable=True)
            head_p = os.path.join(ckpt_dir, "head.pt")
            if os.path.exists(head_p):
                self.head.load_state_dict(torch.load(head_p, map_location=next(self.head.parameters()).device))
        self.peft_model.set_adapter("generator")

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
def generate_batch(wrapper: ZeroCopyBicameralWrapper, prompts: List[str], max_new_tokens: int) -> List[str]:
    wrapper.peft_model.set_adapter("generator")
    wrapper.peft_model.eval()
    tok = wrapper.tokenizer
    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(wrapper.peft_model.device)
    out = wrapper.peft_model.generate(
        **enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.7, top_p=0.9, pad_token_id=tok.pad_token_id
    )
    in_len = enc["input_ids"].shape[1]
    return [sanitize_generation(tok.decode(seq[in_len:], skip_special_tokens=True)) for seq in out]


@torch.no_grad()
def score_pairs(wrapper: ZeroCopyBicameralWrapper, pairs: List[str]) -> List[float]:
    wrapper.peft_model.eval()
    wrapper.head.eval()
    tok = wrapper.tokenizer
    tok.padding_side = "right"
    scores = []
    for i in range(0, len(pairs), 16):
        enc = tok(pairs[i : i + 16], return_tensors="pt", padding=True, truncation=True, max_length=256).to(wrapper.peft_model.device)
        logits = wrapper.forward_chamber_2(enc["input_ids"], enc["attention_mask"])
        scores.extend(torch.sigmoid(logits).cpu().tolist())
    tok.padding_side = "left"
    return scores


def calibrate_auditor(wrapper: ZeroCopyBicameralWrapper, calib_items: List[Dict[str, str]], max_new_tokens: int, epochs: int = 3):
    pos_pairs, neg_pairs = [], []
    prompts = [format_qa_prompt(x["question"]) for x in calib_items]
    for i in tqdm(range(0, len(prompts), 8), desc="Mining Hard Negatives", leave=True):
        gens = generate_batch(wrapper, prompts[i : i + 8], max_new_tokens=max_new_tokens)
        for item, gen in zip(calib_items[i : i + 8], gens):
            pos_pairs.append(format_audit_pair(item["question"], item["answer"]))
            neg = gen if (not is_trivial_output(gen) and gen != item["answer"]) else "I am not sure about this answer."
            neg_pairs.append(format_audit_pair(item["question"], neg))

    split = int(0.8 * len(pos_pairs))
    tr_x = pos_pairs[:split] + neg_pairs[:split]
    tr_y = [1.0] * split + [0.0] * split
    va_x = pos_pairs[split:] + neg_pairs[split:]
    va_y = [1] * (len(pos_pairs) - split) + [0] * (len(neg_pairs) - split)

    wrapper.peft_model.set_adapter("auditor")
    params = [p for p in wrapper.peft_model.parameters() if p.requires_grad] + list(wrapper.head.parameters())
    opt = torch.optim.AdamW(params, lr=3e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    tok = wrapper.tokenizer

    for _ in tqdm(range(epochs), desc="Auditor Epochs", leave=True):
        idx = list(range(len(tr_x)))
        random.shuffle(idx)
        wrapper.peft_model.train()
        wrapper.head.train()
        for b in range(0, len(idx), 8):
            batch_i = idx[b : b + 8]
            bx = [tr_x[k] for k in batch_i]
            by = torch.tensor([tr_y[k] for k in batch_i], device=wrapper.peft_model.device, dtype=torch.float32)
            tok.padding_side = "right"
            enc = tok(bx, return_tensors="pt", padding=True, truncation=True, max_length=256).to(wrapper.peft_model.device)
            opt.zero_grad()
            logits = wrapper.forward_chamber_2(enc["input_ids"], enc["attention_mask"])
            loss = loss_fn(logits, by.to(logits.device))
            loss.backward()
            opt.step()

    wrapper.peft_model.set_adapter("generator")
    tok.padding_side = "left"
    va_scores = score_pairs(wrapper, va_x)
    va_lens = [-len(x.split()) for x in va_x]
    return {
        "neural_auroc": compute_auroc(va_y, va_scores),
        "length_only_auroc": compute_auroc(va_y, va_lens),
    }


def train_generator_epoch(wrapper: ZeroCopyBicameralWrapper, buffer: List[Tuple[str, str]], lr: float = 2e-4):
    if not buffer:
        return
    wrapper.peft_model.set_adapter("generator")
    wrapper.peft_model.train()
    tok = wrapper.tokenizer
    tok.padding_side = "right"
    opt = torch.optim.AdamW([p for p in wrapper.peft_model.parameters() if p.requires_grad], lr=lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    random.shuffle(buffer)
    for i in range(0, len(buffer), 2):
        chunk = buffer[i : i + 2]
        texts = [f"{format_qa_prompt(q)} {a}{tok.eos_token}" for q, a in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=320).to(wrapper.peft_model.device)
        labels = enc["input_ids"].clone()
        for r_idx, (q, _) in enumerate(chunk):
            p_len = len(tok(format_qa_prompt(q), add_special_tokens=False)["input_ids"])
            labels[r_idx, :p_len] = -100
        labels[enc["attention_mask"] == 0] = -100
        opt.zero_grad()
        out = wrapper.peft_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        shift_logits = out.logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss = loss_fn(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        loss.backward()
        opt.step()
    tok.padding_side = "left"


@torch.no_grad()
def evaluate_vault(wrapper: ZeroCopyBicameralWrapper, vault: List[Dict[str, str]], metric_fn, max_new_tokens: int) -> Dict[str, float]:
    wrapper.peft_model.set_adapter("generator")
    wrapper.peft_model.eval()
    tok = wrapper.tokenizer
    prompts = [format_qa_prompt(x["question"]) for x in vault]
    preds = []
    for i in tqdm(range(0, len(prompts), 16), desc="Eval Vault", leave=True):
        preds.extend(generate_batch(wrapper, prompts[i : i + 16], max_new_tokens=max_new_tokens))

    scores = [metric_fn(p, x["answer"]) for p, x in zip(preds, vault)]
    lens = [len(p.split()) for p in preds]

    # Perplexity on ground-truth answer conditioned on prompt
    nlls = []
    tok.padding_side = "right"
    loss_fn = nn.CrossEntropyLoss(reduction="none")
    for i in range(0, len(vault), 8):
        chunk = vault[i : i + 8]
        texts = [f"{format_qa_prompt(x['question'])} {x['answer']}" for x in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=320).to(wrapper.peft_model.device)
        out = wrapper.peft_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        sl = out.logits[..., :-1, :].contiguous()
        sy = enc["input_ids"][..., 1:].contiguous()
        sm = enc["attention_mask"][..., 1:].contiguous().float()
        per_tok = loss_fn(sl.view(-1, sl.size(-1)), sy.view(-1)).view(sy.shape)
        for r_idx in range(len(chunk)):
            tok_nll = (per_tok[r_idx] * sm[r_idx]).sum() / sm[r_idx].sum().clamp(min=1.0)
            nlls.append(min(tok_nll.item(), 20.0))
    tok.padding_side = "left"
    return {
        "metric": round(float(np.mean(scores)), 4),
        "vault_ppl": round(float(math.exp(np.mean(nlls))), 2),
        "mean_length": round(float(np.mean(lens)), 2),
    }


def upsert_csv(csv_path: str, new_rows: List[Dict[str, Any]], key_cols: List[str]):
    if not new_rows:
        return
    new_df = pd.DataFrame(new_rows)
    if os.path.exists(csv_path):
        old_df = pd.read_csv(csv_path)
        df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        df = new_df
    df = df.drop_duplicates(subset=key_cols, keep="last").reset_index(drop=True)
    tmp_path = csv_path + ".tmp"
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, csv_path)


def get_completed_gens(csv_path: str, filters: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    if not os.path.exists(csv_path):
        return {}
    df = pd.read_csv(csv_path)
    for k, v in filters.items():
        if k not in df.columns:
            return {}
        df = df[df[k].astype(str) == str(v)]
    return {int(r["generation"]): r for r in df.to_dict(orient="records")}


def run_loop(
    wrapper: ZeroCopyBicameralWrapper,
    arm: str,
    seed: int,
    vault: List[Dict[str, str]],
    pool: List[Dict[str, str]],
    calib: List[Dict[str, str]],
    metric_fn,
    max_new_tokens: int,
    csv_path: str,
    ckpt_dir: str,
    key_cols: List[str],
    row_extra: Dict[str, Any] = None,
    n_train: int = 25,
    gens: int = 5,
    tau: float = 0.55,
    recalibrate: bool = False,
) -> List[Dict[str, Any]]:
    row_extra = row_extra or {}
    existing = get_completed_gens(csv_path, {**row_extra, "arm": arm, "seed": seed})
    if all(g in existing for g in range(gens + 1)):
        print(f"  [SKIP] {arm} | seed={seed} (already completed Gen 0..{gens})", flush=True)
        return [existing[g] for g in range(gens + 1)]

    meta_path = os.path.join(ckpt_dir, "meta.json")
    last_ckpt_gen = -1
    if os.path.exists(meta_path):
        try:
            last_ckpt_gen = int(json.load(open(meta_path, "r")).get("last_gen", -1))
        except Exception:
            last_ckpt_gen = -1

    if last_ckpt_gen >= 0 and all(g in existing for g in range(last_ckpt_gen + 1)) and os.path.exists(os.path.join(ckpt_dir, "generator")):
        wrapper.load_state(ckpt_dir, load_generator=True, load_auditor=recalibrate)
        rows = [existing[g] for g in range(last_ckpt_gen + 1)]
        start_gen = last_ckpt_gen + 1
        print(f"  [RESUME] {arm} | seed={seed} from Gen {start_gen}/{gens}", flush=True)
    else:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        wrapper.reset_generator()
        rows = []
        ev0 = evaluate_vault(wrapper, vault, metric_fn, max_new_tokens)
        row0 = {**row_extra, "arm": arm, "seed": seed, "generation": 0, **ev0, "pass_rate": 1.0}
        rows.append(row0)
        upsert_csv(csv_path, [row0], key_cols)
        wrapper.save_state(ckpt_dir, include_auditor=recalibrate)
        with open(meta_path, "w") as f:
            json.dump({"last_gen": 0}, f)
        start_gen = 1

    for g in tqdm(range(start_gen, gens + 1), initial=start_gen - 1, total=gens, desc=f"{arm} s{seed}", leave=True):
        random.seed(seed * 1000 + g)
        np.random.seed(seed * 1000 + g)
        torch.manual_seed(seed * 1000 + g)

        if recalibrate and g > 1:
            calibrate_auditor(wrapper, calib[:150], max_new_tokens=max_new_tokens, epochs=2)

        buf, attempted, passed = [], 0, 0
        shuffled = pool[:]
        random.Random(seed * 100 + g).shuffle(shuffled)
        if arm == "Length_Control":
            shuffled = shuffled[:100]
        draft_tokens = 24 if arm == "Length_Control" else max_new_tokens
        pbar = tqdm(total=n_train, desc=f"Gen {g} Buffer", leave=False)

        idx = 0
        syn_target = (n_train // 2) if arm == "Gold_Mix" else n_train
        while len(buf) < syn_target and idx < len(shuffled):
            bs = min(16, syn_target - len(buf)) if arm in ("Baseline_Unconstrained", "Gold_Mix") else 16
            batch_items = shuffled[idx : idx + bs]
            idx += len(batch_items)

            pending = list(range(len(batch_items)))
            accepted_map: Dict[int, str] = {}
            for _ in range(3):
                if not pending:
                    break
                cands = generate_batch(
                    wrapper,
                    [format_qa_prompt(batch_items[k]["question"]) for k in pending],
                    max_new_tokens=draft_tokens,
                )
                audit_indices, audit_pairs, audit_cands = [], [], []
                for k, cand in zip(pending, cands):
                    if is_trivial_output(cand):
                        continue
                    if arm in ("Baseline_Unconstrained", "Gold_Mix"):
                        accepted_map[k] = cand
                    elif arm == "Length_Control":
                        if len(cand.split()) <= 6 and len(wrapper.tokenizer.encode(cand, add_special_tokens=False)) < 22:
                            accepted_map[k] = cand
                    elif "Bicameral" in arm:
                        audit_indices.append(k)
                        audit_pairs.append(format_audit_pair(batch_items[k]["question"], cand))
                        audit_cands.append(cand)
                if audit_pairs:
                    scores = score_pairs(wrapper, audit_pairs)
                    for k, cand, s in zip(audit_indices, audit_cands, scores):
                        if s >= tau:
                            accepted_map[k] = cand
                pending = [k for k in pending if k not in accepted_map]

            for k, item in enumerate(batch_items):
                if len(buf) >= syn_target:
                    break
                attempted += 1
                if k in accepted_map:
                    buf.append((item["question"], accepted_map[k]))
                    passed += 1
                    pbar.update(1)
            pbar.set_postfix_str(f"att={attempted}", refresh=True)

        while arm == "Gold_Mix" and len(buf) < n_train and idx < len(shuffled):
            item = shuffled[idx]
            idx += 1
            attempted += 1
            buf.append((item["question"], item["answer"]))
            passed += 1
            pbar.update(1)
        pbar.close()

        train_generator_epoch(wrapper, buf)
        ev = evaluate_vault(wrapper, vault, metric_fn, max_new_tokens)
        pr = round(passed / max(attempted, 1), 4)
        row = {**row_extra, "arm": arm, "seed": seed, "generation": g, **ev, "pass_rate": pr}
        rows.append(row)
        upsert_csv(csv_path, [row], key_cols)
        wrapper.save_state(ckpt_dir, include_auditor=recalibrate)
        with open(meta_path, "w") as f:
            json.dump({"last_gen": g}, f)
        print(f"  [{arm} | seed={seed} | Gen {g}] metric={ev['metric']:.4f} ppl={ev['vault_ppl']:.2f} len={ev['mean_length']:.2f} pass={pr:.2f}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="/kaggle/working/results_gen")
    parser.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43])
    parser.add_argument("--exp", type=str, default="all", choices=["all", "A_05b", "A_7b", "A_7b_gold", "B"])
    args, _ = parser.parse_known_args()
    os.makedirs(args.output_dir, exist_ok=True)
    ckpt_root = os.path.join(args.output_dir, "checkpoints")
    os.makedirs(ckpt_root, exist_ok=True)

    # Experiment A: GSM8K Generalization (0.5B vs 7B)
    gsm_csv = os.path.join(args.output_dir, "gsm8k_generalization_results.csv")
    gsm_cal_path = os.path.join(args.output_dir, "gsm8k_auditor_calibration.json")
    gsm_cal_log = json.load(open(gsm_cal_path, "r")) if os.path.exists(gsm_cal_path) else {}

    exp_a_models = []
    if args.exp in ("all", "A_05b"):
        exp_a_models.append(("Qwen/Qwen2.5-0.5B-Instruct", "0.5B"))
    if args.exp in ("all", "A_7b", "A_7b_gold"):
        exp_a_models.append(("Qwen/Qwen2.5-7B-Instruct", "7.0B"))

    if exp_a_models:
        gsm_vault, gsm_calib, gsm_pool = load_gsm8k_splits(seed=42)
        for model_id, label in exp_a_models:
            print(f"\n=== Exp A (GSM8K): {model_id} ===", flush=True)
            wrapper = ZeroCopyBicameralWrapper(model_id)
            if args.exp != "A_7b_gold":
                cal_dir = os.path.join(ckpt_root, f"calib_expA_{label}")
                if label in gsm_cal_log and os.path.exists(os.path.join(cal_dir, "auditor")):
                    wrapper.load_state(cal_dir, load_generator=False, load_auditor=True)
                    print(f"  [RESUME Calib {label}] {gsm_cal_log[label]}", flush=True)
                else:
                    cal = calibrate_auditor(wrapper, gsm_calib, max_new_tokens=96, epochs=3)
                    gsm_cal_log[label] = cal
                    wrapper.save_state(cal_dir, include_auditor=True)
                    with open(gsm_cal_path, "w") as f:
                        json.dump(gsm_cal_log, f, indent=2)
                    print(f"  [Calib {label}] {cal}", flush=True)

            arms_to_run = ["Gold_Mix"] if args.exp == "A_7b_gold" else ["Baseline_Unconstrained", "Length_Control", "True_Bicameral_LM", "Gold_Mix"]
            for arm in arms_to_run:
                for seed in args.seeds:
                    ckpt_dir = os.path.join(ckpt_root, f"expA_{label}_{arm}_s{seed}")
                    run_loop(
                        wrapper, arm, seed, gsm_vault, gsm_pool, gsm_calib, compute_gsm8k_acc,
                        max_new_tokens=96, csv_path=gsm_csv, ckpt_dir=ckpt_dir,
                        key_cols=["scale", "arm", "seed", "generation"], row_extra={"scale": label},
                    )
            del wrapper
            gc.collect()
            torch.cuda.empty_cache()

    # Experiment B: Unfrozen / Re-calibrated Auditor on SQuAD (0.5B)
    if args.exp in ("all", "B"):
        print("\n=== Exp B (SQuAD Unfrozen Auditor): Qwen/Qwen2.5-0.5B-Instruct ===", flush=True)
        unf_csv = os.path.join(args.output_dir, "unfrozen_auditor_squad_results.csv")
        sq_vault, sq_calib, sq_pool = load_squad_splits(seed=42)
        wrapper = ZeroCopyBicameralWrapper("Qwen/Qwen2.5-0.5B-Instruct")
        cal_dir_b = os.path.join(ckpt_root, "calib_expB_0.5B")
        if os.path.exists(os.path.join(cal_dir_b, "auditor")):
            wrapper.load_state(cal_dir_b, load_generator=False, load_auditor=True)
            print("  [RESUME Calib Exp B 0.5B]", flush=True)
        else:
            calibrate_auditor(wrapper, sq_calib, max_new_tokens=24, epochs=3)
            wrapper.save_state(cal_dir_b, include_auditor=True)

        for arm, recal in [("Bicameral_Frozen_0.5B", False), ("Bicameral_Recalibrated_0.5B", True)]:
            for seed in args.seeds:
                ckpt_dir = os.path.join(ckpt_root, f"expB_{arm}_s{seed}")
                run_loop(
                    wrapper, arm, seed, sq_vault, sq_pool, sq_calib, compute_token_f1,
                    max_new_tokens=24, csv_path=unf_csv, ckpt_dir=ckpt_dir,
                    key_cols=["arm", "seed", "generation"], recalibrate=recal,
                )

    bundle = os.path.join(args.output_dir, "generalization_ablation_bundle.zip")
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in ["gsm8k_generalization_results.csv", "gsm8k_auditor_calibration.json", "unfrozen_auditor_squad_results.csv"]:
            fp = os.path.join(args.output_dir, fn)
            if os.path.exists(fp):
                zf.write(fp, fn)
    print("[OK] Saved bundle:", bundle, flush=True)


if __name__ == "__main__":
    main()
