"""
================================================================================
Bicameral-LM: Cross-Family Boundary Check (0.6B - 1.0B on SQuAD)
================================================================================
Self-contained Kaggle (T4 16GB) script testing two non-Qwen2.5 models straddling
the 0.66B-0.82B scaling crossover on closed-book SQuAD v1.1:

  - Qwen/Qwen3-0.6B                 (0.6B, thinking mode suppressed via bad_words_ids)
  - allenai/OLMo-2-0425-1B-Instruct (1.0B, ungated Llama-style decoder layers)

Arms per model (3 seeds [41, 42, 43], Gen 0..5, N_train=25, tau=0.55):
  - Baseline_Unconstrained
  - True_Bicameral_LM

Outputs written incrementally (full resume support) to `--output_dir`:
  - cross_family_boundary_results.csv
  - cross_family_calibration.json
  - cross_family_bundle.zip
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
import importlib.metadata
import urllib.request
from typing import List, Dict, Any, Tuple

try:
    _bnb_ver = importlib.metadata.version("bitsandbytes")
    _bnb_parts = tuple(int(x) for x in _bnb_ver.split(".")[:3] if x.isdigit())
    if _bnb_parts < (0, 46, 1):
        raise RuntimeError(
            f"bitsandbytes {_bnb_ver} < 0.46.1 is preinstalled. "
            "Run `!pip install -q -U bitsandbytes>=0.46.1` and restart the kernel before running."
        )
except importlib.metadata.PackageNotFoundError:
    raise RuntimeError(
        "bitsandbytes is not installed. Run `!pip install -q -U bitsandbytes>=0.46.1` first."
    )

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model


# ------------------------------------------------------------------------------
# 1. Text Metrics & Helpers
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


def is_trivial_output(text: str) -> bool:
    clean = text.strip().lower()
    return not clean or clean in {"none", "null", "n/a", "na", "unknown"}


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


# ------------------------------------------------------------------------------
# 2. Dataset: SQuAD v1.1 (Article-Disjoint Vault / Calib / Pool)
# ------------------------------------------------------------------------------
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
# 3. Zero-Copy Dual-Adapter 4-Bit Bicameral Wrapper (Multi-GPU Safe)
# ------------------------------------------------------------------------------
class ZeroCopyBicameralWrapper(nn.Module):
    def __init__(self, model_id: str):
        super().__init__()
        self.model_id = model_id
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

        # Suppress <think> token on Qwen3 models for direct non-thinking answers
        self.bad_words_ids = None
        if "qwen3" in model_id.lower():
            think_ids = []
            for tok_str in ("<think>", "</think>"):
                tid = self.tokenizer.convert_tokens_to_ids(tok_str)
                if tid is not None and tid != self.tokenizer.unk_token_id and tid >= 0:
                    think_ids.append([int(tid)])
            if think_ids:
                self.bad_words_ids = think_ids

        base = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto")
        cfg = base.config
        self.num_layers = int(cfg.num_hidden_layers)
        self.split_idx = self.num_layers // 2
        self.hidden_size = int(cfg.hidden_size)

        gen_lora = LoraConfig(
            r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.05, task_type="CAUSAL_LM"
        )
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
    gen_kwargs: Dict[str, Any] = dict(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        pad_token_id=tok.pad_token_id,
    )
    if wrapper.bad_words_ids:
        gen_kwargs["bad_words_ids"] = wrapper.bad_words_ids
    out = wrapper.peft_model.generate(**gen_kwargs)
    in_len = enc["input_ids"].shape[1]
    return [sanitize_generation(tok.decode(seq[in_len:], skip_special_tokens=True)) for seq in out]


@torch.no_grad()
def score_pairs(wrapper: ZeroCopyBicameralWrapper, pairs: List[str], batch_size: int = 32) -> List[float]:
    wrapper.peft_model.eval()
    wrapper.head.eval()
    tok = wrapper.tokenizer
    tok.padding_side = "right"
    scores = []
    for i in range(0, len(pairs), batch_size):
        enc = tok(pairs[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=256).to(wrapper.peft_model.device)
        logits = wrapper.forward_chamber_2(enc["input_ids"], enc["attention_mask"])
        scores.extend(torch.sigmoid(logits).cpu().tolist())
    tok.padding_side = "left"
    return scores


def calibrate_auditor(wrapper: ZeroCopyBicameralWrapper, calib_items: List[Dict[str, str]], vault_items: List[Dict[str, str]], max_new_tokens: int = 24, epochs: int = 3) -> Dict[str, float]:
    pos_pairs, neg_pairs = [], []
    prompts = [format_qa_prompt(x["question"]) for x in calib_items]
    for i in tqdm(range(0, len(prompts), 32), desc="Mining Hard Negatives", leave=True):
        gens = generate_batch(wrapper, prompts[i : i + 32], max_new_tokens=max_new_tokens)
        for item, gen in zip(calib_items[i : i + 32], gens):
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
    n_auroc = compute_auroc(va_y, va_scores)
    l_auroc = compute_auroc(va_y, va_lens)

    # Syntactic single-token probe on first 50 vault questions
    probe_qs = [x["question"] for x in vault_items[:50]]
    p_a = score_pairs(wrapper, [format_audit_pair(q, "A") for q in probe_qs])
    p_the = score_pairs(wrapper, [format_audit_pair(q, "The") for q in probe_qs])
    p_unk = score_pairs(wrapper, [format_audit_pair(q, "Unknown") for q in probe_qs])

    return {
        "neural_auroc": n_auroc,
        "length_only_auroc": l_auroc,
        "delta_auroc": round(n_auroc - l_auroc, 4),
        "probe_A_mean": round(float(np.mean(p_a)), 4),
        "probe_The_mean": round(float(np.mean(p_the)), 4),
        "probe_Unknown_mean": round(float(np.mean(p_unk)), 4),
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
    eos = tok.eos_token or ""
    for i in range(0, len(buffer), 2):
        chunk = buffer[i : i + 2]
        texts = [f"{format_qa_prompt(q)} {a}{eos}" for q, a in chunk]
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
def evaluate_vault(wrapper: ZeroCopyBicameralWrapper, vault: List[Dict[str, str]], max_new_tokens: int = 24) -> Dict[str, float]:
    wrapper.peft_model.set_adapter("generator")
    wrapper.peft_model.eval()
    tok = wrapper.tokenizer
    prompts = [format_qa_prompt(x["question"]) for x in vault]
    preds = []
    for i in tqdm(range(0, len(prompts), 32), desc="Eval Vault", leave=True):
        preds.extend(generate_batch(wrapper, prompts[i : i + 32], max_new_tokens=max_new_tokens))

    scores = [compute_token_f1(p, x["answer"]) for p, x in zip(preds, vault)]
    lens = [len(p.split()) for p in preds]

    nlls = []
    tok.padding_side = "right"
    loss_fn = nn.CrossEntropyLoss(reduction="none")
    for i in range(0, len(vault), 16):
        chunk = vault[i : i + 16]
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
        "f1": round(float(np.mean(scores)), 4),
        "vault_ppl": round(float(math.exp(float(np.mean(nlls)))), 2),
        "mean_length": round(float(np.mean(lens)), 2),
    }


# ------------------------------------------------------------------------------
# 4. Atomic CSV Checkpointing & Recursive Training Loop
# ------------------------------------------------------------------------------
def upsert_csv(csv_path: str, row: Dict[str, Any], key_cols: List[str]):
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        mask = pd.Series([True] * len(df))
        for k in key_cols:
            mask &= (df[k] == row[k])
        df = df[~mask]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    tmp_path = csv_path + ".tmp"
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, csv_path)


def run_arm(
    wrapper: ZeroCopyBicameralWrapper,
    model_label: str,
    arm: str,
    seed: int,
    vault: List[Dict[str, str]],
    pool: List[Dict[str, str]],
    csv_path: str,
    ckpt_root: str,
    generations: int = 5,
    n_train: int = 25,
    max_new_tokens: int = 24,
    tau: float = 0.55,
):
    key_cols = ["model", "arm", "seed", "generation"]
    run_id = f"{model_label}_{arm}_s{seed}".replace("/", "_")
    ckpt_dir = os.path.join(ckpt_root, run_id)
    meta_path = os.path.join(ckpt_dir, "meta.json")

    done_gens = set()
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        sub = df[(df["model"] == model_label) & (df["arm"] == arm) & (df["seed"] == seed)]
        done_gens = set(sub["generation"].astype(int).tolist())

    if len(done_gens) >= generations + 1:
        print(f"  [SKIP] {model_label} | {arm} | seed={seed} (already completed Gen 0..{generations})", flush=True)
        return

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    start_gen = 1
    if os.path.exists(meta_path) and done_gens:
        last_ckpt_gen = int(json.load(open(meta_path))["last_gen"])
        if last_ckpt_gen in done_gens and last_ckpt_gen < generations:
            wrapper.load_state(ckpt_dir, load_generator=True, load_auditor=False)
            start_gen = last_ckpt_gen + 1
            print(f"  [RESUME] {model_label} | {arm} | seed={seed} from Gen {start_gen}/{generations}", flush=True)
        else:
            wrapper.reset_generator()
    else:
        wrapper.reset_generator()

    if 0 not in done_gens or start_gen == 1 and 0 not in done_gens:
        ev0 = evaluate_vault(wrapper, vault, max_new_tokens=max_new_tokens)
        row0 = {"model": model_label, "arm": arm, "seed": seed, "generation": 0, **ev0, "pass_rate": 1.0}
        upsert_csv(csv_path, row0, key_cols)
        wrapper.save_state(ckpt_dir, include_auditor=False)
        json.dump({"last_gen": 0}, open(meta_path, "w"))

    for gen in tqdm(range(start_gen, generations + 1), desc=f"{model_label} {arm} s{seed}", leave=True):
        buf, attempts = [], 0
        pbar = tqdm(total=n_train, desc=f"Gen {gen} Buffer", leave=True)
        while len(buf) < n_train and attempts < n_train * 16:
            batch_qs = [random.choice(pool)["question"] for _ in range(16)]
            gens = generate_batch(wrapper, [format_qa_prompt(q) for q in batch_qs], max_new_tokens=max_new_tokens)
            scores = score_pairs(wrapper, [format_audit_pair(q, g) for q, g in zip(batch_qs, gens)]) if arm == "True_Bicameral_LM" else [1.0] * len(gens)
            for q, gen_txt, sc in zip(batch_qs, gens, scores):
                attempts += 1
                if is_trivial_output(gen_txt):
                    continue
                if arm == "Baseline_Unconstrained" or sc >= tau:
                    buf.append((q, gen_txt))
                    pbar.update(1)
                    if len(buf) >= n_train:
                        break
            pbar.set_postfix(att=attempts)
        pbar.close()

        pass_rate = round(len(buf) / max(attempts, 1), 4)
        train_generator_epoch(wrapper, buf)
        ev = evaluate_vault(wrapper, vault, max_new_tokens=max_new_tokens)
        row = {"model": model_label, "arm": arm, "seed": seed, "generation": gen, **ev, "pass_rate": pass_rate}
        upsert_csv(csv_path, row, key_cols)
        wrapper.save_state(ckpt_dir, include_auditor=False)
        json.dump({"last_gen": gen}, open(meta_path, "w"))
        print(f"  [{model_label} | {arm} | seed={seed} | Gen {gen}] f1={ev['f1']:.4f} ppl={ev['vault_ppl']:.2f} len={ev['mean_length']:.2f} pass={pass_rate:.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="/kaggle/working/results_cross_family")
    parser.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
    parser.add_argument("--model", choices=["all", "qwen3", "olmo2", "llama3", "llama3_3b"], default="all")
    args, _ = parser.parse_known_args()
    os.makedirs(args.output_dir, exist_ok=True)
    ckpt_root = os.path.join(args.output_dir, "checkpoints")
    os.makedirs(ckpt_root, exist_ok=True)

    squad_vault, squad_calib, squad_pool = load_squad_splits(seed=42, n_vault=300, n_calib=400, n_pool=400)
    csv_path = os.path.join(args.output_dir, "cross_family_boundary_results.csv")
    cal_path = os.path.join(args.output_dir, "cross_family_calibration.json")
    cal_log = json.load(open(cal_path)) if os.path.exists(cal_path) else {}

    targets = []
    if args.model in ("all", "qwen3"):
        targets.append(("Qwen/Qwen3-0.6B", "Qwen3-0.6B"))
    if args.model in ("all", "olmo2"):
        targets.append(("allenai/OLMo-2-0425-1B-Instruct", "OLMo-2-1B"))
    if args.model == "llama3":
        targets.append(("meta-llama/Llama-3.2-1B-Instruct", "Llama-3.2-1B"))
    if args.model == "llama3_3b":
        targets.append(("meta-llama/Llama-3.2-3B-Instruct", "Llama-3.2-3B"))

    for model_id, label in targets:
        print(f"\n=== Cross-Family Boundary Check (SQuAD): {model_id} ===", flush=True)
        wrapper = ZeroCopyBicameralWrapper(model_id)
        cal_ckpt = os.path.join(ckpt_root, f"calib_{label}")
        if label in cal_log and os.path.exists(os.path.join(cal_ckpt, "auditor")):
            wrapper.load_state(cal_ckpt, load_generator=False, load_auditor=True)
            print(f"  [RESUME Calib {label}] {cal_log[label]}", flush=True)
        else:
            cal = calibrate_auditor(wrapper, squad_calib, squad_vault, max_new_tokens=24, epochs=3)
            cal_log[label] = cal
            json.dump(cal_log, open(cal_path, "w"), indent=2)
            wrapper.save_state(cal_ckpt, include_auditor=True)
            print(f"  [Calib {label}] {cal}", flush=True)

        for arm in ["Baseline_Unconstrained", "True_Bicameral_LM"]:
            for s in args.seeds:
                run_arm(wrapper, label, arm, s, squad_vault, squad_pool, csv_path, ckpt_root, generations=5, n_train=25, max_new_tokens=24, tau=0.55)

        del wrapper
        gc.collect()
        torch.cuda.empty_cache()

    bundle_path = os.path.join(args.output_dir, "cross_family_bundle.zip")
    with zipfile.ZipFile(bundle_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in ["cross_family_boundary_results.csv", "cross_family_calibration.json"]:
            fp = os.path.join(args.output_dir, fn)
            if os.path.exists(fp):
                zf.write(fp, arcname=fn)
    print(f"\n[DONE] Bundle saved to {bundle_path}", flush=True)


if __name__ == "__main__":
    main()
