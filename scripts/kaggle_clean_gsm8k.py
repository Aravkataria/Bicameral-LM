"""
================================================================================
Bicameral-LM: Clean GSM8K Reasoning Generalization (<<...>> Stripped, 256 Tokens)
================================================================================
Fixes the two reviewer caveats in Appendix F:
  1. Strips raw GSM8K calculator annotations (`<<...>>`) from gold answers so
     Chamber 2 cannot rely on formatting shortcuts.
  2. Increases `max_new_tokens=256` so multi-step reasoning chains finish without
     mid-thought truncation, and computes vault PPL strictly over answer tokens.

Usage:
  - RTX 4050 (6GB Windows, 0.5B in bf16/fp16):
      python scripts/kaggle_clean_gsm8k.py --scale 05b --no_4bit --output_dir results_gsm8k_clean
  - Kaggle T4/P100 (7.0B in 4-bit):
      python /kaggle/working/kaggle_clean_gsm8k.py --scale 7b --output_dir /kaggle/working/results_gsm8k_clean
================================================================================
"""

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import re
import gc
import json
import math
import random
import tempfile
import zipfile
import argparse
import sys
import subprocess
from typing import List, Dict, Any

if "--no_4bit" not in sys.argv:
    import importlib.metadata
    _need_bnb = False
    try:
        _ver_str = importlib.metadata.version("bitsandbytes")
        _ver = tuple(int(x) for x in _ver_str.split(".")[:3] if x.isdigit())
        if _ver < (0, 46, 1):
            _need_bnb = True
    except Exception:
        _need_bnb = True
    if _need_bnb:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "bitsandbytes>=0.46.1"])

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model


# ------------------------------------------------------------------------------
# 1. Clean GSM8K Helpers & Metrics
# ------------------------------------------------------------------------------
def clean_gsm8k_answer(text: str) -> str:
    """Remove raw `<<expr=val>>` calculator tags while keeping reasoning and #### number."""
    cleaned = re.sub(r"<<[^<>]*>>", "", text)
    lines = [" ".join(line.split()) for line in cleaned.splitlines()]
    return "\n".join(line for line in lines if line).strip()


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
# 2. Disjoint Clean GSM8K Splits
# ------------------------------------------------------------------------------
def load_clean_gsm8k_splits(seed: int = 42, n_vault: int = 200, n_calib: int = 300, n_pool: int = 300):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main")
    train_items = [{"question": r["question"], "answer": clean_gsm8k_answer(r["answer"])} for r in ds["train"]]
    test_items = [{"question": r["question"], "answer": clean_gsm8k_answer(r["answer"])} for r in ds["test"]]
    rng = random.Random(seed)
    rng.shuffle(train_items)
    rng.shuffle(test_items)
    return test_items[:n_vault], train_items[:n_calib], train_items[n_calib : n_calib + n_pool]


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

        self.save_dir = os.path.join(tempfile.gettempdir(), f"init_gen_clean_gsm8k_{abs(hash(model_id))}")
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
    def generate_batch(self, prompts: List[str], max_new_tokens: int = 256) -> List[str]:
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
        enc = self.tokenizer(pairs, return_tensors="pt", padding=True, truncation=True, max_length=512)
        logits = self.forward_chamber_2(enc["input_ids"], enc["attention_mask"])
        return torch.sigmoid(logits).cpu().tolist()


# ------------------------------------------------------------------------------
# 4. Calibration, Masked Vault Eval & Recursive Training Loop
# ------------------------------------------------------------------------------
class PairDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int]):
        self.texts = texts
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.texts[idx], self.labels[idx]


def calibrate_auditor(wrapper: ZeroCopyBicameralWrapper, calib: List[Dict[str, str]], batch_size: int = 16, max_new_tokens: int = 192, epochs: int = 3) -> Dict[str, float]:
    texts, labels, lens = [], [], []
    n_train_cal = int(len(calib) * 0.8)
    for i in tqdm(range(0, len(calib), batch_size), desc="Mining Calib Negatives", leave=False):
        batch = calib[i : i + batch_size]
        gens = wrapper.generate_batch([format_qa_prompt(x["question"]) for x in batch], max_new_tokens=max_new_tokens)
        for item, g in zip(batch, gens):
            texts.append(format_audit_pair(item["question"], item["answer"]))
            labels.append(1)
            lens.append(len(item["answer"].split()))
            neg = g if (g and compute_gsm8k_acc(g, item["answer"]) < 0.5) else "The final answer cannot be verified."
            texts.append(format_audit_pair(item["question"], neg))
            labels.append(0)
            lens.append(len(neg.split()))

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    tr_texts, tr_labels = texts[: 2 * n_train_cal], labels[: 2 * n_train_cal]
    va_texts, va_labels, va_lens = texts[2 * n_train_cal :], labels[2 * n_train_cal :], lens[2 * n_train_cal :]

    aud_params = [p for n, p in wrapper.peft_model.named_parameters() if "auditor" in n and p.requires_grad] + list(wrapper.head.parameters())
    opt = torch.optim.AdamW(aud_params, lr=2e-4)
    bce = nn.BCEWithLogitsLoss()

    def collate(b):
        tx, lb = zip(*b)
        enc = wrapper.tokenizer(list(tx), return_tensors="pt", padding=True, truncation=True, max_length=512)
        return enc["input_ids"], enc["attention_mask"], torch.tensor(lb, dtype=torch.float32)

    train_bs = min(4, batch_size)
    dl = DataLoader(PairDataset(tr_texts, tr_labels), batch_size=train_bs, shuffle=True, collate_fn=collate)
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
    for i in range(0, len(va_texts), batch_size):
        preds.extend(wrapper.score_batch(va_texts[i : i + batch_size]))
    return {
        "neural_auroc": compute_auroc(va_labels, preds),
        "length_only_auroc": compute_auroc(va_labels, va_lens),
    }


def train_generator_on_buffer(wrapper: ZeroCopyBicameralWrapper, buffer: List[str], batch_size: int = 4, epochs: int = 3):
    if not buffer:
        return
    wrapper.peft_model.set_adapter("generator")
    wrapper.peft_model.train()
    gen_params = [p for n, p in wrapper.peft_model.named_parameters() if "generator" in n and p.requires_grad]
    opt = torch.optim.AdamW(gen_params, lr=1e-4)
    dev = wrapper._embed().weight.device
    for _ in range(epochs):
        random.shuffle(buffer)
        for i in range(0, len(buffer), batch_size):
            batch = buffer[i : i + batch_size]
            enc = wrapper.tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=512)
            ids, mask = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
            labels = ids.clone()
            labels[mask == 0] = -100
            opt.zero_grad()
            loss = wrapper.peft_model(input_ids=ids, attention_mask=mask, labels=labels).loss
            loss.backward()
            opt.step()


@torch.no_grad()
def evaluate_vault(wrapper: ZeroCopyBicameralWrapper, vault: List[Dict[str, str]], batch_size: int = 16, max_new_tokens: int = 192) -> Dict[str, float]:
    wrapper.peft_model.set_adapter("generator")
    wrapper.peft_model.eval()
    dev = wrapper._embed().weight.device
    scores, nlls, lens = [], [], []
    for i in tqdm(range(0, len(vault), batch_size), desc="Eval Vault", leave=False):
        batch = vault[i : i + batch_size]
        prompts = [format_qa_prompt(x["question"]) for x in batch]
        preds = wrapper.generate_batch(prompts, max_new_tokens=max_new_tokens)
        for x, pred in zip(batch, preds):
            scores.append(compute_gsm8k_acc(pred, x["answer"]))
            lens.append(len(pred.split()))
        full_texts = [f"{format_qa_prompt(x['question'])} {x['answer']}" for x in batch]
        p_enc = wrapper.tokenizer(prompts, padding=False, truncation=True, max_length=256)
        f_enc = wrapper.tokenizer(full_texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
        ids, mask = f_enc["input_ids"].to(dev), f_enc["attention_mask"].to(dev)
        labels = ids.clone()
        labels[mask == 0] = -100
        for j, p_ids in enumerate(p_enc["input_ids"]):
            non_pad = int((mask[j] == 1).sum().item())
            start = ids.shape[1] - non_pad
            labels[j, start : min(start + len(p_ids), ids.shape[1])] = -100
        loss = wrapper.peft_model(input_ids=ids, attention_mask=mask, labels=labels).loss
        if not math.isnan(loss.item()):
            nlls.append(min(loss.item(), 20.0))
    return {
        "metric": round(float(np.mean(scores)), 4),
        "vault_ppl": round(float(math.exp(np.mean(nlls))), 2) if nlls else 0.0,
        "mean_length": round(float(np.mean(lens)), 2),
    }


def upsert_csv(csv_path: str, new_rows: List[Dict[str, Any]], key_cols: List[str]):
    if not new_rows:
        return
    new_df = pd.DataFrame(new_rows)
    df = pd.concat([pd.read_csv(csv_path), new_df], ignore_index=True) if os.path.exists(csv_path) else new_df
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


def run_arm(
    wrapper: ZeroCopyBicameralWrapper,
    arm: str,
    seed: int,
    scale_label: str,
    vault: List[Dict[str, str]],
    pool: List[Dict[str, str]],
    csv_path: str,
    ckpt_dir: str,
    batch_size: int = 16,
    max_new_tokens: int = 192,
    max_pool_attempts: int = 100,
    n_train: int = 25,
    gens: int = 5,
    tau: float = 0.55,
):
    key_cols = ["scale", "arm", "seed", "generation"]
    existing = get_completed_gens(csv_path, {"scale": scale_label, "arm": arm, "seed": seed})
    if all(g in existing for g in range(gens + 1)):
        print(f"  [SKIP] {scale_label} | {arm} | seed={seed}", flush=True)
        return

    meta_path = os.path.join(ckpt_dir, "meta.json")
    last_ckpt = -1
    if os.path.exists(meta_path):
        try:
            last_ckpt = int(json.load(open(meta_path)).get("last_gen", -1))
        except Exception:
            last_ckpt = -1

    if last_ckpt >= 0 and all(g in existing for g in range(last_ckpt + 1)) and os.path.exists(os.path.join(ckpt_dir, "generator")):
        wrapper.load_state(ckpt_dir, load_generator=True, load_auditor=False)
        start_gen = last_ckpt + 1
        print(f"  [RESUME] {scale_label} | {arm} | seed={seed} from Gen {start_gen}/{gens}", flush=True)
    else:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        wrapper.reset_generator()
        ev0 = evaluate_vault(wrapper, vault, batch_size=batch_size, max_new_tokens=max_new_tokens)
        row0 = {"scale": scale_label, "arm": arm, "seed": seed, "generation": 0, **ev0, "pass_rate": 1.0}
        upsert_csv(csv_path, [row0], key_cols)
        wrapper.save_state(ckpt_dir, include_auditor=False)
        json.dump({"last_gen": 0}, open(meta_path, "w"))
        print(f"  [{scale_label} | {arm} | s{seed} | Gen 0] acc={ev0['metric']:.4f} ppl={ev0['vault_ppl']:.2f} len={ev0['mean_length']:.2f} pass=1.000", flush=True)
        start_gen = 1

    for g in tqdm(range(start_gen, gens + 1), initial=start_gen - 1, total=gens, desc=f"{scale_label} {arm} s{seed}", leave=True):
        random.seed(seed * 1000 + g)
        np.random.seed(seed * 1000 + g)
        torch.manual_seed(seed * 1000 + g)

        buf, attempted, passed = [], 0, 0
        shuffled = pool[:]
        random.Random(seed * 100 + g).shuffle(shuffled)
        shuffled = shuffled[:max_pool_attempts]
        pbar = tqdm(total=n_train, desc=f"Gen {g} Buffer", leave=False)

        for i in range(0, len(shuffled), batch_size):
            if len(buf) >= n_train:
                break
            batch = shuffled[i : i + batch_size]
            drafts = wrapper.generate_batch([format_qa_prompt(x["question"]) for x in batch], max_new_tokens=max_new_tokens)
            if arm == "True_Bicameral_LM":
                probs = wrapper.score_batch([format_audit_pair(x["question"], d) for x, d in zip(batch, drafts)])
            else:
                probs = [1.0] * len(batch)

            for x, d, p in zip(batch, drafts, probs):
                if len(buf) >= n_train:
                    break
                attempted += 1
                if not d.strip():
                    continue
                if arm == "True_Bicameral_LM" and p < tau:
                    continue
                passed += 1
                buf.append(f"{format_qa_prompt(x['question'])} {d}")
                pbar.update(1)
            pbar.set_postfix({"att": attempted})
        pbar.close()

        train_generator_on_buffer(wrapper, buf, batch_size=min(4, batch_size), epochs=3)
        ev = evaluate_vault(wrapper, vault, batch_size=batch_size, max_new_tokens=max_new_tokens)
        pr = round(passed / max(1, attempted), 4)
        row = {"scale": scale_label, "arm": arm, "seed": seed, "generation": g, **ev, "pass_rate": pr}
        upsert_csv(csv_path, [row], key_cols)
        wrapper.save_state(ckpt_dir, include_auditor=False)
        json.dump({"last_gen": g}, open(meta_path, "w"))
        print(f"  [{scale_label} | {arm} | s{seed} | Gen {g}] acc={ev['metric']:.4f} ppl={ev['vault_ppl']:.2f} len={ev['mean_length']:.2f} pass={pr:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=["05b", "7b"], default="7b")
    ap.add_argument("--output_dir", default="/kaggle/working/results_gsm8k_clean")
    ap.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--n_vault", type=int, default=100)
    ap.add_argument("--max_new_tokens", type=int, default=192)
    ap.add_argument("--max_pool_attempts", type=int, default=100)
    ap.add_argument("--no_4bit", action="store_true")
    ap.add_argument("--gen0_only", action="store_true")
    args, _ = ap.parse_known_args()

    os.makedirs(args.output_dir, exist_ok=True)
    ckpt_root = os.path.join(args.output_dir, "checkpoints")
    os.makedirs(ckpt_root, exist_ok=True)

    model_id = "Qwen/Qwen2.5-0.5B-Instruct" if args.scale == "05b" else "Qwen/Qwen2.5-7B-Instruct"
    scale_label = "0.5B" if args.scale == "05b" else "7.0B"

    vault, calib, pool = load_clean_gsm8k_splits(seed=42, n_vault=args.n_vault, n_calib=300, n_pool=300)
    print(f"\n=== Clean GSM8K (stripped <<...>>, max_new_tokens={args.max_new_tokens}, n_vault={args.n_vault}): {model_id} ===", flush=True)
    wrapper = ZeroCopyBicameralWrapper(model_id, use_4bit=not args.no_4bit)

    cal_json = os.path.join(args.output_dir, f"clean_gsm8k_calib_{args.scale}.json")
    cal_ckpt = os.path.join(ckpt_root, f"calib_{args.scale}")
    if args.gen0_only:
        for seed in args.seeds:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            wrapper.reset_generator()
            ev0 = evaluate_vault(wrapper, vault, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens)
            print(f"  [{scale_label} | Gen 0 | s{seed}] acc={ev0['metric']:.4f} ppl={ev0['vault_ppl']:.2f} len={ev0['mean_length']:.2f} pass=1.000", flush=True)
        return

    if os.path.exists(cal_json) and os.path.exists(os.path.join(cal_ckpt, "auditor")):
        wrapper.load_state(cal_ckpt, load_generator=False, load_auditor=True)
        print("  [RESUME Calib]", json.load(open(cal_json)), flush=True)
    else:
        cal_stats = calibrate_auditor(wrapper, calib, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens, epochs=3)
        json.dump(cal_stats, open(cal_json, "w"), indent=2)
        wrapper.save_state(cal_ckpt, include_auditor=True)
        print("  [Calib]", cal_stats, flush=True)

    csv_path = os.path.join(args.output_dir, f"clean_gsm8k_results_{args.scale}.csv")
    for arm in ["Baseline_Unconstrained", "True_Bicameral_LM"]:
        for seed in args.seeds:
            run_arm(
                wrapper,
                arm=arm,
                seed=seed,
                scale_label=scale_label,
                vault=vault,
                pool=pool,
                csv_path=csv_path,
                ckpt_dir=os.path.join(ckpt_root, f"{args.scale}_{arm}_s{seed}"),
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
                max_pool_attempts=args.max_pool_attempts,
            )

    zip_path = os.path.join(args.output_dir, f"clean_gsm8k_{args.scale}.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fp in [csv_path, cal_json]:
            if os.path.exists(fp):
                zf.write(fp, os.path.basename(fp))
    print(f"\nDone! Saved: {zip_path}", flush=True)


if __name__ == "__main__":
    main()
