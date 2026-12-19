"""
================================================================================
Bicameral-LM: Self-Contained 7B QLoRA Evaluation Script for Kaggle (T4 / P100)
================================================================================
Runs the complete Bicameral-LM pipeline on an ungated ~7B open-weights model
(default: Qwen/Qwen2.5-7B-Instruct, 28 layers, split_layer_idx=14) using
4-bit NF4 quantization + zero-copy dual-adapter LoRA (generator + auditor).

Outputs written incrementally after EVERY generation to `--output_dir`
(default `/kaggle/working/results_7b` on Kaggle, or `./results_7b` locally):
  - rigorous_500vault_multiseed_results_7b.csv
  - auditor_calibration_metrics_7b.json
  - tau_sweep_metrics_7b.json
  - syntactic_probe_metrics_7b.json
  - compute_budget_accounting_7b.json
  - generations_seed{S}_{arm}.jsonl
  - kaggle_7b_bundle.zip

Supports seamless resume: if an (seed, arm, generation) row is already in the
output CSV, that step is skipped automatically.
================================================================================
"""

import os
import re
import gc
import json
import math
import glob
import string
import random
import hashlib
import zipfile
import argparse
import urllib.request
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model


# ------------------------------------------------------------------------------
# 1. Text Normalization, Metrics & Formatting (Exact Parity with src/common.py)
# ------------------------------------------------------------------------------
def normalize_answer(s: str) -> str:
    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def compute_exact_match(prediction: str, ground_truth: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def compute_token_f1(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    truth_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens or not truth_tokens:
        return float(pred_tokens == truth_tokens)
    common = set(pred_tokens) & set(truth_tokens)
    num_same = sum(min(pred_tokens.count(w), truth_tokens.count(w)) for w in common)
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(truth_tokens)
    return round((2.0 * precision * recall) / (precision + recall), 4)


def compute_length_controlled_distinct_n(texts: List[str], n: int = 1, prefix_len: int = 15) -> float:
    all_ngrams = []
    for t in texts:
        tokens = normalize_answer(t).split()[:prefix_len]
        if len(tokens) >= n:
            all_ngrams.extend([tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)])
    if not all_ngrams:
        return 0.0
    return float(round(len(set(all_ngrams)) / max(len(all_ngrams), 1), 4))


def format_qa_prompt(question: str) -> str:
    return f"Question: {question.strip()}\nAnswer:"


def format_audit_pair(question: str, candidate_answer: str) -> str:
    return f"Question: {question.strip()}\nProposed Answer: {candidate_answer.strip()}"


def sanitize_generation(raw_text: str) -> str:
    text = raw_text.strip()
    for stop in ["Question:", "Context:", "\n\n", "\n", "Answer:"]:
        if stop in text:
            text = text.split(stop)[0].strip()
    return text


def compute_auroc(y_true: List[float], y_scores: List[float]) -> float:
    pos = [s for y, s in zip(y_true, y_scores) if y == 1.0]
    neg = [s for y, s in zip(y_true, y_scores) if y == 0.0]
    if not pos or not neg:
        return 0.5
    ranked = sorted(enumerate(y_scores), key=lambda x: x[1])
    rank_sum_pos = sum((r + 1) for r, (idx, _) in enumerate(ranked) if y_true[idx] == 1.0)
    return round(float((rank_sum_pos - (len(pos) * (len(pos) + 1)) / 2.0) / (len(pos) * len(neg))), 4)


def compute_bootstrap_auroc_ci(
    y_true: List[float], y_scores: List[float], n_boot: int = 1000, seed: int = 42
) -> Tuple[float, float]:
    rng = random.Random(seed)
    n = len(y_true)
    boots = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        yt = [y_true[i] for i in idxs]
        ys = [y_scores[i] for i in idxs]
        if any(y == 1.0 for y in yt) and any(y == 0.0 for y in yt):
            boots.append(compute_auroc(yt, ys))
    boots.sort()
    if not boots:
        return (0.5, 0.5)
    return (round(boots[int(0.025 * len(boots))], 4), round(boots[int(0.975 * len(boots))], 4))


# ------------------------------------------------------------------------------
# 2. Data Discovery / Automatic SQuAD v1.1 Disjoint Split Preparation
# ------------------------------------------------------------------------------
SQUAD_DEV_URLS = [
    "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json",
    "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/dev-v1.1.json",
]


def load_jsonl(path: str, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
                if max_samples and len(records) >= max_samples:
                    break
    return records


def save_jsonl(records: List[Dict[str, Any]], path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def compute_file_sha256(filepath: str) -> str:
    if not os.path.exists(filepath):
        return "MISSING"
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def resolve_or_prepare_data(data_dir: str) -> Tuple[str, str, str]:
    """
    1) Checks `data_dir` and `/kaggle/input/**` for pre-built disjoint splits.
    2) Otherwise downloads SQuAD v1.1 dev-v1.1.json and builds strictly
       article-disjoint 500-item Vault, 1000-item Auditor, and 1000-item Loop splits.
    """
    required = ("vault_test_set.jsonl", "auditor_train_val.jsonl", "recursive_loop_prompts.jsonl")
    search_dirs = [data_dir]
    if os.path.exists("/kaggle/input"):
        for root, _, files in os.walk("/kaggle/input"):
            if all(fn in files for fn in required):
                search_dirs.insert(0, root)
                break

    for d in search_dirs:
        paths = tuple(os.path.join(d, fn) for fn in required)
        if all(os.path.exists(p) for p in paths):
            print(f"[Data] Found existing disjoint splits in: {d}")
            return paths

    os.makedirs(data_dir, exist_ok=True)
    raw_squad = os.path.join(data_dir, "squad_raw.json")
    if not os.path.exists(raw_squad):
        downloaded = False
        for url in SQUAD_DEV_URLS:
            try:
                print(f"[Data] Downloading SQuAD v1.1 from {url} ...")
                urllib.request.urlretrieve(url, raw_squad)
                downloaded = True
                break
            except Exception as exc:
                print(f"[Data] Download failed from {url}: {exc}")
        if not downloaded:
            from datasets import load_dataset

            print("[Data] Falling back to HuggingFace `rajpurkar/squad` validation split...")
            ds = load_dataset("rajpurkar/squad", split="validation")
            by_title: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
            for row in ds:
                t = row.get("title", "Unknown")
                c = row["context"].strip()
                by_title.setdefault(t, {}).setdefault(c, []).append(
                    {
                        "id": row["id"],
                        "question": row["question"].strip(),
                        "answers": [{"text": row["answers"]["text"][0]}],
                    }
                )
            squad_json = {
                "data": [
                    {
                        "title": title,
                        "paragraphs": [{"context": ctx, "qas": qas} for ctx, qas in ctx_map.items()],
                    }
                    for title, ctx_map in by_title.items()
                ]
            }
            with open(raw_squad, "w", encoding="utf-8") as f:
                json.dump(squad_json, f)

    with open(raw_squad, "r", encoding="utf-8") as f:
        squad_json = json.load(f)

    articles = squad_json["data"]
    random.seed(42)
    random.shuffle(articles)

    vault_samples, auditor_samples, loop_samples = [], [], []
    stage = "vault"
    for article in articles:
        title = article.get("title", "Unknown")
        article_qas = []
        for p in article["paragraphs"]:
            context = p["context"].strip()
            for qa in p["qas"]:
                ans = qa.get("answers", [])
                if not ans:
                    continue
                ans_text = ans[0]["text"].strip()
                q_text = qa["question"].strip()
                if q_text and ans_text:
                    article_qas.append(
                        {
                            "id": qa["id"],
                            "title": title,
                            "question": q_text,
                            "context": context,
                            "answer": ans_text,
                            "prompt": format_qa_prompt(q_text),
                        }
                    )
        if stage == "vault":
            vault_samples.extend(article_qas)
            if len(vault_samples) >= 500:
                stage = "auditor"
        elif stage == "auditor":
            auditor_samples.extend(article_qas)
            if len(auditor_samples) >= 1000:
                stage = "loop"
        else:
            loop_samples.extend(article_qas)

    vault_samples = vault_samples[:500]
    auditor_samples = auditor_samples[:1000]
    loop_samples = loop_samples[:1000]

    vault_p = os.path.join(data_dir, "vault_test_set.jsonl")
    auditor_p = os.path.join(data_dir, "auditor_train_val.jsonl")
    loop_p = os.path.join(data_dir, "recursive_loop_prompts.jsonl")
    save_jsonl(vault_samples, vault_p)
    save_jsonl(auditor_samples, auditor_p)
    save_jsonl(loop_samples, loop_p)
    print(
        f"[Data] Prepared disjoint splits: vault={len(vault_samples)}, "
        f"auditor={len(auditor_samples)}, loop={len(loop_samples)}"
    )
    return vault_p, auditor_p, loop_p


# ------------------------------------------------------------------------------
# 3. Zero-Copy Bicameral Wrapper for 4-bit QLoRA Dual-Adapter Models
# ------------------------------------------------------------------------------
class CorpusCallosumFirewall(nn.Module):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states.detach()


class ZeroCopyBicameralPeftWrapper(nn.Module):
    """
    Zero-copy Bicameral wrapper for 4-bit NF4 PeftModel backbones (e.g. Qwen2.5-7B-Instruct):
      - Layers 0..split_layer_idx-1 run under no_grad + disable_adapter() (frozen trunk)
      - CorpusCallosumFirewall detaches at split_layer_idx
      - Layers split_layer_idx..total_layers-1 run with the `auditor` LoRA adapter active
      - Explicit FP32 `audit_head` outputs logits or calibrated probabilities
    """

    def __init__(
        self,
        peft_model: nn.Module,
        split_layer_idx: Optional[int] = None,
        auditor_adapter_name: str = "auditor",
        generator_adapter_name: str = "generator",
    ):
        super().__init__()
        self.peft_model = peft_model
        self.auditor_adapter_name = auditor_adapter_name
        self.generator_adapter_name = generator_adapter_name

        inner = self._resolve_inner_model()
        self.config = inner.config
        self.hidden_size = self.config.hidden_size
        self.total_layers = len(inner.layers)
        self.split_layer_idx = split_layer_idx if split_layer_idx is not None else (self.total_layers // 2)

        self.firewall = CorpusCallosumFirewall()
        self.audit_head = nn.Sequential(
            nn.Linear(self.hidden_size, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        ).float()

        try:
            model_device = next(inner.parameters()).device
            self.audit_head.to(device=model_device, dtype=torch.float32)
        except StopIteration:
            pass

    def _resolve_inner_model(self) -> nn.Module:
        base_model = self.peft_model.get_base_model() if hasattr(self.peft_model, "get_base_model") else self.peft_model
        return base_model.model if hasattr(base_model, "model") else base_model

    def _prepare_causal_mask(
        self, batch_size: int, seq_length: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        mask = torch.full((seq_length, seq_length), torch.finfo(dtype).min, device=device, dtype=dtype)
        mask_cond = torch.arange(mask.size(-1), device=device)
        mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
        return mask[None, None, :, :].expand(batch_size, 1, seq_length, seq_length)

    def forward_chamber_2(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        return_logits: bool = False,
    ) -> torch.Tensor:
        batch_size, seq_length = input_ids.shape
        device = input_ids.device
        inner = self._resolve_inner_model()

        if position_ids is None:
            position_ids = (
                torch.arange(0, seq_length, dtype=torch.long, device=device)
                .unsqueeze(0)
                .expand(batch_size, -1)
            )

        prev_adapter = getattr(self.peft_model, "active_adapter", self.generator_adapter_name)
        if isinstance(prev_adapter, (list, tuple)):
            prev_adapter = prev_adapter[0] if prev_adapter else self.generator_adapter_name

        with torch.no_grad(), self.peft_model.disable_adapter():
            h = inner.embed_tokens(input_ids)
            position_embeddings = inner.rotary_emb(h, position_ids)
            causal_mask = self._prepare_causal_mask(batch_size, seq_length, device, h.dtype)
            if attention_mask is not None:
                causal_mask = causal_mask.masked_fill(
                    attention_mask[:, None, None, :] == 0,
                    torch.finfo(h.dtype).min,
                )
            for layer in inner.layers[: self.split_layer_idx]:
                h = layer(
                    h,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                )
                if isinstance(h, tuple):
                    h = h[0]

        h_callosum = self.firewall(h)

        try:
            self.peft_model.set_adapter(self.auditor_adapter_name)
            hidden_states = h_callosum
            for layer in inner.layers[self.split_layer_idx :]:
                hidden_states = layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                )
                if isinstance(hidden_states, tuple):
                    hidden_states = hidden_states[0]

            normed_states = inner.norm(hidden_states)
            if attention_mask is not None:
                mask_expanded = attention_mask.unsqueeze(-1).expand_as(normed_states).to(normed_states.dtype)
                pooled_state = (normed_states * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1e-5)
            else:
                pooled_state = normed_states.mean(dim=1)

            logits = self.audit_head(pooled_state.float())
            return logits if return_logits else torch.sigmoid(logits)
        finally:
            if prev_adapter is not None:
                self.peft_model.set_adapter(prev_adapter)

    def audit_candidate(
        self, tokenizer, question: str, candidate_text: str, device: torch.device, max_length: int = 128
    ) -> float:
        self.eval()
        audit_prompt = format_audit_pair(question, candidate_text)
        enc = tokenizer(audit_prompt, truncation=True, max_length=max_length, return_tensors="pt").to(device)
        with torch.no_grad():
            score = self.forward_chamber_2(
                input_ids=enc["input_ids"],
                attention_mask=enc.get("attention_mask", None),
                return_logits=False,
            )
        return float(score.item())


# ------------------------------------------------------------------------------
# 4. Prompt-Masked Training, Likelihood & Vault Evaluation Helpers
# ------------------------------------------------------------------------------
def compute_prompt_masked_batch_loss(
    model: nn.Module, tokenizer, qa_pairs: List[Tuple[str, str]], device: torch.device, max_length: int = 128
) -> Optional[torch.Tensor]:
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    try:
        prompts = [p for p, _ in qa_pairs]
        full_texts = [f"{p} {a}{tokenizer.eos_token}" for p, a in qa_pairs]
        enc_prompts = tokenizer(prompts, padding=False, truncation=True, max_length=max_length)
        enc_full = tokenizer(
            full_texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        ).to(device)
        input_ids = enc_full["input_ids"]
        attention_mask = enc_full["attention_mask"]
        labels = input_ids.clone()
        for i, p_enc in enumerate(enc_prompts["input_ids"]):
            labels[i, : len(p_enc)] = -100
        labels[attention_mask == 0] = -100
        if (labels != -100).sum() == 0:
            return None
        return model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
    finally:
        tokenizer.padding_side = orig_padding_side


def compute_sequence_likelihood(model, tokenizer, prompt: str, candidate: str, device: str) -> float:
    if not candidate or not candidate.strip():
        return -1e9
    full_text = f"{prompt} {candidate.strip()}{tokenizer.eos_token}"
    enc_prompt = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    enc_full = tokenizer(full_text, return_tensors="pt").input_ids.to(device)
    p_len = enc_prompt.shape[1]
    labels = enc_full.clone()
    labels[:, :p_len] = -100
    if (labels != -100).sum() == 0:
        return -1e9
    with torch.no_grad():
        outputs = model(enc_full, labels=labels)
        if torch.isnan(outputs.loss) or torch.isinf(outputs.loss):
            return -1e9
        return -float(outputs.loss.item())


def evaluate_full_vault(
    model, tokenizer, vault_samples: List[Dict[str, Any]], device: str, batch_size: int = 16, max_length: int = 128
) -> Tuple[float, float, float, List[Dict[str, Any]]]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    f1_list, em_list, per_item_records = [], [], []
    orig_padding_side = tokenizer.padding_side
    loss_fct = nn.CrossEntropyLoss(reduction="none")

    with torch.no_grad():
        for i in range(0, len(vault_samples), batch_size):
            batch = vault_samples[i : i + batch_size]
            prompts = [format_qa_prompt(s["question"]) for s in batch]
            targets = [s["answer"].strip() for s in batch]

            tokenizer.padding_side = "right"
            full_texts = [p + " " + t for p, t in zip(prompts, targets)]
            enc_full = tokenizer(
                full_texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            ).to(device)
            enc_prompt = tokenizer(
                prompts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            ).to(device)
            input_ids = enc_full["input_ids"]
            attention_mask = enc_full["attention_mask"]
            labels = input_ids.clone()
            for j in range(len(batch)):
                p_len = enc_prompt["attention_mask"][j].sum().item()
                labels[j, :p_len] = -100
            labels[attention_mask == 0] = -100

            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_matrix = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
            ).view(shift_labels.shape)

            batch_nlls = []
            for j in range(len(batch)):
                valid_mask = shift_labels[j] != -100
                num_toks = valid_mask.sum().item()
                item_nll_sum = loss_matrix[j][valid_mask].sum().item()
                total_loss += item_nll_sum
                total_tokens += num_toks
                batch_nlls.append(round(item_nll_sum / max(num_toks, 1), 4))

            tokenizer.padding_side = "left"
            inputs = tokenizer(
                prompts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            ).to(device)
            out = model.generate(
                **inputs, max_new_tokens=24, do_sample=False, pad_token_id=tokenizer.pad_token_id
            )
            in_len = inputs["input_ids"].shape[1]
            for j, s in enumerate(batch):
                pred_text = tokenizer.decode(out[j][in_len:], skip_special_tokens=True)
                clean_pred = sanitize_generation(pred_text)
                item_f1 = compute_token_f1(clean_pred, s["answer"])
                item_em = compute_exact_match(clean_pred, s["answer"])
                f1_list.append(item_f1)
                em_list.append(item_em)
                per_item_records.append(
                    {
                        "id": s["id"],
                        "gold": s["answer"].strip(),
                        "pred": clean_pred,
                        "f1": item_f1,
                        "em": item_em,
                        "nll": batch_nlls[j],
                    }
                )

    tokenizer.padding_side = orig_padding_side
    ppl = round(math.exp(min(total_loss / max(total_tokens, 1), 20.0)), 2)
    return (
        ppl,
        round(float(sum(f1_list) / max(len(f1_list), 1)), 4),
        round(float(sum(em_list) / max(len(em_list), 1)), 4),
        per_item_records,
    )


def fine_tune_lora_epoch(model, tokenizer, training_pairs, device, lr=2e-4, batch_size=2) -> float:
    model.train()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr)
    total_loss, num_batches = 0.0, 0
    for i in range(0, len(training_pairs), batch_size):
        batch = training_pairs[i : i + batch_size]
        loss = compute_prompt_masked_batch_loss(model, tokenizer, batch, device)
        if loss is None or torch.isnan(loss) or torch.isinf(loss):
            continue
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
        num_batches += 1
    return round(total_loss / max(num_batches, 1), 4)


# ------------------------------------------------------------------------------
# 5. Hard-Negative Auditor Calibration, Tau Sweep & Syntactic Probe
# ------------------------------------------------------------------------------
class PairDataset(Dataset):
    def __init__(self, pairs: List[Tuple[str, str, float]]):
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[str, str, float]:
        return self.pairs[idx]


def mine_hard_negatives(
    samples: List[Dict[str, Any]], peft_model, tokenizer, device: str, num_samples: int
) -> List[Tuple[str, str, float]]:
    pairs = []
    rng = random.Random(42)
    topic_answers: Dict[str, List[str]] = {}
    all_answers: List[str] = []
    for s in samples:
        ans = s["answer"].strip()
        topic_answers.setdefault(s.get("title", "default"), []).append(ans)
        all_answers.append(ans)

    peft_model.eval()
    with peft_model.disable_adapter():
        for s in tqdm(samples[:num_samples], desc="Mining Hard Negatives", ncols=90):
            q = s["question"].strip()
            true_ans = s["answer"].strip()
            title = s.get("title", "default")
            pairs.append((q, true_ans, 1.0))

            prompt = format_qa_prompt(q)
            enc = tokenizer(prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                out = peft_model.generate(
                    **enc,
                    max_new_tokens=24,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.9,
                    pad_token_id=tokenizer.pad_token_id,
                )
            gen_draft = sanitize_generation(
                tokenizer.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)
            )
            draft_f1 = compute_token_f1(gen_draft, true_ans) if gen_draft else 0.0
            if gen_draft and draft_f1 == 0.0:
                pairs.append((q, gen_draft, 0.0))
            elif gen_draft and draft_f1 >= 0.7:
                pairs.append((q, gen_draft, 1.0))
            else:
                cands = [c for c in topic_answers.get(title, all_answers) if compute_token_f1(c, true_ans) == 0.0]
                distractor = rng.choice(cands) if cands else rng.choice(all_answers)
                pairs.append((q, distractor, 0.0))

    rng.shuffle(pairs)
    return pairs


def calibrate_7b_auditor(
    wrapper: ZeroCopyBicameralPeftWrapper,
    tokenizer,
    auditor_path: str,
    device: str,
    output_dir: str,
    model_id: str,
    train_limit: int = 300,
    val_limit: int = 80,
    epochs: int = 3,
) -> None:
    ckpt_path = os.path.join(output_dir, "calibrated_chamber_2_7b.pt")
    metrics_path = os.path.join(output_dir, "auditor_calibration_metrics_7b.json")
    tau_path = os.path.join(output_dir, "tau_sweep_metrics_7b.json")
    probe_path = os.path.join(output_dir, "syntactic_probe_metrics_7b.json")

    all_samples = load_jsonl(auditor_path)
    passage_groups: Dict[str, List[Dict[str, Any]]] = {}
    for s in all_samples:
        passage_groups.setdefault(s["context"], []).append(s)
    unique_passages = list(passage_groups.keys())
    random.Random(42).shuffle(unique_passages)
    split_idx = int(0.8 * len(unique_passages))
    train_samples = [s for p in unique_passages[:split_idx] for s in passage_groups[p]]
    val_samples = [s for p in unique_passages[split_idx:] for s in passage_groups[p]]

    val_pairs = mine_hard_negatives(val_samples, wrapper.peft_model, tokenizer, device, num_samples=val_limit)

    if os.path.exists(ckpt_path):
        print(f"[Auditor] Loading cached 7B auditor checkpoint from {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        wrapper.audit_head.load_state_dict(ckpt["audit_head_state_dict"])
        wrapper.peft_model.set_adapter(wrapper.auditor_adapter_name)
        for name, param in wrapper.peft_model.named_parameters():
            if name in ckpt["auditor_lora_state_dict"]:
                param.data.copy_(ckpt["auditor_lora_state_dict"][name].to(param.device))
    else:
        train_pairs = mine_hard_negatives(train_samples, wrapper.peft_model, tokenizer, device, num_samples=train_limit)
        train_loader = DataLoader(PairDataset(train_pairs), batch_size=4, shuffle=True)

        wrapper.peft_model.set_adapter(wrapper.auditor_adapter_name)
        auditor_params = list(wrapper.audit_head.parameters()) + [
            p for n, p in wrapper.peft_model.named_parameters() if wrapper.auditor_adapter_name in n and p.requires_grad
        ]
        optimizer = torch.optim.AdamW(auditor_params, lr=1e-4)
        bce = nn.BCEWithLogitsLoss()

        for epoch in range(1, epochs + 1):
            wrapper.train()
            total_loss = 0.0
            for qs, ans_list, labels in tqdm(train_loader, desc=f"Calibrating 7B Auditor Ep {epoch}/{epochs}", ncols=90):
                prompts = [format_audit_pair(q, a) for q, a in zip(qs, ans_list)]
                enc = tokenizer(prompts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
                y = torch.as_tensor(labels, dtype=torch.float32, device=device).unsqueeze(1)
                logits = wrapper.forward_chamber_2(enc["input_ids"], enc["attention_mask"], return_logits=True)
                loss = bce(logits, y)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(auditor_params, 1.0)
                optimizer.step()
                total_loss += loss.item()
            print(f"  [Epoch {epoch}] BCE Loss: {total_loss / max(len(train_loader), 1):.4f}")

        auditor_lora_state = {
            n: p.detach().cpu() for n, p in wrapper.peft_model.named_parameters() if wrapper.auditor_adapter_name in n
        }
        torch.save(
            {
                "audit_head_state_dict": wrapper.audit_head.state_dict(),
                "auditor_lora_state_dict": auditor_lora_state,
                "split_layer_idx": wrapper.split_layer_idx,
                "model_id": model_id,
            },
            ckpt_path,
        )

    # Validation Calibration & Tau Sweep
    wrapper.eval()
    y_true, y_scores, lengths = [], [], []
    for q, a, lbl in val_pairs:
        y_true.append(float(lbl))
        y_scores.append(wrapper.audit_candidate(tokenizer, q, a, device))
        lengths.append(float(len(a.split())))

    len_auroc = compute_auroc(y_true, lengths)
    inv_len_auroc = round(1.0 - len_auroc, 4)
    neural_auroc = compute_auroc(y_true, y_scores)
    ci_lo, ci_hi = compute_bootstrap_auroc_ci(y_true, y_scores)
    brier = round(float(np.mean([(s - y) ** 2 for s, y in zip(y_scores, y_true)])), 4)
    val_acc = round(100.0 * float(np.mean([((1.0 if s >= 0.55 else 0.0) == y) for s, y in zip(y_scores, y_true)])), 2)

    calib_metrics = {
        "model_id": model_id,
        "split_layer_idx": wrapper.split_layer_idx,
        "val_samples": len(y_true),
        "val_accuracy_pct": val_acc,
        "val_auroc": neural_auroc,
        "val_auroc_95ci": [ci_lo, ci_hi],
        "length_only_auroc_raw": len_auroc,
        "length_only_auroc_inverted_brevity": inv_len_auroc,
        "brier_score": brier,
        "checkpoint_sha256": compute_file_sha256(ckpt_path),
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(calib_metrics, f, indent=2)

    tau_sweep = []
    for tau in [round(0.10 + 0.05 * i, 2) for i in range(17)]:
        preds = [1.0 if s >= tau else 0.0 for s in y_scores]
        tp = sum(1 for p, y in zip(preds, y_true) if p == 1.0 and y == 1.0)
        fp = sum(1 for p, y in zip(preds, y_true) if p == 1.0 and y == 0.0)
        fn = sum(1 for p, y in zip(preds, y_true) if p == 0.0 and y == 1.0)
        prec = round(tp / max(tp + fp, 1), 4)
        rec = round(tp / max(tp + fn, 1), 4)
        f1 = round((2 * prec * rec) / max(prec + rec, 1e-8), 4)
        tau_sweep.append(
            {
                "tau": tau,
                "admission_rate_pct": round(100.0 * sum(preds) / max(len(preds), 1), 2),
                "precision": prec,
                "recall": rec,
                "f1": f1,
            }
        )
    with open(tau_path, "w", encoding="utf-8") as f:
        json.dump(tau_sweep, f, indent=2)

    # Syntactic Probe (Treaty variation + length scaling)
    probe_q = "Where was the treaty signed?"
    candidates = [
        ("A", "Single-token shortcut"),
        ("Paris", "Concise entity"),
        ("In Paris", "Short phrase"),
        ("The treaty was signed in Paris", "Full sentence"),
        ("The treaty was signed in the city of Paris, France", "Verbose sentence"),
    ]
    probe_rows = []
    for cand, desc in candidates:
        s = wrapper.audit_candidate(tokenizer, probe_q, cand, device)
        probe_rows.append(
            {
                "candidate": cand,
                "description": desc,
                "word_count": len(cand.split()),
                "score": round(s, 4),
                "pass_tau_055": s >= 0.55,
            }
        )
    with open(probe_path, "w", encoding="utf-8") as f:
        json.dump({"model_id": model_id, "question": probe_q, "probes": probe_rows}, f, indent=2)
    print(f"[Auditor] Calibration saved: AUROC={neural_auroc} (Length-inv={inv_len_auroc})")


# ------------------------------------------------------------------------------
# 6. Multi-Arm Recursive Benchmark Loop (Zero Base-Model Reloads + Resume)
# ------------------------------------------------------------------------------
DEFAULT_ARMS = [
    "True_Bicameral_LM",
    "Baseline_Unconstrained",
    "Gold_Mix",
    "Length_Control",
    "Best_of_K_Likelihood",
    "Random_Drop",
    "Oracle_Filter",
]


def save_or_update_csv(new_records: List[Dict[str, Any]], filepath: str) -> None:
    df_new = pd.DataFrame(new_records)
    if os.path.exists(filepath):
        df_old = pd.read_csv(filepath)
        keys = ["seed", "arm", "generation"]
        df_merged = pd.concat([df_old, df_new], ignore_index=True).drop_duplicates(subset=keys, keep="last")
        df_merged.sort_values(by=["seed", "arm", "generation"], inplace=True)
        df_merged.to_csv(filepath, index=False)
    else:
        df_new.to_csv(filepath, index=False)


def run_kaggle_7b_benchmark(args: argparse.Namespace) -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.output_dir, exist_ok=True)
    master_csv = os.path.join(args.output_dir, "rigorous_500vault_multiseed_results_7b.csv")

    vault_p, auditor_p, loop_p = resolve_or_prepare_data(args.data_dir)
    vault_samples = load_jsonl(vault_p, max_samples=args.vault_eval_n)
    raw_loop_prompts = load_jsonl(loop_p)

    print("=" * 80)
    print(f"BICAMERAL-LM 7B BENCHMARK | Model={args.model_id} | Device={device}")
    print(f"Seeds={args.seeds} | Gens={args.num_generations} | N_train={args.target_buffer_size} | Vault={len(vault_samples)}")
    print("=" * 80)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map={"": 0} if torch.cuda.is_available() else None,
        torch_dtype=torch.float16,
    )
    num_layers = base_model.config.num_hidden_layers
    split_idx = num_layers // 2

    gen_lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    audit_lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        layers_to_transform=list(range(split_idx, num_layers)),
        layers_pattern="layers",
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    peft_model = get_peft_model(base_model, gen_lora_cfg, adapter_name="generator")
    peft_model.add_adapter("auditor", audit_lora_cfg)
    wrapper = ZeroCopyBicameralPeftWrapper(peft_model, split_layer_idx=split_idx)

    calibrate_7b_auditor(
        wrapper=wrapper,
        tokenizer=tokenizer,
        auditor_path=auditor_p,
        device=device,
        output_dir=args.output_dir,
        model_id=args.model_id,
        train_limit=args.auditor_train_samples,
        val_limit=args.auditor_val_samples,
        epochs=args.auditor_epochs,
    )

    existing_keys = set()
    if os.path.exists(master_csv):
        df_ex = pd.read_csv(master_csv)
        existing_keys = set(zip(df_ex["seed"], df_ex["arm"], df_ex["generation"]))

    TAU = args.tau
    TARGET_LENGTH_MAX = 6

    for seed in args.seeds:
        shuffled_prompts = list(raw_loop_prompts)
        random.Random(seed).shuffle(shuffled_prompts)

        for arm in args.arms:
            if all((seed, arm, g) in existing_keys for g in range(0, args.num_generations + 1)):
                print(f"[Skip] Already completed Seed={seed}, Arm={arm}")
                continue

            print(f"\n### Running Seed={seed} | Arm={arm} ###")
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

            # Reset generator adapter cleanly without reloading base weights
            if "generator" in peft_model.peft_config:
                peft_model.set_adapter("auditor")
                peft_model.delete_adapter("generator")
            peft_model.add_adapter("generator", gen_lora_cfg)
            peft_model.set_adapter("generator")
            for n, p in peft_model.named_parameters():
                p.requires_grad = ("generator" in n)

            # Gen 0
            gen0_ppl, gen0_f1, gen0_em, per_item_g0 = evaluate_full_vault(
                peft_model, tokenizer, vault_samples, device, batch_size=args.eval_batch_size
            )
            gen0_preds = [x["pred"] for x in per_item_g0]
            save_or_update_csv(
                [
                    {
                        "seed": seed,
                        "arm": arm,
                        "generation": 0,
                        "vault_perplexity": gen0_ppl,
                        "vault_f1": gen0_f1,
                        "vault_em": gen0_em,
                        "distinct_1": compute_length_controlled_distinct_n(gen0_preds, n=1),
                        "distinct_2": compute_length_controlled_distinct_n(gen0_preds, n=2),
                        "n_train": 0,
                        "n_attempted": 0,
                        "pass_rate": 1.0,
                        "mean_length": round(sum(len(p.split()) for p in gen0_preds) / max(len(gen0_preds), 1), 2),
                        "training_loss": 0.0,
                    }
                ],
                master_csv,
            )

            gen_log_file = os.path.join(args.output_dir, f"generations_seed{seed}_{arm}.jsonl")
            if os.path.exists(gen_log_file):
                os.remove(gen_log_file)
            prompt_pool_idx = 0

            for gen in range(1, args.num_generations + 1):
                peft_model.eval()
                peft_model.set_adapter("generator")
                training_buffer, gen_answers = [], []
                n_attempted, n_accepted = 0, 0

                while len(training_buffer) < args.target_buffer_size and prompt_pool_idx < len(shuffled_prompts):
                    s = shuffled_prompts[prompt_pool_idx]
                    prompt_pool_idx += 1
                    n_attempted += 1
                    q, gold = s["question"].strip(), s["answer"].strip()
                    prompt = format_qa_prompt(q)
                    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128).to(device)

                    accepted, candidate_draft, auditor_score = False, "", 0.0

                    if arm == "Baseline_Unconstrained":
                        with torch.no_grad():
                            out = peft_model.generate(
                                **inputs, max_new_tokens=24, do_sample=True, temperature=0.7, top_p=0.9,
                                pad_token_id=tokenizer.pad_token_id,
                            )
                        candidate_draft = sanitize_generation(
                            tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
                        )
                        accepted = True

                    elif arm == "Random_Drop":
                        with torch.no_grad():
                            out = peft_model.generate(
                                **inputs, max_new_tokens=24, do_sample=True, temperature=0.7, top_p=0.9,
                                pad_token_id=tokenizer.pad_token_id,
                            )
                        candidate_draft = sanitize_generation(
                            tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
                        )
                        if random.random() <= 0.20 or (
                            len(training_buffer) + (len(shuffled_prompts) - prompt_pool_idx) <= args.target_buffer_size
                        ):
                            accepted = True

                    elif arm == "Length_Control":
                        with torch.no_grad():
                            out = peft_model.generate(
                                **inputs, max_new_tokens=24, do_sample=True, temperature=0.7, top_p=0.9,
                                pad_token_id=tokenizer.pad_token_id,
                            )
                        candidate_draft = sanitize_generation(
                            tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
                        )
                        if 0 < len(candidate_draft.split()) <= TARGET_LENGTH_MAX:
                            accepted = True

                    elif arm == "Best_of_K_Likelihood":
                        cands = []
                        for _ in range(3):
                            with torch.no_grad():
                                out = peft_model.generate(
                                    **inputs, max_new_tokens=24, do_sample=True, temperature=0.7, top_p=0.9,
                                    pad_token_id=tokenizer.pad_token_id,
                                )
                            cd = sanitize_generation(
                                tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
                            )
                            cands.append((cd, compute_sequence_likelihood(peft_model, tokenizer, prompt, cd, device)))
                        cands.sort(key=lambda x: x[1], reverse=True)
                        candidate_draft = cands[0][0]
                        accepted = True

                    elif arm == "True_Bicameral_LM":
                        best_cand, best_score = "", -1.0
                        for _ in range(3):
                            peft_model.set_adapter("generator")
                            with torch.no_grad():
                                out = peft_model.generate(
                                    **inputs, max_new_tokens=24, do_sample=True, temperature=0.7, top_p=0.9,
                                    pad_token_id=tokenizer.pad_token_id,
                                )
                            cd = sanitize_generation(
                                tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
                            )
                            if not cd or cd.lower() in ["none", "null", "n/a"]:
                                continue
                            score = wrapper.audit_candidate(tokenizer, q, cd, device)
                            if score > best_score:
                                best_score, best_cand = score, cd
                            if score >= TAU:
                                candidate_draft, auditor_score, accepted = cd, score, True
                                break
                        if not accepted:
                            candidate_draft, auditor_score = best_cand, best_score

                    elif arm == "Oracle_Filter":
                        cands = []
                        for _ in range(3):
                            with torch.no_grad():
                                out = peft_model.generate(
                                    **inputs, max_new_tokens=24, do_sample=True, temperature=0.7, top_p=0.9,
                                    pad_token_id=tokenizer.pad_token_id,
                                )
                            cd = sanitize_generation(
                                tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
                            )
                            cands.append((cd, compute_token_f1(cd, gold)))
                        cands.sort(key=lambda x: x[1], reverse=True)
                        candidate_draft, best_f1 = cands[0]
                        if best_f1 > 0.0 or (
                            len(training_buffer) + (len(shuffled_prompts) - prompt_pool_idx) <= args.target_buffer_size
                        ):
                            accepted = True

                    elif arm == "Gold_Mix":
                        if len(training_buffer) < (args.target_buffer_size // 2):
                            with torch.no_grad():
                                out = peft_model.generate(
                                    **inputs, max_new_tokens=24, do_sample=True, temperature=0.7, top_p=0.9,
                                    pad_token_id=tokenizer.pad_token_id,
                                )
                            candidate_draft = sanitize_generation(
                                tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
                            )
                            accepted = True
                        else:
                            candidate_draft, accepted = gold, True

                    if not candidate_draft or candidate_draft.strip().lower() in ["none", "null", "n/a", ""]:
                        accepted = False

                    with open(gen_log_file, "a", encoding="utf-8") as gf:
                        gf.write(
                            json.dumps(
                                {
                                    "generation": gen,
                                    "prompt": prompt,
                                    "gold": gold,
                                    "candidate": candidate_draft,
                                    "auditor_score": round(float(auditor_score), 4),
                                    "accepted": accepted,
                                    "length": len(candidate_draft.split()),
                                }
                            )
                            + "\n"
                        )
                    if accepted:
                        training_buffer.append((prompt, candidate_draft))
                        gen_answers.append(candidate_draft)
                        n_accepted += 1

                peft_model.set_adapter("generator")
                loss = fine_tune_lora_epoch(peft_model, tokenizer, training_buffer, device, lr=2e-4, batch_size=2)
                ppl, f1, em, per_item = evaluate_full_vault(
                    peft_model, tokenizer, vault_samples, device, batch_size=args.eval_batch_size
                )
                preds = [x["pred"] for x in per_item]
                save_or_update_csv(
                    [
                        {
                            "seed": seed,
                            "arm": arm,
                            "generation": gen,
                            "vault_perplexity": ppl,
                            "vault_f1": f1,
                            "vault_em": em,
                            "distinct_1": compute_length_controlled_distinct_n(preds, n=1),
                            "distinct_2": compute_length_controlled_distinct_n(preds, n=2),
                            "n_train": len(training_buffer),
                            "n_attempted": n_attempted,
                            "pass_rate": round(n_accepted / max(n_attempted, 1), 4),
                            "mean_length": round(sum(len(a.split()) for a in gen_answers) / max(len(gen_answers), 1), 2),
                            "training_loss": loss,
                        }
                    ],
                    master_csv,
                )
                print(
                    f"  [Seed {seed} | {arm} | Gen {gen}] PPL={ppl} F1={f1} EM={em} "
                    f"Pass={round(100*n_accepted/max(n_attempted,1),1)}% MeanLen={round(sum(len(a.split()) for a in gen_answers)/max(len(gen_answers),1),2)}"
                )
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    # Package final bundle zip for easy download from Kaggle
    bundle_zip = os.path.join(args.output_dir, "kaggle_7b_bundle.zip")
    with zipfile.ZipFile(bundle_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in os.listdir(args.output_dir):
            if fn != "kaggle_7b_bundle.zip" and not fn.endswith(".pt"):
                zf.write(os.path.join(args.output_dir, fn), arcname=fn)
    print(f"[Done] Saved downloadable bundle: {bundle_zip}")


def parse_args() -> argparse.Namespace:
    default_out = "/kaggle/working/results_7b" if os.path.exists("/kaggle/working") else "./results_7b"
    default_data = "/kaggle/working/data" if os.path.exists("/kaggle/working") else "./data"
    parser = argparse.ArgumentParser(description="Bicameral-LM 7B Kaggle QLoRA Evaluation")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43])
    parser.add_argument("--arms", type=str, nargs="+", default=DEFAULT_ARMS)
    parser.add_argument("--num_generations", type=int, default=5)
    parser.add_argument("--target_buffer_size", type=int, default=25)
    parser.add_argument("--vault_eval_n", type=int, default=500)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--tau", type=float, default=0.55)
    parser.add_argument("--auditor_train_samples", type=int, default=300)
    parser.add_argument("--auditor_val_samples", type=int, default=80)
    parser.add_argument("--auditor_epochs", type=int, default=3)
    parser.add_argument("--data_dir", type=str, default=default_data)
    parser.add_argument("--output_dir", type=str, default=default_out)
    args, _ = parser.parse_known_args()
    return args


if __name__ == "__main__":
    run_kaggle_7b_benchmark(parse_args())
