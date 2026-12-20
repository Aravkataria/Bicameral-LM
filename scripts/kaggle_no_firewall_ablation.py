"""
================================================================================
Bicameral-LM: No-Firewall / Shared-Adapter Ablation (0.5B on SQuAD)
================================================================================
Self-contained Kaggle (T4 16GB) script testing whether removing the physical
gradient/adapter firewall (disable_adapter + detach + separate auditor LoRA)
degrades self-curation compared to Exp B's isolated Bicameral arms.

Uses the exact same SQuAD v1.1 split (seed=42, n_vault=300, n_calib=400,
n_pool=400) and Qwen/Qwen2.5-0.5B-Instruct backbone as Exp B, running 2 arms
(3 seeds [41, 42, 43], Gen 0..5, N_train=25, tau=0.55):
  - No_Firewall_Frozen       (shared LoRA calibrated at Gen 0; generator updates
                              the same shared LoRA in Gen 1..5 without isolation)
  - No_Firewall_Recalibrated (shared LoRA + head re-calibrated before each gen
                              without disable_adapter() or h.detach())

Outputs written incrementally (full resume support) to `--output_dir`:
  - no_firewall_squad_results.csv
  - no_firewall_bundle.zip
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
    for marker in ["\nQuestion:", "\nUser:", "<|im_end|>", "<|endoftext|>"]:
        if marker in text:
            text = text.split(marker)[0]
    return text.strip()


def format_qa_prompt(q: str) -> str:
    return f"Question: {q}\nAnswer:"


def format_audit_pair(q: str, a: str) -> str:
    return f"Question: {q}\nProposed Answer: {a}"


# ------------------------------------------------------------------------------
# 2. Dataset: SQuAD v1.1 (Same Split as Exp B)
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
# 3. No-Firewall Shared-Adapter Wrapper (No Isolation / No Detach)
# ------------------------------------------------------------------------------
class SharedAdapterNoFirewallWrapper(nn.Module):
    def __init__(self, model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"):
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
        self.hidden_size = int(base.config.hidden_size)

        shared_lora = LoraConfig(
            r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.05, task_type="CAUSAL_LM"
        )
        self.peft_model = get_peft_model(base, shared_lora, adapter_name="shared")
        self.peft_model.set_adapter("shared")

        head_dev = self.peft_model.base_model.model.model.norm.weight.device
        self.head = nn.Sequential(
            nn.Linear(self.hidden_size, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        ).to(device=head_dev, dtype=torch.float32)

        self.save_dir = f"/tmp/init_shared_{abs(hash(model_id))}"
        self.peft_model.save_pretrained(self.save_dir, selected_adapters=["shared"])
        torch.save(self.head.state_dict(), os.path.join(self.save_dir, "head_init.pt"))

    def reset_all(self):
        self.peft_model.load_adapter(os.path.join(self.save_dir, "shared"), adapter_name="shared", is_trainable=True)
        self.peft_model.set_adapter("shared")
        self.head.load_state_dict(torch.load(os.path.join(self.save_dir, "head_init.pt"), map_location=next(self.head.parameters()).device))

    def save_state(self, ckpt_dir: str):
        os.makedirs(ckpt_dir, exist_ok=True)
        self.peft_model.save_pretrained(ckpt_dir, selected_adapters=["shared"])
        torch.save(self.head.state_dict(), os.path.join(ckpt_dir, "head.pt"))

    def load_state(self, ckpt_dir: str):
        if os.path.exists(os.path.join(ckpt_dir, "shared")):
            self.peft_model.load_adapter(os.path.join(ckpt_dir, "shared"), adapter_name="shared", is_trainable=True)
        head_p = os.path.join(ckpt_dir, "head.pt")
        if os.path.exists(head_p):
            self.head.load_state_dict(torch.load(head_p, map_location=next(self.head.parameters()).device))
        self.peft_model.set_adapter("shared")

    def forward_auditor_no_firewall(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # No disable_adapter(), no depth split, no detach(): end-to-end shared adapter
        self.peft_model.set_adapter("shared")
        out = self.peft_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        h = out.hidden_states[-1]
        m = attention_mask.to(h.device).unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        head_dev = next(self.head.parameters()).device
        return self.head(pooled.to(device=head_dev, dtype=torch.float32)).squeeze(-1)


@torch.no_grad()
def generate_batch(wrapper: SharedAdapterNoFirewallWrapper, prompts: List[str], max_new_tokens: int = 24) -> List[str]:
    wrapper.peft_model.set_adapter("shared")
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
def score_pairs(wrapper: SharedAdapterNoFirewallWrapper, pairs: List[str], batch_size: int = 32) -> List[float]:
    wrapper.peft_model.eval()
    wrapper.head.eval()
    tok = wrapper.tokenizer
    tok.padding_side = "right"
    scores = []
    for i in range(0, len(pairs), batch_size):
        enc = tok(pairs[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=256).to(wrapper.peft_model.device)
        logits = wrapper.forward_auditor_no_firewall(enc["input_ids"], enc["attention_mask"])
        scores.extend(torch.sigmoid(logits).cpu().tolist())
    tok.padding_side = "left"
    return scores


def calibrate_shared_auditor(wrapper: SharedAdapterNoFirewallWrapper, calib_items: List[Dict[str, str]], max_new_tokens: int = 24, epochs: int = 3) -> Dict[str, float]:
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

    wrapper.peft_model.set_adapter("shared")
    params = [p for p in wrapper.peft_model.parameters() if p.requires_grad] + list(wrapper.head.parameters())
    opt = torch.optim.AdamW(params, lr=3e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    tok = wrapper.tokenizer

    for _ in tqdm(range(epochs), desc="Shared Auditor Epochs", leave=True):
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
            logits = wrapper.forward_auditor_no_firewall(enc["input_ids"], enc["attention_mask"])
            loss = loss_fn(logits, by.to(logits.device))
            loss.backward()
            opt.step()

    tok.padding_side = "left"
    va_scores = score_pairs(wrapper, va_x)
    va_lens = [-len(x.split()) for x in va_x]
    return {
        "neural_auroc": compute_auroc(va_y, va_scores),
        "length_only_auroc": compute_auroc(va_y, va_lens),
    }


def train_generator_epoch(wrapper: SharedAdapterNoFirewallWrapper, buffer: List[Tuple[str, str]], lr: float = 2e-4):
    if not buffer:
        return
    wrapper.peft_model.set_adapter("shared")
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
def evaluate_vault(wrapper: SharedAdapterNoFirewallWrapper, vault: List[Dict[str, str]], max_new_tokens: int = 24) -> Dict[str, float]:
    wrapper.peft_model.set_adapter("shared")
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
    wrapper: SharedAdapterNoFirewallWrapper,
    arm: str,
    recalibrate: bool,
    seed: int,
    vault: List[Dict[str, str]],
    calib: List[Dict[str, str]],
    pool: List[Dict[str, str]],
    csv_path: str,
    ckpt_root: str,
    generations: int = 5,
    n_train: int = 25,
    max_new_tokens: int = 24,
    tau: float = 0.55,
):
    key_cols = ["arm", "seed", "generation"]
    ckpt_dir = os.path.join(ckpt_root, f"{arm}_s{seed}")
    meta_path = os.path.join(ckpt_dir, "meta.json")

    done_gens = set()
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        sub = df[(df["arm"] == arm) & (df["seed"] == seed)]
        done_gens = set(sub["generation"].astype(int).tolist())

    if len(done_gens) >= generations + 1:
        print(f"  [SKIP] {arm} | seed={seed} (already completed Gen 0..{generations})", flush=True)
        return

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    start_gen = 1
    if os.path.exists(meta_path) and done_gens:
        last_ckpt_gen = int(json.load(open(meta_path))["last_gen"])
        if last_ckpt_gen in done_gens and last_ckpt_gen < generations:
            wrapper.load_state(ckpt_dir)
            start_gen = last_ckpt_gen + 1
            print(f"  [RESUME] {arm} | seed={seed} from Gen {start_gen}/{generations}", flush=True)
        else:
            wrapper.reset_all()
    else:
        wrapper.reset_all()

    if 0 not in done_gens or (start_gen == 1 and 0 not in done_gens):
        cal0 = calibrate_shared_auditor(wrapper, calib, max_new_tokens=max_new_tokens, epochs=3)
        ev0 = evaluate_vault(wrapper, vault, max_new_tokens=max_new_tokens)
        row0 = {"arm": arm, "seed": seed, "generation": 0, **ev0, "pass_rate": 1.0, "cal_auroc": cal0["neural_auroc"]}
        upsert_csv(csv_path, row0, key_cols)
        wrapper.save_state(ckpt_dir)
        json.dump({"last_gen": 0}, open(meta_path, "w"))
        print(f"  [{arm} | seed={seed} | Gen 0] f1={ev0['f1']:.4f} ppl={ev0['vault_ppl']:.2f} len={ev0['mean_length']:.2f} cal_auroc={cal0['neural_auroc']:.4f}", flush=True)

    for gen in tqdm(range(start_gen, generations + 1), desc=f"{arm} s{seed}", leave=True):
        cal_auroc = float("nan")
        if recalibrate:
            cal_g = calibrate_shared_auditor(wrapper, calib, max_new_tokens=max_new_tokens, epochs=1)
            cal_auroc = cal_g["neural_auroc"]

        buf, attempts = [], 0
        pbar = tqdm(total=n_train, desc=f"Gen {gen} Buffer", leave=True)
        while len(buf) < n_train and attempts < n_train * 16:
            batch_qs = [random.choice(pool)["question"] for _ in range(16)]
            gens = generate_batch(wrapper, [format_qa_prompt(q) for q in batch_qs], max_new_tokens=max_new_tokens)
            scores = score_pairs(wrapper, [format_audit_pair(q, g) for q, g in zip(batch_qs, gens)])
            for q, gen_txt, sc in zip(batch_qs, gens, scores):
                attempts += 1
                if is_trivial_output(gen_txt):
                    continue
                if sc >= tau:
                    buf.append((q, gen_txt))
                    pbar.update(1)
                    if len(buf) >= n_train:
                        break
            pbar.set_postfix(att=attempts)
        pbar.close()

        pass_rate = round(len(buf) / max(attempts, 1), 4)
        train_generator_epoch(wrapper, buf)
        ev = evaluate_vault(wrapper, vault, max_new_tokens=max_new_tokens)
        row = {"arm": arm, "seed": seed, "generation": gen, **ev, "pass_rate": pass_rate, "cal_auroc": cal_auroc}
        upsert_csv(csv_path, row, key_cols)
        wrapper.save_state(ckpt_dir)
        json.dump({"last_gen": gen}, open(meta_path, "w"))
        print(f"  [{arm} | seed={seed} | Gen {gen}] f1={ev['f1']:.4f} ppl={ev['vault_ppl']:.2f} len={ev['mean_length']:.2f} pass={pass_rate:.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="/kaggle/working/results_no_firewall")
    parser.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
    args, _ = parser.parse_known_args()
    os.makedirs(args.output_dir, exist_ok=True)
    ckpt_root = os.path.join(args.output_dir, "checkpoints")
    os.makedirs(ckpt_root, exist_ok=True)

    squad_vault, squad_calib, squad_pool = load_squad_splits(seed=42, n_vault=300, n_calib=400, n_pool=400)
    csv_path = os.path.join(args.output_dir, "no_firewall_squad_results.csv")

    wrapper = SharedAdapterNoFirewallWrapper("Qwen/Qwen2.5-0.5B-Instruct")
    for arm, rec in [("No_Firewall_Frozen", False), ("No_Firewall_Recalibrated", True)]:
        for s in args.seeds:
            run_arm(wrapper, arm, rec, s, squad_vault, squad_calib, squad_pool, csv_path, ckpt_root)

    del wrapper
    gc.collect()
    torch.cuda.empty_cache()

    bundle_path = os.path.join(args.output_dir, "no_firewall_bundle.zip")
    with zipfile.ZipFile(bundle_path, "w", zipfile.ZIP_DEFLATED) as zf:
        if os.path.exists(csv_path):
            zf.write(csv_path, arcname="no_firewall_squad_results.csv")
    print(f"\n[DONE] Bundle saved to {bundle_path}", flush=True)


if __name__ == "__main__":
    main()
