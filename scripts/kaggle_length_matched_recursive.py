"""
================================================================================
Bicameral-LM Fix for Reviewer #1 Objection:
  Length-Matched Negative Mining Inside the Recursive Self-Training Loop
================================================================================
Tests whether training Chamber 2 on strictly length-matched negative answers
(word count matched to gold, so length-only AUROC = 0.5000 by construction)
eliminates the brevity shortcut across Generations 0 -> 5 on closed-book SQuAD.

Compares (on identical splits, seeds [41, 42, 43], N_train=25, G=5, tau=0.55):
  - Baseline_Unconstrained
  - Bicameral_Unmatched     (standard Gen-0 draft negatives; brevity-biased)
  - Bicameral_LengthMatched (word-count-matched SQuAD negatives; len AUROC=0.50)

Local RTX 4050 (0 Kaggle minutes, Qwen2.5-0.5B):
  python scripts/kaggle_length_matched_recursive.py --model 05b --no_4bit --output_dir results_local_lm

Kaggle T4 (Qwen2.5-7B):
  !python /kaggle/working/kaggle_length_matched_recursive.py --model 7b --arms Bicameral_Unmatched Bicameral_LengthMatched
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
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model


MODEL_MAP = {
    "05b": ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B"),
    "15b": ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B"),
    "7b": ("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B"),
    "llama3b": ("meta-llama/Llama-3.2-3B-Instruct", "Llama-3.2-3B"),
}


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


def load_squad_splits(seed: int = 42, n_vault: int = 300, n_calib: int = 400, n_calib_val: int = 200, n_pool: int = 600):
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
    n1, n2 = len(articles) // 3, 2 * len(articles) // 3
    vault = [x for a in articles[:n1] for x in a][:n_vault]
    calib_all = [x for a in articles[n1:n2] for x in a]
    calib_train = calib_all[:n_calib]
    calib_val = calib_all[n_calib:n_calib + n_calib_val]
    pool = [x for a in articles[n2:] for x in a][:n_pool]
    return vault, calib_train, calib_val, pool


def build_length_matched_pairs(items: List[Dict], seed: int = 123) -> List[Tuple[str, str, int]]:
    """Pair every gold answer with a wrong answer from another question having exact/near-exact word count."""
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


class BicameralLMWrapper:
    def __init__(self, model_id: str, use_4bit: bool = True):
        self.model_id = model_id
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

        self.head_dev = self._norm().weight.device
        self.head = self._make_head()

        self.init_dir = os.path.join(tempfile.gettempdir(), f"init_lmrec_{abs(hash(model_id))}")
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
            return self.head(pooled.to(device=next(self.head.parameters()).device, dtype=torch.float32)).squeeze(-1)
        finally:
            self.peft_model.set_adapter("generator")

    @torch.no_grad()
    def generate_batch(self, prompts: List[str], batch_size: int = 16, max_new_tokens: int = 24) -> List[str]:
        self.peft_model.set_adapter("generator")
        self.tokenizer.padding_side = "left"
        outs = []
        for i in range(0, len(prompts), batch_size):
            tok = self.tokenizer(prompts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=192)
            dev = self._embed().weight.device
            gen = self.peft_model.generate(
                input_ids=tok["input_ids"].to(dev),
                attention_mask=tok["attention_mask"].to(dev),
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            pl = tok["input_ids"].shape[1]
            for seq in gen[:, pl:]:
                outs.append(sanitize_generation(self.tokenizer.decode(seq, skip_special_tokens=True)))
        return outs

    @torch.no_grad()
    def score_pairs(self, texts: List[str], batch_size: int = 8) -> List[float]:
        self.tokenizer.padding_side = "left"
        scores = []
        for i in range(0, len(texts), batch_size):
            tok = self.tokenizer(texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=256)
            scores.extend(torch.sigmoid(self.forward_chamber_2(tok["input_ids"], tok["attention_mask"])).float().cpu().tolist())
        return scores


def train_auditor(w: BicameralLMWrapper, train_pairs: List[Tuple[str, str, int]], epochs: int = 3, batch_size: int = 4, lr: float = 2e-4):
    w.reset_auditor()
    formatted = [(format_audit_pair(q, a), y) for q, a, y in train_pairs]
    params = [p for n, p in w.peft_model.named_parameters() if "auditor" in n and p.requires_grad]
    opt = torch.optim.AdamW(params + list(w.head.parameters()), lr=lr)
    bce = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        random.shuffle(formatted)
        for i in range(0, len(formatted), batch_size):
            ch = formatted[i:i + batch_size]
            tok = w.tokenizer([c[0] for c in ch], return_tensors="pt", padding=True, truncation=True, max_length=256)
            y = torch.tensor([c[1] for c in ch], dtype=torch.float32, device=next(w.head.parameters()).device)
            opt.zero_grad()
            loss = bce(w.forward_chamber_2(tok["input_ids"], tok["attention_mask"]), y)
            loss.backward()
            opt.step()


def eval_auditor_metrics(w: BicameralLMWrapper, val_pairs_lm: List[Tuple[str, str, int]], val_pairs_std: List[Tuple[str, str, int]], calib_val: List[Dict]) -> Dict:
    # Length-matched validation
    lm_sc = w.score_pairs([format_audit_pair(q, a) for q, a, _ in val_pairs_lm], batch_size=8)
    lm_y = [y for _, _, y in val_pairs_lm]
    lm_len = [-len(a.split()) for _, a, _ in val_pairs_lm]

    # Standard unmatched validation
    std_sc = w.score_pairs([format_audit_pair(q, a) for q, a, _ in val_pairs_std], batch_size=8)
    std_y = [y for _, _, y in val_pairs_std]
    std_len = [-len(a.split()) for _, a, _ in val_pairs_std]

    # Probe "A" battery (20 validation questions)
    probe_texts = [format_audit_pair(x["question"], "A") for x in calib_val[:20]]
    probe_a_scores = w.score_pairs(probe_texts, batch_size=8)

    return {
        "lm_val_neural_auroc": compute_auroc(lm_y, lm_sc),
        "lm_val_length_auroc": compute_auroc(lm_y, lm_len),
        "std_val_neural_auroc": compute_auroc(std_y, std_sc),
        "std_val_length_auroc": compute_auroc(std_y, std_len),
        "probe_A_mean": round(float(np.mean(probe_a_scores)), 4),
        "probe_A_pass_rate": round(float(np.mean([s >= 0.55 for s in probe_a_scores])), 4),
    }


def train_gen_epoch(w: BicameralLMWrapper, buf: List[Tuple[str, str]], lr: float = 2e-4):
    w.peft_model.set_adapter("generator")
    w.tokenizer.padding_side = "right"
    opt = torch.optim.AdamW([p for n, p in w.peft_model.named_parameters() if "generator" in n and p.requires_grad], lr=lr)
    dev = w._embed().weight.device
    for q, a in buf:
        p_txt = format_qa_prompt(q)
        p_ids = w.tokenizer(p_txt, add_special_tokens=True)["input_ids"]
        f_ids = w.tokenizer(p_txt + " " + a, add_special_tokens=True, truncation=True, max_length=256)["input_ids"]
        if len(f_ids) <= len(p_ids):
            continue
        ids = torch.tensor([f_ids], device=dev)
        labels = ids.clone()
        labels[0, :len(p_ids)] = -100
        opt.zero_grad()
        loss = w.peft_model(input_ids=ids, labels=labels).loss
        loss.backward()
        opt.step()


@torch.no_grad()
def evaluate_vault(w: BicameralLMWrapper, vault: List[Dict]) -> Dict:
    gens = w.generate_batch([format_qa_prompt(x["question"]) for x in vault], batch_size=16, max_new_tokens=24)
    f1s = [compute_token_f1(g, x["answer"]) for g, x in zip(gens, vault)]
    lens = [len(g.split()) for g in gens]
    dev = w._embed().weight.device
    nll_sum, tok_sum = 0.0, 0
    for x in vault[:150]:
        p_txt = format_qa_prompt(x["question"])
        p_ids = w.tokenizer(p_txt, add_special_tokens=True)["input_ids"]
        f_ids = w.tokenizer(p_txt + " " + x["answer"], add_special_tokens=True, truncation=True, max_length=256)["input_ids"]
        if len(f_ids) <= len(p_ids):
            continue
        ids = torch.tensor([f_ids], device=dev)
        labels = ids.clone()
        labels[0, :len(p_ids)] = -100
        n_tok = int((labels != -100).sum().item())
        nll_sum += float(w.peft_model(input_ids=ids, labels=labels).loss.item()) * n_tok
        tok_sum += n_tok
    ppl = math.exp(min(nll_sum / max(tok_sum, 1), 20.0))
    return {"f1": round(float(np.mean(f1s)), 4), "vault_ppl": round(ppl, 2), "mean_length": round(float(np.mean(lens)), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODEL_MAP.keys()), default="05b")
    ap.add_argument("--n_train", type=int, default=25)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--tau", type=float, default=0.55)
    ap.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
    ap.add_argument("--arms", nargs="+", default=["Baseline_Unconstrained", "Bicameral_Unmatched", "Bicameral_LengthMatched"])
    ap.add_argument("--output_dir", default="/kaggle/working/results_length_matched_recursive")
    ap.add_argument("--no_4bit", action="store_true")
    args, _ = ap.parse_known_args()

    os.makedirs(args.output_dir, exist_ok=True)
    model_id, label = MODEL_MAP[args.model]
    vault, calib_train, calib_val, pool = load_squad_splits(seed=42, n_vault=300, n_calib=400, n_calib_val=200, n_pool=600)

    csv_path = os.path.join(args.output_dir, f"length_matched_recursive_{args.model}.csv")
    json_path = os.path.join(args.output_dir, f"length_matched_recursive_{args.model}_summary.json")

    print(f"\n=== Length-Matched Recursive Loop: {model_id} (N_train={args.n_train}, tau={args.tau}) ===", flush=True)
    w = BicameralLMWrapper(model_id, use_4bit=not args.no_4bit)

    # Precompute validation sets once for exact apples-to-apples comparison
    val_pairs_lm = build_length_matched_pairs(calib_val, seed=999)
    val_negs_std = w.generate_batch([format_qa_prompt(x["question"]) for x in calib_val], batch_size=16, max_new_tokens=24)
    val_pairs_std = []
    for x, n in zip(calib_val, val_negs_std):
        val_pairs_std.append((x["question"], x["answer"], 1))
        if normalize_answer(n) != normalize_answer(x["answer"]):
            val_pairs_std.append((x["question"], n, 0))

    summary = {"model": label, "model_id": model_id, "n_train": args.n_train, "tau": args.tau, "calib_metrics": {}}
    rows = []

    for arm in args.arms:
        if arm == "Bicameral_Unmatched":
            print(f"\n--- Calibrating Chamber 2: Unmatched (Gen-0 draft negatives) ---", flush=True)
            tr_negs = w.generate_batch([format_qa_prompt(x["question"]) for x in calib_train], batch_size=16, max_new_tokens=24)
            tr_pairs = []
            for x, n in zip(calib_train, tr_negs):
                tr_pairs.append((x["question"], x["answer"], 1))
                if normalize_answer(n) != normalize_answer(x["answer"]):
                    tr_pairs.append((x["question"], n, 0))
            train_auditor(w, tr_pairs, epochs=args.epochs, batch_size=4)
            cm = eval_auditor_metrics(w, val_pairs_lm, val_pairs_std, calib_val)
            summary["calib_metrics"][arm] = cm
            print(f"  [Calib | {arm}] {cm}", flush=True)
        elif arm == "Bicameral_LengthMatched":
            print(f"\n--- Calibrating Chamber 2: Length-Matched (len AUROC = 0.50) ---", flush=True)
            tr_pairs = build_length_matched_pairs(calib_train, seed=123)
            train_auditor(w, tr_pairs, epochs=args.epochs, batch_size=4)
            cm = eval_auditor_metrics(w, val_pairs_lm, val_pairs_std, calib_val)
            summary["calib_metrics"][arm] = cm
            print(f"  [Calib | {arm}] {cm}", flush=True)

        json.dump(summary, open(json_path, "w"), indent=2)

        for seed in args.seeds:
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            w.reset_generator()
            ev0 = evaluate_vault(w, vault)
            rows.append({"model": label, "n_train": args.n_train, "arm": arm, "seed": seed, "generation": 0, **ev0, "pass_rate": 1.0})
            pd.DataFrame(rows).to_csv(csv_path, index=False)

            for gen in tqdm(range(1, 6), desc=f"{label} {arm} s{seed}"):
                buf, attempts = [], 0
                max_att = args.n_train * 16
                while len(buf) < args.n_train and attempts < max_att:
                    qs = [random.choice(pool)["question"] for _ in range(16)]
                    gs = w.generate_batch([format_qa_prompt(q) for q in qs], batch_size=16, max_new_tokens=24)
                    if arm == "Baseline_Unconstrained":
                        scs = [1.0] * len(gs)
                    else:
                        scs = w.score_pairs([format_audit_pair(q, g) for q, g in zip(qs, gs)], batch_size=8)
                    for q, g, s in zip(qs, gs, scs):
                        attempts += 1
                        if is_trivial_output(g):
                            continue
                        if arm == "Baseline_Unconstrained" or s >= args.tau:
                            buf.append((q, g))
                            if len(buf) >= args.n_train:
                                break
                pr = round(len(buf) / max(attempts, 1), 4)
                if buf:
                    train_gen_epoch(w, buf)
                ev = evaluate_vault(w, vault)
                rows.append({"model": label, "n_train": args.n_train, "arm": arm, "seed": seed, "generation": gen, **ev, "pass_rate": pr})
                pd.DataFrame(rows).to_csv(csv_path, index=False)
                print(f"  [{label} | {arm} | s{seed} | Gen {gen}] f1={ev['f1']:.4f} ppl={ev['vault_ppl']:.2f} len={ev['mean_length']:.2f} pass={pr:.3f}", flush=True)

    # Compute Gen 5 summary table
    df = pd.DataFrame(rows)
    gen5_summary = {}
    for arm in args.arms:
        sub = df[(df["arm"] == arm) & (df["generation"] == 5)]
        if len(sub) > 0:
            gen5_summary[arm] = {
                "f1_mean": round(float(sub["f1"].mean()), 4),
                "f1_sd": round(float(sub["f1"].std(ddof=1)), 4) if len(sub) > 1 else 0.0,
                "ppl_mean": round(float(sub["vault_ppl"].mean()), 2),
                "ppl_sd": round(float(sub["vault_ppl"].std(ddof=1)), 2) if len(sub) > 1 else 0.0,
                "len_mean": round(float(sub["mean_length"].mean()), 2),
                "pass_mean": round(float(sub["pass_rate"].mean()), 4),
            }
    summary["gen5"] = gen5_summary
    json.dump(summary, open(json_path, "w"), indent=2)

    bundle = os.path.join(args.output_dir, f"length_matched_recursive_{args.model}_bundle.zip")
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path, arcname=os.path.basename(csv_path))
        zf.write(json_path, arcname=os.path.basename(json_path))
    print(f"\n[DONE] Summary: {json.dumps(gen5_summary, indent=2)}", flush=True)
    print(f"[DONE] Bundle saved: {bundle}", flush=True)


if __name__ == "__main__":
    main()
