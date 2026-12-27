"""
================================================================================
Bicameral-LM Fast High-ROI Ablation Bundle (Account A, ~55-65 min on T4 x2)
================================================================================
Loads Qwen/Qwen2.5-7B-Instruct ONCE (4-bit NF4) and runs the two highest-ROI
ablations for our headline 7B SQuAD Gold_Plus_Bicameral result:

  Stage 1 (~22-25 min): Length-Matched Gold_Plus_Bicameral (tau=0.65)
    - Uses strictly word-count-matched wrong answers (len AUROC ~ 0.5000 by
      construction) to calibrate Chamber 2, proving whether the +33.8% F1 /
      -23.9% PPL lift over Gold_Mix_50_Unfiltered is semantic, not brevity bias.
    - N_train=25 (12 gold + 13 filtered synthetic), G=5, seeds [41, 42, 43].

  Stage 2 (~35-40 min): Human-Data Ratio Sweep + Bicameral (tau=0.55)
    - Gold10_Plus_Bicameral :  3 gold (~12%) + 22 Chamber-2-filtered synthetic
    - Gold25_Plus_Bicameral :  6 gold (~24%) + 19 Chamber-2-filtered synthetic
    - Pairs directly with the completed Gold50 runs (12 gold + 13 synthetic).
    - N_train=25, G=5, seeds [41, 42, 43].

Both stages share strict volume equalization (buf_size=25, no duplicate/overlap
prompts, top-scored fallback if pass rate is low with exact n_admitted / n_fallback
logging), seeded calibration with saved auditor checkpoints, and mid-run zipping.

Usage on Kaggle (T4 x2):
  !python /kaggle/working/exp_gold_bicam_ablations_A.py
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
            raise RuntimeError(
                f"bitsandbytes {_ver} < 0.46.1. Run `!pip install -q -U bitsandbytes>=0.46.1`."
            )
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
# Utilities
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


def compute_auroc(labels: List[int], scores: List[float]) -> float:
    y = np.asarray(labels, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    pos_rank_sum = ranks[y == 1].sum()
    return round(float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)), 4)


def sanitize(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"</?think>", "", text)
    for m in ["\nQuestion:", "\nUser:", "<|im_end|>", "<|endoftext|>"]:
        if m in text:
            text = text.split(m)[0]
    return text.strip()


def is_trivial(text: str) -> bool:
    c = text.strip().lower()
    return not c or c in {"none", "null", "n/a", "na", "unknown"}


def fmt_squad(q: str) -> str:
    return f"Question: {q}\nAnswer:"


def fmt_audit(q: str, a: str) -> str:
    return f"Question: {q}\nProposed Answer: {a}"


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
            for p in art["paragraphs"]
            for qa in p["qas"]
            if qa["answers"]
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
    """Pair every gold answer with a wrong answer having exact/near-exact word count."""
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
        pairs.append((q, gold, 1))
        pairs.append((q, rng.choice(cands), 0))
    return pairs


def _collate_masked(tokenizer, pairs: List[Tuple[str, str]], max_len: int = 256):
    seqs, labs = [], []
    for x, y in pairs:
        p = fmt_squad(x)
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
    def __init__(self, pool: List[Dict], excluded_questions: set):
        self.base = [x for x in pool if x["question"] not in excluded_questions] or list(pool)
        self.queue: List[Dict] = []
        self._refill()

    def _refill(self):
        chunk = list(self.base)
        random.shuffle(chunk)
        self.queue.extend(chunk)

    def take(self, n: int) -> List[Dict]:
        while len(self.queue) < n:
            self._refill()
        out = self.queue[:n]
        self.queue = self.queue[n:]
        return out


# ------------------------------------------------------------------------------
# Model Wrapper
# ------------------------------------------------------------------------------
class Bicameral7B:
    def __init__(self, model_id: str = "Qwen/Qwen2.5-7B-Instruct", use_4bit: bool = True):
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        if use_4bit and torch.cuda.is_available():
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
            LoraConfig(
                r=8,
                lora_alpha=16,
                target_modules=["q_proj", "v_proj"],
                lora_dropout=0.05,
                layers_to_transform=list(range(self.split_idx, self.num_layers)),
                task_type="CAUSAL_LM",
            ),
        )
        self.peft_model.set_adapter("generator")
        self.head_dev = self._norm().weight.device
        self.head = nn.Sequential(
            nn.Linear(self.hidden_size, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        ).to(device=self.head_dev, dtype=torch.float32)
        self.init_dir = os.path.join(tempfile.gettempdir(), f"init_gab_{os.getpid()}")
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

    def save_auditor(self, ckpt_dir: str):
        os.makedirs(ckpt_dir, exist_ok=True)
        self.peft_model.save_pretrained(ckpt_dir, selected_adapters=["auditor"])
        torch.save({k: v.detach().cpu() for k, v in self.head.state_dict().items()}, os.path.join(ckpt_dir, "head.pt"))

    def load_auditor(self, ckpt_dir: str) -> bool:
        aud_p, head_p = os.path.join(ckpt_dir, "auditor"), os.path.join(ckpt_dir, "head.pt")
        if os.path.isdir(aud_p) and os.path.isfile(head_p):
            self.peft_model.load_adapter(aud_p, adapter_name="auditor", is_trainable=False)
            self.head.load_state_dict(torch.load(head_p, map_location=self.head_dev, weights_only=True))
            self.peft_model.set_adapter("generator")
            return True
        return False

    def _layers(self): return self.peft_model.base_model.model.model.layers
    def _embed(self): return self.peft_model.base_model.model.model.embed_tokens
    def _norm(self): return self.peft_model.base_model.model.model.norm
    def _rotary(self): return getattr(self.peft_model.base_model.model.model, "rotary_emb", None)

    @staticmethod
    def _move_pe(pe, dev):
        if pe is None: return None
        return tuple(t.to(dev) for t in pe) if isinstance(pe, tuple) else pe.to(dev)

    def forward_c2(self, input_ids, attention_mask):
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
                input_ids=tok["input_ids"].to(dev),
                attention_mask=tok["attention_mask"].to(dev),
                max_new_tokens=max_new,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=self.tokenizer.pad_token_id,
                use_cache=True,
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
        self.tokenizer.padding_side = "left"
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
        shuf = list(buf)
        random.shuffle(shuf)
        for i in range(0, len(shuf), bs):
            b = _collate_masked(self.tokenizer, shuf[i:i + bs], max_len=max_len)
            if b is None:
                continue
            ids, attn, lab = b
            opt.zero_grad(set_to_none=True)
            self.peft_model(input_ids=ids.to(dev), attention_mask=attn.to(dev), labels=lab.to(dev)).loss.backward()
            opt.step()

    @torch.inference_mode()
    def eval_squad(self, vault, bs=24):
        gens = self.gen_batch([fmt_squad(x["question"]) for x in vault], bs=bs, max_new=24, max_p=192)
        lens = [len(g.split()) for g in gens]
        f1 = float(np.mean([compute_token_f1(g, x["answer"]) for g, x in zip(gens, vault)]))
        sub = [(x["question"], x["answer"]) for x in vault[:150]]
        dev = self._embed().weight.device
        nll, toks = 0.0, 0
        for i in range(0, len(sub), 8):
            b = _collate_masked(self.tokenizer, sub[i:i + 8], max_len=256)
            if b is None:
                continue
            ids, attn, lab = b
            nt = int((lab != -100).sum().item())
            if nt == 0:
                continue
            nll += float(self.peft_model(input_ids=ids.to(dev), attention_mask=attn.to(dev), labels=lab.to(dev)).loss.item()) * nt
            toks += nt
        return {
            "f1": round(f1, 4),
            "vault_ppl": round(math.exp(min(nll / max(toks, 1), 20.0)), 2),
            "mean_length": round(float(np.mean(lens)), 2),
        }


# ------------------------------------------------------------------------------
# Calibration helpers
# ------------------------------------------------------------------------------
def calibrate_auditor(w: Bicameral7B, calib: List[Dict], mode: str, tau: float, calib_json_p: str, ckpt_dir: str, calib_seed: int = 42):
    if os.path.exists(calib_json_p) and w.load_auditor(ckpt_dir):
        diag = json.load(open(calib_json_p, "r", encoding="utf-8"))
        print(f"  [Calib:{mode}] Resumed: {diag}", flush=True)
        return diag

    random.seed(calib_seed)
    np.random.seed(calib_seed)
    torch.manual_seed(calib_seed)
    w.reset_gen()
    t0 = time.time()

    calib_split = list(calib)
    random.Random(calib_seed).shuffle(calib_split)
    n_val = max(30, len(calib_split) // 5)
    calib_val, calib_tr = calib_split[:n_val], calib_split[n_val:]

    # Build train pairs
    if mode == "length_matched":
        lm_tr = build_length_matched_pairs(calib_tr, seed=calib_seed + 100)
        tr_pairs = [(fmt_audit(q, a), y) for q, a, y in lm_tr]
    else:
        tr_negs = w.gen_batch([fmt_squad(x["question"]) for x in calib_tr], bs=24, max_new=24)
        tr_pairs = [(fmt_audit(x["question"], x["answer"]), 1) for x in calib_tr] + [
            (fmt_audit(x["question"], n), 0)
            for x, n in zip(calib_tr, tr_negs)
            if not is_trivial(n) and normalize_answer(n) != normalize_answer(x["answer"])
        ]

    w.calib(tr_pairs, epochs=3, bs=16, max_len=256)

    # Evaluate on both length-matched val and standard draft val + single-token "A" probe
    lm_val = build_length_matched_pairs(calib_val, seed=calib_seed + 200)
    lm_sc = w.score_batch([fmt_audit(q, a) for q, a, _ in lm_val], bs=16)
    lm_y = [y for _, _, y in lm_val]
    lm_len = [-len(a.split()) for _, a, _ in lm_val]

    std_negs = w.gen_batch([fmt_squad(x["question"]) for x in calib_val], bs=24, max_new=24)
    std_pairs = [(x["question"], x["answer"], 1) for x in calib_val] + [
        (x["question"], n, 0)
        for x, n in zip(calib_val, std_negs)
        if not is_trivial(n) and normalize_answer(n) != normalize_answer(x["answer"])
    ]
    std_sc = w.score_batch([fmt_audit(q, a) for q, a, _ in std_pairs], bs=16)
    std_y = [y for _, _, y in std_pairs]

    probe_qs = [x["question"] for x in calib_val[:20]]
    probe_sc = w.score_batch([fmt_audit(q, "A") for q in probe_qs], bs=16)

    diag = {
        "mode": mode,
        "tau": tau,
        "n_tr_pairs": len(tr_pairs),
        "lm_val_neural_auroc": compute_auroc(lm_y, lm_sc),
        "lm_val_length_auroc": compute_auroc(lm_y, lm_len),
        "std_val_neural_auroc": compute_auroc(std_y, std_sc),
        "probe_A_mean": round(float(np.mean(probe_sc)), 4),
        "probe_A_pass_rate": round(float(np.mean([s >= tau for s in probe_sc])), 4),
        "calib_sec": round(time.time() - t0, 1),
    }
    w.save_auditor(ckpt_dir)
    json.dump(diag, open(calib_json_p, "w", encoding="utf-8"), indent=2)
    print(f"  [Calib:{mode}] {diag}", flush=True)
    return diag


# ------------------------------------------------------------------------------
# Arm runner
# ------------------------------------------------------------------------------
def run_arm(
    w: Bicameral7B,
    vault: List[Dict],
    pool: List[Dict],
    csv_p: str,
    arm: str,
    n_gold: int,
    n_syn: int,
    tau: float,
    seeds: List[int],
    n_gens: int = 5,
    max_attempts: int = 208,
):
    rows = pd.read_csv(csv_p).to_dict("records") if os.path.exists(csv_p) else []
    done = {(r["arm"], int(r["seed"]), int(r["generation"])) for r in rows}

    for seed in seeds:
        if all((arm, seed, g) in done for g in range(n_gens + 1)):
            continue
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        w.reset_gen()
        if (arm, seed, 0) not in done:
            t0 = time.time()
            ev0 = w.eval_squad(vault)
            rows.append({
                "arm": arm, "seed": seed, "generation": 0, **ev0,
                "syn_pass_rate": 1.0, "n_gold": 0, "n_admitted": 0, "n_fallback": 0,
                "buf_size": 0, "syn_mean_len": 0.0, "tau": tau,
                "elapsed_sec": round(time.time() - t0, 1),
            })
            pd.DataFrame(rows).to_csv(csv_p, index=False)

        for gen in tqdm(range(1, n_gens + 1), desc=f"{arm} s{seed}"):
            if (arm, seed, gen) in done:
                continue
            t0 = time.time()
            gold_items = random.sample(pool, n_gold)
            gold_qs = {x["question"] for x in gold_items}
            gold_buf = [(x["question"], x["answer"]) for x in gold_items]
            stream = CandidateStream(pool, excluded_questions=gold_qs)

            filt: List[Tuple[str, str]] = []
            rejected_scored: List[Tuple[float, str, str]] = []
            att = 0
            while len(filt) < n_syn and att < max_attempts:
                batch_n = min(24, max_attempts - att)
                its = stream.take(batch_n)
                gs = w.gen_batch([fmt_squad(x["question"]) for x in its], bs=24, max_new=24)
                scs = w.score_batch([fmt_audit(x["question"], g) for x, g in zip(its, gs)], bs=16)
                for x, g, sc in zip(its, gs, scs):
                    att += 1
                    if is_trivial(g):
                        continue
                    if sc >= tau:
                        filt.append((x["question"], g))
                        if len(filt) >= n_syn:
                            break
                    else:
                        rejected_scored.append((sc, x["question"], g))

            n_admitted = len(filt)
            pr = round(n_admitted / max(att, 1), 4)
            n_fallback = 0
            if len(filt) < n_syn and rejected_scored:
                rejected_scored.sort(key=lambda t: t[0], reverse=True)
                need = n_syn - len(filt)
                for _, q_fb, g_fb in rejected_scored[:need]:
                    filt.append((q_fb, g_fb))
                    n_fallback += 1
                print(
                    f"  [WARN] {arm} s{seed} g{gen}: admitted {n_admitted}/{n_syn} "
                    f"(pass={pr:.3f}); filled {n_fallback} via top-scored fallback.",
                    flush=True,
                )

            buf = gold_buf + filt
            syn_mean_len = round(float(np.mean([len(g.split()) for _, g in filt])), 2) if filt else 0.0
            w.train_epoch(buf, bs=8, max_len=256)
            ev = w.eval_squad(vault)
            row = {
                "arm": arm, "seed": seed, "generation": gen, **ev,
                "syn_pass_rate": pr, "n_gold": len(gold_buf),
                "n_admitted": n_admitted, "n_fallback": n_fallback,
                "buf_size": len(buf), "syn_mean_len": syn_mean_len, "tau": tau,
                "elapsed_sec": round(time.time() - t0, 1),
            }
            rows.append(row)
            pd.DataFrame(rows).to_csv(csv_p, index=False)
            print(
                f"  [{arm} | s{seed} | Gen {gen}] {ev} pass={pr:.3f} "
                f"buf={len(buf)} (adm={n_admitted}, fb={n_fallback}) t={row['elapsed_sec']}s",
                flush=True,
            )


def write_bundle(out_dir: str, files: List[str]):
    bundle = os.path.join(out_dir, "gold_bicam_ablations_A_bundle.zip")
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(set(files)):
            if os.path.exists(p):
                zf.write(p, arcname=os.path.basename(p))
    print(f"[BUNDLE] Updated {bundle} ({len(set(files))} files)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", choices=["lm_gold", "ratio_sweep"], default=["lm_gold", "ratio_sweep"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
    ap.add_argument("--gens", type=int, default=5)
    ap.add_argument("--output_dir", default="/kaggle/working/results_gold_bicam_abl_A")
    ap.add_argument("--no_4bit", action="store_true")
    args, _ = ap.parse_known_args()

    os.makedirs(args.output_dir, exist_ok=True)
    vault, calib, pool = load_squad(seed=42)
    w = Bicameral7B("Qwen/Qwen2.5-7B-Instruct", use_4bit=not args.no_4bit)
    produced: List[str] = []

    try:
        # Stage 1: Length-Matched Gold_Plus_Bicameral (tau=0.65)
        if "lm_gold" in args.stages:
            print("\n================ STAGE 1: Length-Matched Gold_Plus_Bicameral (7B, tau=0.65) ================", flush=True)
            c_json = os.path.join(args.output_dir, "gold_lm_7b_squad_calib.json")
            csv_p = os.path.join(args.output_dir, "gold_lm_7b_squad.csv")
            calibrate_auditor(w, calib, "length_matched", 0.65, c_json, os.path.join(args.output_dir, "ckpt_lm"))
            run_arm(w, vault, pool, csv_p, "Gold50_Plus_Bicameral_LM_tau065", n_gold=12, n_syn=13, tau=0.65, seeds=args.seeds, n_gens=args.gens)
            produced.extend([csv_p, c_json])
            write_bundle(args.output_dir, produced)

        # Stage 2: Human-Data Ratio Sweep + Bicameral (10% & 25%, tau=0.55)
        if "ratio_sweep" in args.stages:
            print("\n================ STAGE 2: Gold Ratio Sweep + Bicameral (7B, 10% & 25%, tau=0.55) ================", flush=True)
            c_json = os.path.join(args.output_dir, "gold_ratio_7b_squad_calib.json")
            csv_p = os.path.join(args.output_dir, "gold_ratio_7b_squad.csv")
            calibrate_auditor(w, calib, "standard", 0.55, c_json, os.path.join(args.output_dir, "ckpt_std"))
            run_arm(w, vault, pool, csv_p, "Gold10_Plus_Bicameral", n_gold=3, n_syn=22, tau=0.55, seeds=args.seeds, n_gens=args.gens)
            run_arm(w, vault, pool, csv_p, "Gold25_Plus_Bicameral", n_gold=6, n_syn=19, tau=0.55, seeds=args.seeds, n_gens=args.gens)
            produced.extend([csv_p, c_json])
            write_bundle(args.output_dir, produced)
    finally:
        w.cleanup()

    print("\n[ALL DONE]", flush=True)


if __name__ == "__main__":
    main()
