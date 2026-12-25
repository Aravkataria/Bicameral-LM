"""
================================================================================
Bicameral-LM Tier 2 #5: Modern-Harness L_split Depth-Split Sweep (0.5B)
================================================================================
Evaluates split depths L/4 (6), L/2 (12), and 3L/4 (18) on Qwen2.5-0.5B (24
layers) using the exact same SQuAD Vault harness, 3 seeds [41, 42, 43],
N_train=25, G=5, tau=0.55.

Local RTX 4050 (0 Kaggle min):
  python scripts/exp_lsplit_sweep.py --no_4bit --output_dir results_local_lsplit
================================================================================
"""

import os
import re
import sys
import json
import math
import string
import random
import zipfile
import argparse
import tempfile
import urllib.request
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm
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


def sanitize(text: str) -> str:
    for m in ["\nQuestion:", "\nUser:", "<|im_end|>", "<|endoftext|>"]:
        if m in text:
            text = text.split(m)[0]
    return text.strip()


def is_trivial(text: str) -> bool:
    c = text.strip().lower()
    return not c or c in {"none", "null", "n/a", "na", "unknown"}


def fmt_qa(q: str) -> str:
    return f"Question: {q}\nAnswer:"


def fmt_audit(q: str, a: str) -> str:
    return f"Question: {q}\nProposed Answer: {a}"


def load_squad_splits(seed: int = 42, n_vault: int = 300, n_calib: int = 300, n_pool: int = 600):
    url = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
    local_p = os.path.join(tempfile.gettempdir(), "squad_dev_v1.1.json")
    if not os.path.exists(local_p):
        urllib.request.urlretrieve(url, local_p)
    raw = json.load(open(local_p, "r", encoding="utf-8"))
    arts = []
    for art in raw["data"]:
        qas = [{"question": qa["question"].strip(), "answer": qa["answers"][0]["text"].strip()}
               for p in art["paragraphs"] for qa in p["qas"] if qa["answers"]]
        if qas:
            arts.append(qas)
    random.Random(seed).shuffle(arts)
    n1, n2 = len(arts) // 3, 2 * len(arts) // 3
    return (
        [x for a in arts[:n1] for x in a][:n_vault],
        [x for a in arts[n1:n2] for x in a][:n_calib],
        [x for a in arts[n2:] for x in a][:n_pool],
    )


def _collate_masked(tokenizer, pairs: List[Tuple[str, str]], max_len: int = 256):
    seqs, labs = [], []
    for q, a in pairs:
        p = fmt_qa(q)
        p_ids = tokenizer(p, add_special_tokens=True)["input_ids"]
        f_ids = tokenizer(p + " " + a, add_special_tokens=True, truncation=True, max_length=max_len)["input_ids"]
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


class SplitWrapper:
    def __init__(self, model_id: str, split_idx: int, use_4bit: bool):
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        if use_4bit:
            bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
            base = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto")
        else:
            dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
            base = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map="auto")

        self.num_layers = int(base.config.num_hidden_layers)
        self.split_idx = split_idx
        self.hidden_size = int(base.config.hidden_size)

        gen_lora = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.05, task_type="CAUSAL_LM")
        self.peft_model = get_peft_model(base, gen_lora, adapter_name="generator")
        aud_lora = LoraConfig(
            r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.05,
            layers_to_transform=list(range(self.split_idx, self.num_layers)), task_type="CAUSAL_LM",
        )
        self.peft_model.add_adapter("auditor", aud_lora)
        self.peft_model.set_adapter("generator")

        self.head_dev = self._norm().weight.device
        self.head = nn.Sequential(
            nn.Linear(self.hidden_size, 256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1),
        ).to(device=self.head_dev, dtype=torch.float32)

        self.init_dir = os.path.join(tempfile.gettempdir(), f"init_ls_{split_idx}_{abs(hash(model_id))}")
        self.peft_model.save_pretrained(self.init_dir, selected_adapters=["generator", "auditor"])

    def reset_generator(self):
        self.peft_model.load_adapter(os.path.join(self.init_dir, "generator"), adapter_name="generator", is_trainable=True)
        self.peft_model.set_adapter("generator")

    def _layers(self): return self.peft_model.base_model.model.model.layers
    def _embed(self): return self.peft_model.base_model.model.model.embed_tokens
    def _norm(self): return self.peft_model.base_model.model.model.norm
    def _rotary(self): return getattr(self.peft_model.base_model.model.model, "rotary_emb", None)

    @staticmethod
    def _move_pe(pe, dev):
        if pe is None: return None
        return tuple(t.to(dev) for t in pe) if isinstance(pe, tuple) else pe.to(dev)

    def forward_chamber_2(self, input_ids, attention_mask):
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
    def generate_batch(self, prompts, batch_size=16, max_new_tokens=24):
        self.peft_model.set_adapter("generator")
        self.tokenizer.padding_side = "left"
        dev = self._embed().weight.device
        outs = []
        for i in range(0, len(prompts), batch_size):
            tok = self.tokenizer(prompts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=192)
            gen = self.peft_model.generate(
                input_ids=tok["input_ids"].to(dev), attention_mask=tok["attention_mask"].to(dev),
                max_new_tokens=max_new_tokens, do_sample=True, temperature=0.7, top_p=0.9,
                pad_token_id=self.tokenizer.pad_token_id, use_cache=True,
            )
            pl = tok["input_ids"].shape[1]
            outs.extend(sanitize(self.tokenizer.decode(seq, skip_special_tokens=True)) for seq in gen[:, pl:])
        return outs

    @torch.inference_mode()
    def score_pairs(self, texts, batch_size=16):
        self.tokenizer.padding_side = "left"
        sc = []
        for i in range(0, len(texts), batch_size):
            tok = self.tokenizer(texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=256)
            sc.extend(torch.sigmoid(self.forward_chamber_2(tok["input_ids"], tok["attention_mask"])).float().cpu().tolist())
        return sc


def calibrate(w: SplitWrapper, calib: List[Dict], epochs: int = 3, batch_size: int = 16):
    negs = w.generate_batch([fmt_qa(x["question"]) for x in calib], batch_size=16)
    pairs = []
    for x, n in zip(calib, negs):
        pairs.append((fmt_audit(x["question"], x["answer"]), 1))
        if normalize_answer(n) != normalize_answer(x["answer"]):
            pairs.append((fmt_audit(x["question"], n), 0))
    params = [p for n, p in w.peft_model.named_parameters() if "auditor" in n and p.requires_grad]
    opt = torch.optim.AdamW(params + list(w.head.parameters()), lr=2e-4)
    bce = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        random.shuffle(pairs)
        for i in range(0, len(pairs), batch_size):
            ch = pairs[i:i + batch_size]
            tok = w.tokenizer([c[0] for c in ch], return_tensors="pt", padding=True, truncation=True, max_length=256)
            y = torch.tensor([c[1] for c in ch], dtype=torch.float32, device=w.head_dev)
            opt.zero_grad(set_to_none=True)
            loss = bce(w.forward_chamber_2(tok["input_ids"], tok["attention_mask"]), y)
            loss.backward()
            opt.step()


def train_gen_epoch(w: SplitWrapper, buf, batch_size=8, lr=2e-4):
    w.peft_model.set_adapter("generator")
    opt = torch.optim.AdamW([p for n, p in w.peft_model.named_parameters() if "generator" in n and p.requires_grad], lr=lr)
    dev = w._embed().weight.device
    shuf = list(buf); random.shuffle(shuf)
    for i in range(0, len(shuf), batch_size):
        b = _collate_masked(w.tokenizer, shuf[i:i + batch_size])
        if b is None:
            continue
        ids, attn, lab = b
        opt.zero_grad(set_to_none=True)
        w.peft_model(input_ids=ids.to(dev), attention_mask=attn.to(dev), labels=lab.to(dev)).loss.backward()
        opt.step()


@torch.inference_mode()
def evaluate_vault(w: SplitWrapper, vault):
    gens = w.generate_batch([fmt_qa(x["question"]) for x in vault], batch_size=16)
    f1s = [compute_token_f1(g, x["answer"]) for g, x in zip(gens, vault)]
    lens = [len(g.split()) for g in gens]
    dev = w._embed().weight.device
    nll, toks = 0.0, 0
    sub = [(x["question"], x["answer"]) for x in vault[:150]]
    for i in range(0, len(sub), 16):
        b = _collate_masked(w.tokenizer, sub[i:i + 16])
        if b is None:
            continue
        ids, attn, lab = b
        nt = int((lab != -100).sum().item())
        if nt == 0:
            continue
        nll += float(w.peft_model(input_ids=ids.to(dev), attention_mask=attn.to(dev), labels=lab.to(dev)).loss.item()) * nt
        toks += nt
    return {"f1": round(float(np.mean(f1s)), 4), "vault_ppl": round(math.exp(min(nll / max(toks, 1), 20.0)), 2), "mean_length": round(float(np.mean(lens)), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--splits", nargs="+", type=int, default=[6, 12, 18])
    ap.add_argument("--n_train", type=int, default=25)
    ap.add_argument("--tau", type=float, default=0.55)
    ap.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
    ap.add_argument("--output_dir", default="results_local_lsplit")
    ap.add_argument("--no_4bit", action="store_true")
    args, _ = ap.parse_known_args()
    os.makedirs(args.output_dir, exist_ok=True)

    vault, calib, pool = load_squad_splits(seed=42, n_vault=300, n_calib=300, n_pool=600)
    csv_path = os.path.join(args.output_dir, "lsplit_sweep_05b.csv")
    rows = []

    for split_idx in args.splits:
        print(f"\n=== L_split = {split_idx} ({args.model_id}) ===", flush=True)
        w = SplitWrapper(args.model_id, split_idx=split_idx, use_4bit=not args.no_4bit)
        calibrate(w, calib, epochs=3, batch_size=16)
        for seed in args.seeds:
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            w.reset_generator()
            ev0 = evaluate_vault(w, vault)
            rows.append({"split_idx": split_idx, "split_ratio": f"{split_idx}/{w.num_layers}", "seed": seed, "generation": 0, **ev0, "pass_rate": 1.0})
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            for gen in tqdm(range(1, 6), desc=f"L_split={split_idx} s{seed}"):
                buf, att = [], 0
                while len(buf) < args.n_train and att < args.n_train * 12:
                    qs = [random.choice(pool)["question"] for _ in range(16)]
                    gs = w.generate_batch([fmt_qa(q) for q in qs], batch_size=16)
                    scs = w.score_pairs([fmt_audit(q, g) for q, g in zip(qs, gs)], batch_size=16)
                    for q, g, s in zip(qs, gs, scs):
                        att += 1
                        if not is_trivial(g) and s >= args.tau:
                            buf.append((q, g))
                            if len(buf) >= args.n_train:
                                break
                pr = round(len(buf) / max(att, 1), 4)
                if buf:
                    train_gen_epoch(w, buf, batch_size=8)
                ev = evaluate_vault(w, vault)
                rows.append({"split_idx": split_idx, "split_ratio": f"{split_idx}/{w.num_layers}", "seed": seed, "generation": gen, **ev, "pass_rate": pr})
                pd.DataFrame(rows).to_csv(csv_path, index=False)
                print(f"  [L_split={split_idx} | s{seed} | Gen {gen}] f1={ev['f1']:.4f} ppl={ev['vault_ppl']:.2f} len={ev['mean_length']:.2f} pass={pr:.3f}", flush=True)
        del w
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    bundle = os.path.join(args.output_dir, "lsplit_sweep_05b_bundle.zip")
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path, arcname=os.path.basename(csv_path))
    print(f"\n[DONE] Saved bundle: {bundle}", flush=True)


if __name__ == "__main__":
    main()
