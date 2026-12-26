"""
================================================================================
Bicameral-LM Bonus Win-Win Experiment: Gold Mix (50%) + Bicameral-LM at 7B
================================================================================
Directly compares on identical splits (N_train=25: 12 gold + 13 synthetic,
G=5, 3 seeds [41, 42, 43]):
  - Gold_Mix_50_Unfiltered : 12 human + 13 unfiltered self-generated drafts
  - Gold_Plus_Bicameral    : 12 human + 13 Chamber-2-filtered synthetic drafts

Runs either/both tasks:
  - squad (~25 min on T4 x2)
  - gsm8k (~30 min on T4 x2, stripped <<...>>, max_new_tokens=192)

Usage on Kaggle:
  !python /kaggle/working/exp_gold_plus_bicameral_7b.py --tasks squad gsm8k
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
            raise RuntimeError(f"bitsandbytes {_bnb_ver} < 0.46.1. Run `!pip install -q -U bitsandbytes>=0.46.1`.")
    except importlib.metadata.PackageNotFoundError:
        raise RuntimeError("bitsandbytes not installed. Run `!pip install -q -U bitsandbytes>=0.46.1`.")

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


def strip_calc_tags(text: str) -> str:
    return re.sub(r"<<[^>]*>>", "", text).strip()


def extract_final_num(text: str):
    if "####" in text:
        tail = text.split("####")[-1]
        m = re.search(r"-?\d[\d,]*\.?\d*", tail)
        if m:
            return m.group(0).replace(",", "")
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "") if nums else None


def sanitize(text: str) -> str:
    for m in ["\nQuestion:", "\nUser:", "<|im_end|>", "<|endoftext|>"]:
        if m in text:
            text = text.split(m)[0]
    return text.strip()


def is_trivial(text: str) -> bool:
    c = text.strip().lower()
    return not c or c in {"none", "null", "n/a", "na", "unknown"}


def fmt_squad(q: str) -> str: return f"Question: {q}\nAnswer:"
def fmt_audit_squad(q: str, a: str) -> str: return f"Question: {q}\nProposed Answer: {a}"
def fmt_gsm8k(q: str) -> str: return f"Question: {q}\nSolution:"
def fmt_audit_gsm8k(q: str, a: str) -> str: return f"Question: {q}\nProposed Solution: {a}"


def load_squad(seed=42, n_vault=300, n_calib=300, n_pool=600):
    url = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
    local_p = os.path.join(tempfile.gettempdir(), "squad_dev_v1.1.json")
    if not os.path.exists(local_p):
        urllib.request.urlretrieve(url, local_p)
    raw = json.load(open(local_p, "r", encoding="utf-8"))
    arts = []
    for art in raw["data"]:
        qas = [{"question": qa["question"].strip(), "answer": qa["answers"][0]["text"].strip()}
               for p in art["paragraphs"] for qa in p["qas"] if qa["answers"]]
        if qas: arts.append(qas)
    random.Random(seed).shuffle(arts)
    n1, n2 = len(arts) // 3, 2 * len(arts) // 3
    return (
        [x for a in arts[:n1] for x in a][:n_vault],
        [x for a in arts[n1:n2] for x in a][:n_calib],
        [x for a in arts[n2:] for x in a][:n_pool],
    )


def load_gsm8k(seed=42, n_vault=100, n_calib=300, n_pool=300):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main")
    rng = random.Random(seed)
    tr_idx = list(range(len(ds["train"]))); rng.shuffle(tr_idx)
    te_idx = list(range(len(ds["test"]))); rng.shuffle(te_idx)
    def _pack(split, idxs):
        out = []
        for i in idxs:
            c = strip_calc_tags(split[i]["answer"])
            out.append({"question": split[i]["question"].strip(), "answer": c, "gold_num": extract_final_num(c)})
        return out
    return _pack(ds["test"], te_idx[:n_vault]), _pack(ds["train"], tr_idx[:n_calib]), _pack(ds["train"], tr_idx[n_calib:n_calib + n_pool])


def _collate_masked(tokenizer, pairs, fmt_fn, max_len=256):
    seqs, labs = [], []
    for x, y in pairs:
        p = fmt_fn(x)
        p_ids = tokenizer(p, add_special_tokens=True)["input_ids"]
        f_ids = tokenizer(p + " " + y, add_special_tokens=True, truncation=True, max_length=max_len)["input_ids"]
        if len(f_ids) <= len(p_ids): continue
        seqs.append(f_ids)
        labs.append([-100] * len(p_ids) + f_ids[len(p_ids):])
    if not seqs: return None
    ml = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), ml), tokenizer.pad_token_id, dtype=torch.long)
    attn = torch.zeros((len(seqs), ml), dtype=torch.long)
    lab = torch.full((len(seqs), ml), -100, dtype=torch.long)
    for i, (s, l) in enumerate(zip(seqs, labs)):
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        attn[i, :len(s)] = 1
        lab[i, :len(l)] = torch.tensor(l, dtype=torch.long)
    return ids, attn, lab


class BicameralHybrid:
    def __init__(self, model_id="Qwen/Qwen2.5-7B-Instruct", use_4bit=True):
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None: self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        if use_4bit:
            bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
            base = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto")
        else:
            dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
            base = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map="auto")
        base.config.use_cache = True
        self.num_layers = int(base.config.num_hidden_layers)
        self.split_idx = self.num_layers // 2
        self.hidden_size = int(base.config.hidden_size)
        self.peft_model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.05, task_type="CAUSAL_LM"), adapter_name="generator")
        self.peft_model.add_adapter("auditor", LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.05, layers_to_transform=list(range(self.split_idx, self.num_layers)), task_type="CAUSAL_LM"))
        self.peft_model.set_adapter("generator")
        self.head_dev = self._norm().weight.device
        self.head = nn.Sequential(nn.Linear(self.hidden_size, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1)).to(device=self.head_dev, dtype=torch.float32)
        self.init_dir = os.path.join(tempfile.gettempdir(), f"init_gh_{abs(hash(model_id))}")
        self.peft_model.save_pretrained(self.init_dir, selected_adapters=["generator", "auditor"])
        self.init_head = {k: v.detach().cpu().clone() for k, v in self.head.state_dict().items()}

    def reset_gen(self):
        self.peft_model.load_adapter(os.path.join(self.init_dir, "generator"), adapter_name="generator", is_trainable=True)
        self.peft_model.set_adapter("generator")

    def reset_aud(self):
        self.peft_model.load_adapter(os.path.join(self.init_dir, "auditor"), adapter_name="auditor", is_trainable=True)
        self.head.load_state_dict({k: v.to(self.head_dev) for k, v in self.init_head.items()})
        self.peft_model.set_adapter("generator")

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
            gen = self.peft_model.generate(input_ids=tok["input_ids"].to(dev), attention_mask=tok["attention_mask"].to(dev), max_new_tokens=max_new, do_sample=True, temperature=0.7, top_p=0.9, pad_token_id=self.tokenizer.pad_token_id, use_cache=True)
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

    def train_epoch(self, buf, fmt_fn, bs=8, max_len=256):
        self.peft_model.set_adapter("generator")
        opt = torch.optim.AdamW([p for n, p in self.peft_model.named_parameters() if "generator" in n and p.requires_grad], lr=2e-4)
        dev = self._embed().weight.device
        shuf = list(buf); random.shuffle(shuf)
        for i in range(0, len(shuf), bs):
            b = _collate_masked(self.tokenizer, shuf[i:i + bs], fmt_fn, max_len=max_len)
            if b is None: continue
            ids, attn, lab = b
            opt.zero_grad(set_to_none=True)
            self.peft_model(input_ids=ids.to(dev), attention_mask=attn.to(dev), labels=lab.to(dev)).loss.backward()
            opt.step()

    @torch.inference_mode()
    def eval_task(self, vault, task, bs=16, max_new=24, max_len=256):
        fmt = fmt_squad if task == "squad" else fmt_gsm8k
        gens = self.gen_batch([fmt(x["question"]) for x in vault], bs=bs, max_new=max_new, max_p=192 if task == "squad" else 256)
        lens = [len(g.split()) for g in gens]
        if task == "squad":
            score = float(np.mean([compute_token_f1(g, x["answer"]) for g, x in zip(gens, vault)]))
            metric_name = "f1"
            sub = [(x["question"], x["answer"]) for x in vault[:150]]
        else:
            score = float(np.mean([float(extract_final_num(g) == x["gold_num"] and x["gold_num"] is not None) for g, x in zip(gens, vault)]))
            metric_name = "acc"
            sub = [(x["question"], x["answer"]) for x in vault]
        dev = self._embed().weight.device
        nll, toks = 0.0, 0
        for i in range(0, len(sub), 8):
            b = _collate_masked(self.tokenizer, sub[i:i + 8], fmt, max_len=max_len)
            if b is None: continue
            ids, attn, lab = b
            nt = int((lab != -100).sum().item())
            if nt == 0: continue
            nll += float(self.peft_model(input_ids=ids.to(dev), attention_mask=attn.to(dev), labels=lab.to(dev)).loss.item()) * nt
            toks += nt
        return {metric_name: round(score, 4), "vault_ppl": round(math.exp(min(nll / max(toks, 1), 20.0)), 2), "mean_length": round(float(np.mean(lens)), 2)}


def run_task(w: BicameralHybrid, task: str, out_dir: str, tau: float = 0.55):
    print(f"\n================ Gold + Bicameral ({task.upper()}, 7B) ================", flush=True)
    csv_p = os.path.join(out_dir, f"gold_plus_bicameral_7b_{task}.csv")
    rows = pd.read_csv(csv_p).to_dict("records") if os.path.exists(csv_p) else []
    done = {(r["arm"], int(r["seed"]), int(r["generation"])) for r in rows}

    if task == "squad":
        vault, calib, pool = load_squad()
        fmt, fmt_a, max_new, max_len, gen_bs, tr_bs = fmt_squad, fmt_audit_squad, 24, 256, 24, 8
    else:
        vault, calib, pool = load_gsm8k()
        fmt, fmt_a, max_new, max_len, gen_bs, tr_bs = fmt_gsm8k, fmt_audit_gsm8k, 192, 384, 16, 4

    negs = w.gen_batch([fmt(x["question"]) for x in calib], bs=gen_bs, max_new=max_new, max_p=192 if task == "squad" else 256)
    pairs = [(fmt_a(x["question"], x["answer"]), 1) for x in calib] + [
        (fmt_a(x["question"], n), 0) for x, n in zip(calib, negs) if normalize_answer(n) != normalize_answer(x["answer"])
    ]
    w.calib(pairs, epochs=3, bs=8 if task == "gsm8k" else 16, max_len=max_len)

    for arm in ["Gold_Mix_50_Unfiltered", "Gold_Plus_Bicameral"]:
        for seed in [41, 42, 43]:
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            w.reset_gen()
            if (arm, seed, 0) not in done:
                ev0 = w.eval_task(vault, task, bs=gen_bs, max_new=max_new, max_len=max_len)
                rows.append({"task": task, "arm": arm, "seed": seed, "generation": 0, **ev0, "syn_pass_rate": 1.0})
                pd.DataFrame(rows).to_csv(csv_p, index=False)
            for gen in tqdm(range(1, 6), desc=f"{task} {arm} s{seed}"):
                if (arm, seed, gen) in done: continue
                gold_items = random.sample(pool, 12)
                syn_buf = [(x["question"], x["answer"]) for x in gold_items]
                if arm == "Gold_Plus_Bicameral":
                    filt, att = [], 0
                    while len(filt) < 13 and att < 13 * 12:
                        its = [random.choice(pool) for _ in range(gen_bs)]
                        gs = w.gen_batch([fmt(x["question"]) for x in its], bs=gen_bs, max_new=max_new, max_p=192 if task == "squad" else 256)
                        scs = w.score_batch([fmt_a(x["question"], g) for x, g in zip(its, gs)], bs=8 if task == "gsm8k" else 16, max_len=max_len)
                        for x, g, sc in zip(its, gs, scs):
                            att += 1
                            if not is_trivial(g) and sc >= tau:
                                filt.append((x["question"], g))
                                if len(filt) >= 13: break
                    pr = round(len(filt) / max(att, 1), 4)
                    buf = syn_buf + filt
                else:
                    s_its = random.sample(pool, 13)
                    gs = w.gen_batch([fmt(x["question"]) for x in s_its], bs=gen_bs, max_new=max_new, max_p=192 if task == "squad" else 256)
                    buf = syn_buf + [(x["question"], g) for x, g in zip(s_its, gs) if not is_trivial(g)]
                    pr = 1.0
                w.train_epoch(buf, fmt, bs=tr_bs, max_len=max_len)
                ev = w.eval_task(vault, task, bs=gen_bs, max_new=max_new, max_len=max_len)
                rows.append({"task": task, "arm": arm, "seed": seed, "generation": gen, **ev, "syn_pass_rate": pr})
                pd.DataFrame(rows).to_csv(csv_p, index=False)
                print(f"  [{task} | {arm} | s{seed} | Gen {gen}] {ev} syn_pass={pr:.3f}", flush=True)
    return csv_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", choices=["squad", "gsm8k"], default=["squad", "gsm8k"])
    ap.add_argument("--tau", type=float, default=0.55)
    ap.add_argument("--output_dir", default="/kaggle/working/results_gold_plus_bicam")
    ap.add_argument("--no_4bit", action="store_true")
    args, _ = ap.parse_known_args()
    os.makedirs(args.output_dir, exist_ok=True)
    w = BicameralHybrid("Qwen/Qwen2.5-7B-Instruct", use_4bit=not args.no_4bit)
    produced = [run_task(w, t, args.output_dir, tau=args.tau) for t in args.tasks]
    bundle = os.path.join(args.output_dir, "gold_plus_bicameral_7b_bundle.zip")
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in produced:
            zf.write(p, arcname=os.path.basename(p))
    print(f"\n[DONE] Bundle saved: {bundle}", flush=True)


if __name__ == "__main__":
    main()
