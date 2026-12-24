"""
================================================================================
Bicameral-LM Priority 2 (~1.5-2 hrs on Kaggle T4):
  No-Firewall / Shared-Adapter Ablation ABOVE N_crit (Qwen2.5-1.5B or 7B)
================================================================================
Tests whether the callosal gradient firewall is still load-bearing ABOVE
N_crit (not just protecting a weak 0.5B model) by comparing:
  - Bicameral_Isolated_Frozen (standard dual-adapter + detach)
  - No_Firewall_Frozen        (single shared LoRA, no detach/disable_adapter)
  - No_Firewall_Recalibrated  (shared LoRA re-calibrated each generation)

Usage on Kaggle (after `!pip install -q -U bitsandbytes>=0.46.1`):
  !python /kaggle/working/kaggle_no_firewall_above_ncrit.py --scale 15b
  # Or at 7B:
  !python /kaggle/working/kaggle_no_firewall_above_ncrit.py --scale 7b --seeds 41 42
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
import tempfile
import importlib.metadata
import urllib.request
from typing import List, Dict

import sys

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


def load_squad_splits(seed: int = 42, n_vault: int = 300, n_calib: int = 300, n_pool: int = 300):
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
    calib = [x for a in articles[n1:n2] for x in a][:n_calib]
    pool = [x for a in articles[n2:] for x in a][:n_pool]
    return vault, calib, pool


class FirewallTestWrapper:
    def __init__(self, model_id: str, shared_adapter: bool, use_4bit: bool = True):
        self.shared_adapter = shared_adapter
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        if use_4bit:
            bnb = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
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
        if not shared_adapter:
            aud_lora = LoraConfig(
                r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.05,
                layers_to_transform=list(range(self.split_idx, self.num_layers)), task_type="CAUSAL_LM",
            )
            self.peft_model.add_adapter("auditor", aud_lora)
        self.peft_model.set_adapter("generator")

        head_dev = self._norm().weight.device
        self.head = nn.Sequential(
            nn.Linear(self.hidden_size, 256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1),
        ).to(device=head_dev, dtype=torch.float32)

        self.init_dir = os.path.join(tempfile.gettempdir(), f"init_fw_{abs(hash(model_id))}_{int(shared_adapter)}")
        self.peft_model.save_pretrained(self.init_dir, selected_adapters=["generator"])
        self.init_head = {k: v.cpu().clone() for k, v in self.head.state_dict().items()}

    def reset(self):
        self.peft_model.load_adapter(os.path.join(self.init_dir, "generator"), adapter_name="generator", is_trainable=True)
        self.peft_model.set_adapter("generator")
        self.head.load_state_dict({k: v.to(next(self.head.parameters()).device) for k, v in self.init_head.items()})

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
        neg_inf = torch.finfo(self._norm().weight.dtype).min
        causal = torch.triu(torch.full((seqlen, seqlen), neg_inf, device=emb_dev, dtype=self._norm().weight.dtype), diagonal=1).unsqueeze(0).unsqueeze(0)
        mask = causal.masked_fill(attention_mask.to(emb_dev)[:, None, None, :] == 0, neg_inf)

        if self.shared_adapter:
            # NO FIREWALL: shared generator adapter + gradients flow end-to-end
            self.peft_model.set_adapter("generator")
            h = self._embed()(input_ids.to(emb_dev))
            rot = self._rotary()
            pos_emb = rot(h, pos_ids) if rot is not None else None
            for layer in self._layers():
                ldev = next(layer.parameters()).device
                out = layer(h.to(ldev), attention_mask=mask.to(ldev), position_ids=pos_ids.to(ldev), position_embeddings=self._move_pe(pos_emb, ldev))
                h = out[0] if isinstance(out, tuple) else out
            norm_dev = self._norm().weight.device
            h = self._norm()(h.to(norm_dev))
            m = attention_mask.to(norm_dev).unsqueeze(-1).to(h.dtype)
            pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            return self.head(pooled.to(device=next(self.head.parameters()).device, dtype=torch.float32)).squeeze(-1)

        with torch.no_grad():
            with self.peft_model.disable_adapter():
                h = self._embed()(input_ids.to(emb_dev))
                rot = self._rotary()
                pos_emb = rot(h, pos_ids) if rot is not None else None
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
            tok = self.tokenizer(prompts[i:i+batch_size], return_tensors="pt", padding=True, truncation=True, max_length=192)
            dev = self._embed().weight.device
            gen = self.peft_model.generate(
                input_ids=tok["input_ids"].to(dev), attention_mask=tok["attention_mask"].to(dev),
                max_new_tokens=max_new_tokens, do_sample=True, temperature=0.7, top_p=0.9,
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
            tok = self.tokenizer(texts[i:i+batch_size], return_tensors="pt", padding=True, truncation=True, max_length=256)
            scores.extend(torch.sigmoid(self.forward_chamber_2(tok["input_ids"], tok["attention_mask"])).float().cpu().tolist())
        return scores


def train_auditor(w: FirewallTestWrapper, calib: List[Dict], epochs: int = 2, batch_size: int = 4):
    negs = w.generate_batch([format_qa_prompt(x["question"]) for x in calib], batch_size=16, max_new_tokens=24)
    pairs = []
    for x, n in zip(calib, negs):
        pairs.append((format_audit_pair(x["question"], x["answer"]), 1))
        if normalize_answer(n) != normalize_answer(x["answer"]):
            pairs.append((format_audit_pair(x["question"], n), 0))
    key = "generator" if w.shared_adapter else "auditor"
    params = [p for n, p in w.peft_model.named_parameters() if key in n and p.requires_grad]
    opt = torch.optim.AdamW(params + list(w.head.parameters()), lr=2e-4)
    bce = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        random.shuffle(pairs)
        for i in range(0, len(pairs), batch_size):
            ch = pairs[i:i+batch_size]
            tok = w.tokenizer([c[0] for c in ch], return_tensors="pt", padding=True, truncation=True, max_length=256)
            y = torch.tensor([c[1] for c in ch], dtype=torch.float32, device=next(w.head.parameters()).device)
            opt.zero_grad()
            loss = bce(w.forward_chamber_2(tok["input_ids"], tok["attention_mask"]), y)
            loss.backward()
            opt.step()


def train_gen_epoch(w: FirewallTestWrapper, buf: List, lr: float = 2e-4):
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
def evaluate_vault(w: FirewallTestWrapper, vault: List[Dict]) -> Dict:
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
    ap.add_argument("--scale", choices=["15b", "7b"], default="15b")
    ap.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
    ap.add_argument("--output_dir", default="/kaggle/working/results_priority2")
    ap.add_argument("--no_4bit", action="store_true")
    args, _ = ap.parse_known_args()
    os.makedirs(args.output_dir, exist_ok=True)

    model_id = "Qwen/Qwen2.5-1.5B-Instruct" if args.scale == "15b" else "Qwen/Qwen2.5-7B-Instruct"
    label = "Qwen2.5-1.5B" if args.scale == "15b" else "Qwen2.5-7B"
    vault, calib, pool = load_squad_splits(seed=42, n_vault=300, n_calib=300, n_pool=300)
    csv_path = os.path.join(args.output_dir, "no_firewall_above_ncrit_results.csv")
    rows = []

    arms = [
        ("Bicameral_Isolated_Frozen", False, False),
        ("No_Firewall_Frozen", True, False),
        ("No_Firewall_Recalibrated", True, True),
    ]
    for arm_name, shared, recal in arms:
        w = FirewallTestWrapper(model_id, shared_adapter=shared, use_4bit=not args.no_4bit)
        for seed in args.seeds:
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            w.reset()
            train_auditor(w, calib, epochs=3, batch_size=4)
            ev0 = evaluate_vault(w, vault)
            rows.append({"model": label, "arm": arm_name, "seed": seed, "generation": 0, **ev0, "pass_rate": 1.0})
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            print(f"  [{label} | {arm_name} | s{seed} | Gen 0] {ev0}", flush=True)

            for gen in range(1, 6):
                if recal:
                    train_auditor(w, calib[:150], epochs=2, batch_size=4)
                buf, attempts = [], 0
                while len(buf) < 25 and attempts < 25 * 16:
                    qs = [random.choice(pool)["question"] for _ in range(16)]
                    gs = w.generate_batch([format_qa_prompt(q) for q in qs], batch_size=16, max_new_tokens=24)
                    scs = w.score_pairs([format_audit_pair(q, g) for q, g in zip(qs, gs)], batch_size=8)
                    for q, g, s in zip(qs, gs, scs):
                        attempts += 1
                        if is_trivial_output(g):
                            continue
                        if s >= 0.55:
                            buf.append((q, g))
                            if len(buf) >= 25:
                                break
                pr = round(len(buf) / max(attempts, 1), 4)
                if buf:
                    train_gen_epoch(w, buf)
                ev = evaluate_vault(w, vault)
                rows.append({"model": label, "arm": arm_name, "seed": seed, "generation": gen, **ev, "pass_rate": pr})
                pd.DataFrame(rows).to_csv(csv_path, index=False)
                print(f"  [{label} | {arm_name} | s{seed} | Gen {gen}] f1={ev['f1']:.4f} ppl={ev['vault_ppl']:.2f} len={ev['mean_length']:.2f} pass={pr:.3f}", flush=True)
        del w; gc.collect(); torch.cuda.empty_cache()

    bundle = os.path.join(args.output_dir, "priority2_bundle.zip")
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path, arcname=os.path.basename(csv_path))
    print(f"\n[DONE] Saved bundle: {bundle}", flush=True)


if __name__ == "__main__":
    main()
