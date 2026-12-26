"""
================================================================================
Bicameral-LM Tier 1 #4: Clean GSM8K Missing Controls (Gold Mix 50% + Best-of-K)
================================================================================
Matches Appendix F Clean GSM8K protocol exactly (stripped <<...>> markers,
max_new_tokens=192, question-masked vault_ppl, n_vault=100, N_train=25, G=5,
seeds [41, 42, 43]), adding the two missing benchmark arms:
  - Gold_Mix (50% verified human GSM8K solutions + 50% self-generated)
  - Best_of_K_Likelihood (K=3, picks lowest mean NLL draft)

Fast Kaggle T4 (~30-40 min):
  !python /kaggle/working/exp_gsm8k_full_7b.py --scale 7b --output_dir /kaggle/working/results_gsm8k_extra_7b
Local RTX 4050 (0.5B, 0 Kaggle min):
  python scripts/exp_gsm8k_full_7b.py --scale 05b --no_4bit --output_dir results_local_gsm8k_extra_05b
================================================================================
"""

import os
import re
import sys
import json
import math
import random
import zipfile
import argparse
import tempfile
import importlib.metadata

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
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model

MODEL_MAP = {
    "05b": ("Qwen/Qwen2.5-0.5B-Instruct", "0.5B"),
    "7b": ("Qwen/Qwen2.5-7B-Instruct", "7.0B"),
}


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


def fmt_q(q: str) -> str:
    return f"Question: {q}\nSolution:"


def sanitize(text: str) -> str:
    for marker in ["\nQuestion:", "\nUser:", "<|im_end|>", "<|endoftext|>"]:
        if marker in text:
            text = text.split(marker)[0]
    return text.strip()


def load_clean_gsm8k(seed=42, n_vault=100, n_pool=300):
    ds = load_dataset("openai/gsm8k", "main")
    rng = random.Random(seed)
    tr_idx = list(range(len(ds["train"])))
    rng.shuffle(tr_idx)
    te_idx = list(range(len(ds["test"])))
    rng.shuffle(te_idx)

    def _pack(split, indices):
        out = []
        for i in indices:
            row = split[i]
            clean = strip_calc_tags(row["answer"])
            out.append({"question": row["question"].strip(), "answer": clean, "gold_num": extract_final_num(clean)})
        return out

    pool = _pack(ds["train"], tr_idx[:n_pool])
    vault = _pack(ds["test"], te_idx[:n_vault])
    return vault, pool


def _collate_masked(tokenizer, pairs, max_len=384):
    seqs, labs = [], []
    for q, a in pairs:
        p = fmt_q(q)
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


class GenWrapper:
    def __init__(self, model_id: str, use_4bit: bool):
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
        base.config.use_cache = True
        cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.05, task_type="CAUSAL_LM")
        self.model = get_peft_model(base, cfg, adapter_name="generator")
        self.init_dir = os.path.join(tempfile.gettempdir(), f"init_gsmex_{abs(hash(model_id))}")
        self.model.save_pretrained(self.init_dir, selected_adapters=["generator"])

    def dev(self):
        return self.model.base_model.model.model.embed_tokens.weight.device

    def reset_gen(self):
        self.model.load_adapter(os.path.join(self.init_dir, "generator"), adapter_name="generator", is_trainable=True)
        self.model.set_adapter("generator")

    @torch.inference_mode()
    def generate_batch(self, prompts, batch_size=16, max_new_tokens=192):
        self.tokenizer.padding_side = "left"
        d = self.dev()
        outs = []
        for i in range(0, len(prompts), batch_size):
            tok = self.tokenizer(prompts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=256)
            gen = self.model.generate(
                input_ids=tok["input_ids"].to(d), attention_mask=tok["attention_mask"].to(d),
                max_new_tokens=max_new_tokens, do_sample=True, temperature=0.7, top_p=0.9,
                pad_token_id=self.tokenizer.pad_token_id, use_cache=True,
            )
            pl = tok["input_ids"].shape[1]
            outs.extend(sanitize(self.tokenizer.decode(seq, skip_special_tokens=True)) for seq in gen[:, pl:])
        return outs

    @torch.inference_mode()
    def answer_nll_batch(self, pairs):
        d = self.dev()
        nlls = []
        for q, a in pairs:
            b = _collate_masked(self.tokenizer, [(q, a)], max_len=384)
            if b is None:
                nlls.append(1e9)
                continue
            ids, attn, lab = b
            nlls.append(float(self.model(input_ids=ids.to(d), attention_mask=attn.to(d), labels=lab.to(d)).loss.item()))
        return nlls

    def train_epoch(self, buf, batch_size=4, lr=2e-4):
        opt = torch.optim.AdamW([p for n, p in self.model.named_parameters() if "generator" in n and p.requires_grad], lr=lr)
        d = self.dev()
        shuf = list(buf); random.shuffle(shuf)
        for i in range(0, len(shuf), batch_size):
            b = _collate_masked(self.tokenizer, shuf[i:i + batch_size], max_len=384)
            if b is None:
                continue
            ids, attn, lab = b
            opt.zero_grad(set_to_none=True)
            self.model(input_ids=ids.to(d), attention_mask=attn.to(d), labels=lab.to(d)).loss.backward()
            opt.step()

    @torch.inference_mode()
    def evaluate_vault(self, vault, gen_bs=16, ppl_bs=8, max_new_tokens=192):
        gens = self.generate_batch([fmt_q(x["question"]) for x in vault], batch_size=gen_bs, max_new_tokens=max_new_tokens)
        correct = [float(extract_final_num(g) == x["gold_num"] and x["gold_num"] is not None) for g, x in zip(gens, vault)]
        lens = [len(g.split()) for g in gens]
        d = self.dev()
        nll_sum, tok_sum = 0.0, 0
        sub = [(x["question"], x["answer"]) for x in vault]
        for i in range(0, len(sub), ppl_bs):
            b = _collate_masked(self.tokenizer, sub[i:i + ppl_bs], max_len=384)
            if b is None:
                continue
            ids, attn, lab = b
            nt = int((lab != -100).sum().item())
            if nt == 0:
                continue
            nll_sum += float(self.model(input_ids=ids.to(d), attention_mask=attn.to(d), labels=lab.to(d)).loss.item()) * nt
            tok_sum += nt
        return {"acc": round(float(np.mean(correct)), 4), "vault_ppl": round(math.exp(min(nll_sum / max(tok_sum, 1), 20.0)), 2), "mean_length": round(float(np.mean(lens)), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=list(MODEL_MAP.keys()), default="7b")
    ap.add_argument("--n_train", type=int, default=25)
    ap.add_argument("--max_new_tokens", type=int, default=192)
    ap.add_argument("--gen_bs", type=int, default=16)
    ap.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
    ap.add_argument("--arms", nargs="+", default=["Gold_Mix_50", "Best_of_K_Likelihood"])
    ap.add_argument("--output_dir", default="/kaggle/working/results_gsm8k_extra_7b")
    ap.add_argument("--no_4bit", action="store_true")
    args, _ = ap.parse_known_args()
    os.makedirs(args.output_dir, exist_ok=True)

    model_id, label = MODEL_MAP[args.scale]
    vault, pool = load_clean_gsm8k(seed=42, n_vault=100, n_pool=300)
    csv_path = os.path.join(args.output_dir, f"clean_gsm8k_extra_{args.scale}.csv")

    rows = pd.read_csv(csv_path).to_dict("records") if os.path.exists(csv_path) else []
    done = {(r["arm"], int(r["seed"]), int(r["generation"])) for r in rows}

    w = GenWrapper(model_id, use_4bit=not args.no_4bit)

    for arm in args.arms:
        for seed in args.seeds:
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            w.reset_gen()
            if (arm, seed, 0) not in done:
                ev0 = w.evaluate_vault(vault, gen_bs=args.gen_bs, max_new_tokens=args.max_new_tokens)
                rows.append({"scale": label, "arm": arm, "seed": seed, "generation": 0, **ev0, "pass_rate": 1.0})
                done.add((arm, seed, 0))
                pd.DataFrame(rows).to_csv(csv_path, index=False)

            for gen in tqdm(range(1, 6), desc=f"{label} {arm} s{seed}"):
                if (arm, seed, gen) in done:
                    continue
                buf = []
                if arm == "Gold_Mix_50":
                    n_gold = args.n_train // 2
                    n_syn = args.n_train - n_gold
                    gold_items = random.sample(pool, n_gold)
                    syn_items = random.sample(pool, n_syn)
                    syn_gens = w.generate_batch([fmt_q(x["question"]) for x in syn_items], batch_size=args.gen_bs, max_new_tokens=args.max_new_tokens)
                    buf = [(x["question"], x["answer"]) for x in gold_items] + [(x["question"], g) for x, g in zip(syn_items, syn_gens) if g]
                    pr = 1.0
                else:  # Best_of_K_Likelihood (K=3)
                    items = random.sample(pool, args.n_train)
                    qs_rep = [x["question"] for x in items for _ in range(3)]
                    gs_rep = w.generate_batch([fmt_q(q) for q in qs_rep], batch_size=args.gen_bs, max_new_tokens=args.max_new_tokens)
                    nlls = w.answer_nll_batch(list(zip(qs_rep, gs_rep)))
                    for i, x in enumerate(items):
                        cands = [(nlls[3*i + k], gs_rep[3*i + k]) for k in range(3) if gs_rep[3*i + k]]
                        if cands:
                            buf.append((x["question"], min(cands, key=lambda t: t[0])[1]))
                    pr = round(len(buf) / (args.n_train * 3), 4)

                if buf:
                    w.train_epoch(buf, batch_size=4)
                ev = w.evaluate_vault(vault, gen_bs=args.gen_bs, max_new_tokens=args.max_new_tokens)
                rows.append({"scale": label, "arm": arm, "seed": seed, "generation": gen, **ev, "pass_rate": pr})
                done.add((arm, seed, gen))
                pd.DataFrame(rows).to_csv(csv_path, index=False)
                print(f"  [{label} | {arm} | s{seed} | Gen {gen}] acc={ev['acc']:.4f} ppl={ev['vault_ppl']:.2f} len={ev['mean_length']:.2f} pass={pr:.3f}", flush=True)

    df = pd.DataFrame(rows)
    print("\n=== GEN 5 SUMMARY ===")
    print(df[df["generation"] == 5].groupby("arm")[["acc", "vault_ppl", "mean_length", "pass_rate"]].agg(["mean", "std"]).round(4).to_string())

    bundle = os.path.join(args.output_dir, f"clean_gsm8k_extra_{args.scale}_bundle.zip")
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path, arcname=os.path.basename(csv_path))
    print(f"[DONE] Bundle saved: {bundle}", flush=True)


if __name__ == "__main__":
    main()
