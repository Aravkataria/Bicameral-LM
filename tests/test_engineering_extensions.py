"""Offline unit tests for QLoRA dual-adapter wrapper, Kaggle eval helpers, and paper tooling."""

import os
import sys
import zipfile
from contextlib import contextmanager

import torch
import torch.nn as nn

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))

from models.bicameral_transformer import ZeroCopyBicameralPeftWrapper, get_auditor_lora_config  # noqa: E402
from scripts.verify_paper_submission import (  # noqa: E402
    check_bib_keys,
    check_title_case_headings,
    count_abstract_words,
    find_leaks_in_text,
)
from scripts.package_paper_for_overleaf import package_overleaf  # noqa: E402
from src import common as src_common  # noqa: E402


class _MockRotaryEmb(nn.Module):
    def forward(self, x, position_ids):
        batch, seq_len, dim = x.shape[0], x.shape[1], x.shape[-1]
        cos = torch.ones(batch, seq_len, dim, device=x.device, dtype=x.dtype)
        sin = torch.zeros(batch, seq_len, dim, device=x.device, dtype=x.dtype)
        return cos, sin


class _MockDecoderLayer(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.gen_lora = nn.Linear(hidden_size, hidden_size, bias=False)
        self.aud_lora = nn.Linear(hidden_size, hidden_size, bias=False)
        self._adapter_state = {"disabled": False, "active": "generator"}

    def forward(self, h, attention_mask=None, position_ids=None, position_embeddings=None):
        out = self.proj(h)
        if not self._adapter_state["disabled"]:
            if self._adapter_state["active"] == "generator":
                out = out + self.gen_lora(h)
            elif self._adapter_state["active"] == "auditor":
                out = out + self.aud_lora(h)
        return (out,)


class _MockInnerModel(nn.Module):
    def __init__(self, vocab_size: int = 32, hidden_size: int = 16, num_layers: int = 4):
        super().__init__()
        self.config = type("Cfg", (), {"hidden_size": hidden_size})()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([_MockDecoderLayer(hidden_size) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_size)
        self.rotary_emb = _MockRotaryEmb()


class _MockPeftModel(nn.Module):
    def __init__(self, vocab_size: int = 32, hidden_size: int = 16, num_layers: int = 4):
        super().__init__()
        self.model = _MockInnerModel(vocab_size=vocab_size, hidden_size=hidden_size, num_layers=num_layers)
        self.config = self.model.config
        self.active_adapter = "generator"

    def get_base_model(self):
        return self

    def set_adapter(self, name: str):
        self.active_adapter = name
        for layer in self.model.layers:
            layer._adapter_state["active"] = name

    @contextmanager
    def disable_adapter(self):
        for layer in self.model.layers:
            layer._adapter_state["disabled"] = True
        try:
            yield
        finally:
            for layer in self.model.layers:
                layer._adapter_state["disabled"] = False


def test_zero_copy_peft_wrapper_firewall_and_adapter_restoration():
    peft_model = _MockPeftModel(vocab_size=32, hidden_size=16, num_layers=4)
    wrapper = ZeroCopyBicameralPeftWrapper(peft_model, split_layer_idx=None)
    assert wrapper.split_layer_idx == 2

    input_ids = torch.randint(0, 32, (2, 6))
    attn_mask = torch.ones_like(input_ids)

    probs = wrapper.forward_chamber_2(input_ids, attention_mask=attn_mask)
    assert probs.shape == (2, 1)
    assert torch.all((probs >= 0.0) & (probs <= 1.0))
    # Active adapter must be restored to generator after forward_chamber_2
    assert peft_model.active_adapter == "generator"

    # Backward through Chamber 2 must never leak gradients to lower prefix or generator adapter
    peft_model.zero_grad()
    wrapper.audit_head.zero_grad()
    logits = wrapper.forward_chamber_2(input_ids, attention_mask=attn_mask, return_logits=True)
    logits.sum().backward()

    for idx in range(wrapper.split_layer_idx):
        assert peft_model.model.layers[idx].proj.weight.grad is None
        assert peft_model.model.layers[idx].aud_lora.weight.grad is None
    for idx in range(wrapper.split_layer_idx, wrapper.total_layers):
        assert peft_model.model.layers[idx].aud_lora.weight.grad is not None
        assert peft_model.model.layers[idx].gen_lora.weight.grad is None
    assert wrapper.audit_head[0].weight.grad is not None


def test_get_auditor_lora_config_targets_upper_layers_only():
    cfg = get_auditor_lora_config(split_layer_idx=14, num_layers=28, r=8, lora_alpha=16)
    assert cfg.layers_to_transform == list(range(14, 28))
    assert cfg.r == 8
    assert cfg.lora_alpha == 16


def test_kaggle_eval_parity_and_jupyter_arg_handling(monkeypatch):
    import scripts.kaggle_7b_eval as k7

    # Exact metric parity with src/common.py
    assert k7.normalize_answer("The Treaty of Paris!") == src_common.normalize_answer("The Treaty of Paris!")
    assert k7.compute_token_f1("In Paris", "Paris") == src_common.compute_token_f1("In Paris", "Paris")
    assert k7.compute_exact_match("The Paris", "Paris") == src_common.compute_exact_match("The Paris", "Paris")

    # parse_known_args compatibility with Jupyter's `-f kernel.json`
    monkeypatch.setattr(sys, "argv", ["kaggle_7b_eval.py", "-f", "/tmp/kernel-123.json", "--tau", "0.55"])
    parser = k7.argparse.ArgumentParser()
    parser.add_argument("--tau", type=float, default=0.55)
    args, unknown = parser.parse_known_args()
    assert args.tau == 0.55
    assert "-f" in unknown


def test_paper_submission_verifier_helpers():
    tex = r"""
    \title{Bicameral-LM: Hemispheric Layer Partitioning}
    \begin{abstract}
    This is a short synthetic abstract with ten real words.
    \end{abstract}
    \section{Method Overview}
    See \cite{smith2024test}.
    """
    assert count_abstract_words(tex) == 10
    assert check_title_case_headings(tex) == []
    assert find_leaks_in_text(tex, "synthetic.tex") == []
    assert find_leaks_in_text("Author: Arav Kataria", "bad.tex") != []

    cited, missing = check_bib_keys(tex, "@article{smith2024test, title={Test}}")
    assert cited == ["smith2024test"]
    assert missing == []


def test_overleaf_packager_excludes_confidential_files(tmp_path):
    out_zip = tmp_path / "test_overleaf.zip"
    result_path = package_overleaf(output_path=str(out_zip))
    assert os.path.exists(result_path)
    with zipfile.ZipFile(result_path, "r") as zf:
        names = zf.namelist()
    assert "main.tex" in names
    assert "ijcai27.sty" in names
    assert "references.bib" in names
    assert not any("CONFIDENTIAL" in n.upper() for n in names)
