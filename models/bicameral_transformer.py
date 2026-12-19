"""
================================================================================
Bicameral-LM: Two-Chambered Firewalled Transformer Architecture
================================================================================
Architecture Specification:
  Default Split: Balanced 50:50 Layer Partitioning (split_layer_idx = L // 2)
  Chamber 1 (Generative): Layers 0 .. split_layer_idx - 1 + Causal LM Head
  Corpus Callosum: Information firewall with graph detachment & sequence repackager
  Chamber 2 (Auditor):    Layers split_layer_idx .. L - 1 + Audit/Verification Head
================================================================================
"""

import copy
from typing import Optional, Tuple, Any, List

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel
from src.common import format_audit_pair



class CorpusCallosumFirewall(nn.Module):
    """
    The Digital Corpus Callosum:
    Enforces structural insulation between the Generative and Critical Chambers.
    - Detaches the backward computation graph (prevents gradient leakage).
    - Formats prompt-draft pairs for Chamber 2 evaluation.
    """
    def __init__(self, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size

    def forward(self, chamber1_tokens: torch.Tensor) -> torch.Tensor:
        # Enforce hard detachment across the hemispheric boundary
        return chamber1_tokens.detach()


class BicameralTransformer(nn.Module):
    """
    A single unified Transformer whose physical layers are bifurcated into:
      1. Chamber 1: Generative Hemisphere (Layers 0..split_layer_idx-1)
      2. Chamber 2: Critical Auditing Hemisphere (Layers split_layer_idx..total_layers-1)
    """
    def __init__(
        self,
        base_model: PreTrainedModel,
        split_layer_idx: Optional[int] = None,
    ):
        super().__init__()
        self.config = base_model.config
        self.hidden_size = self.config.hidden_size
        self.total_layers = self.config.num_hidden_layers
        if split_layer_idx is None:
            split_layer_idx = self.total_layers // 2
        self.split_layer_idx = split_layer_idx

        # Shared Token Embeddings & Rotary Position Embeddings
        self.embed_tokens = base_model.model.embed_tokens
        self.rotary_emb = base_model.model.rotary_emb

        # Chamber 1: Layers 0 .. split_layer_idx - 1
        self.chamber_1_layers = nn.ModuleList(
            [base_model.model.layers[i] for i in range(split_layer_idx)]
        )
        self.chamber_1_norm = copy.deepcopy(base_model.model.norm)

        # Chamber 1 Generative LM Head
        self.lm_head = base_model.lm_head

        # Corpus Callosum Firewall (Gradient Detachment Barrier)
        self.firewall = CorpusCallosumFirewall(self.hidden_size)

        # Frozen trunk (Layers 0..split_layer_idx - 1) for Chamber 2 to guarantee strict invariance
        # against generator parameter mutations/fine-tuning.
        self.frozen_trunk = copy.deepcopy(self.chamber_1_layers)
        for p in self.frozen_trunk.parameters():
            p.requires_grad = False

        # Chamber 2: Layers split_layer_idx .. total_layers - 1
        self.chamber_2_layers = nn.ModuleList(
            [base_model.model.layers[i] for i in range(split_layer_idx, self.total_layers)]
        )
        self.chamber_2_norm = copy.deepcopy(base_model.model.norm)

        # Chamber 2 Audit Head: Multi-Layer Projection to scalar consistency score [0, 1]
        self.audit_head = nn.Sequential(
            nn.Linear(self.hidden_size, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward_chamber_1(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Executes forward pass through Chamber 1 (Generative Hemisphere).
        Returns:
            logits: [batch_size, seq_len, vocab_size]
            hidden_states: [batch_size, seq_len, hidden_size]
        """
        batch_size, seq_length = input_ids.shape
        device = input_ids.device

        inputs_embeds = self.embed_tokens(input_ids)
        hidden_states = inputs_embeds

        if position_ids is None:
            position_ids = torch.arange(0, seq_length, dtype=torch.long, device=device).unsqueeze(0)

        # Compute rotary embeddings: (cos, sin)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # Create causal mask without FP16 overflow
        causal_mask = self._prepare_causal_mask(batch_size, seq_length, device, hidden_states.dtype)
        if attention_mask is not None:
            causal_mask = causal_mask.masked_fill(
                attention_mask[:, None, None, :] == 0,
                torch.finfo(hidden_states.dtype).min,
            )

        # Pass through Chamber 1 layers
        for layer in self.chamber_1_layers:
            hidden_states = layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
            )
            if isinstance(hidden_states, tuple):
                hidden_states = hidden_states[0]

        normed_states = self.chamber_1_norm(hidden_states)
        logits = self.lm_head(normed_states)
        return logits, normed_states

    def forward_chamber_2(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
    ) -> torch.Tensor:
        """
        Executes forward pass through Chamber 2 (Critical Auditing Hemisphere).
        To maintain natural layer statistics, the input sequence first passes
        through Chamber 1's lower layers (Layers 0..14) in a detached state (Firewall),
        yielding the natural hidden state distribution that Layer 15 expects.
        """
        batch_size, seq_length = input_ids.shape
        device = input_ids.device

        if position_ids is None:
            position_ids = torch.arange(0, seq_length, dtype=torch.long, device=device).unsqueeze(0)

        # 1. Route through lower trunk under hard gradient detachment (Corpus Callosum Firewall)
        with torch.no_grad():
            inputs_embeds = self.embed_tokens(input_ids)
            h = inputs_embeds
            position_embeddings = self.rotary_emb(h, position_ids)
            causal_mask = self._prepare_causal_mask(batch_size, seq_length, device, h.dtype)
            if attention_mask is not None:
                causal_mask = causal_mask.masked_fill(
                    attention_mask[:, None, None, :] == 0,
                    torch.finfo(h.dtype).min,
                )

            for layer in self.frozen_trunk:
                h = layer(
                    h,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                )
                if isinstance(h, tuple):
                    h = h[0]

        # Detach completely across the corpus callosum
        h_callosum = self.firewall(h)

        # 2. Chamber 2 Layers - Trainable
        hidden_states = h_callosum
        for layer in self.chamber_2_layers:
            hidden_states = layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
            )
            if isinstance(hidden_states, tuple):
                hidden_states = hidden_states[0]

        normed_states = self.chamber_2_norm(hidden_states)
        
        # Mean pooling over the sequence for robust global semantic representation
        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).expand_as(normed_states).to(normed_states.dtype)
            pooled_state = (normed_states * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1e-5)
        else:
            pooled_state = normed_states.mean(dim=1)

        audit_score = self.audit_head(pooled_state)  # [batch_size, 1]
        return audit_score

    def generate_chamber_1(
        self,
        input_ids: torch.LongTensor,
        max_new_tokens: int = 32,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True,
        eos_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
    ) -> torch.LongTensor:
        """
        Autoregressive text generation using Chamber 1 only.
        Supports both greedy decoding (do_sample=False) and nucleus sampling (do_sample=True).
        """
        self.eval()
        curr_ids = input_ids.clone()

        with torch.no_grad():
            for _ in range(max_new_tokens):
                logits, _ = self.forward_chamber_1(curr_ids)
                if not do_sample:
                    next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                else:
                    next_token_logits = logits[:, -1, :] / max(temperature, 1e-5)

                    # Top-p (nucleus) filtering
                    if top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                        cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                        sorted_indices_to_remove = cumulative_probs > top_p
                        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                        sorted_indices_to_remove[..., 0] = 0
                        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                        next_token_logits[indices_to_remove] = float("-inf")

                    probs = torch.softmax(next_token_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)

                curr_ids = torch.cat([curr_ids, next_token], dim=-1)

                if eos_token_id is not None and next_token.item() == eos_token_id:
                    break

        return curr_ids

    def audit_candidate(
        self,
        tokenizer,
        question: str,
        candidate_text: str,
        device: torch.device,
        max_length: int = 128,
    ) -> float:
        """
        Passes a candidate answer paired with its question through Chamber 2 to produce an internal audit score.
        Uses exact format_audit_pair for strict format parity with training.
        """
        self.eval()
        audit_prompt = format_audit_pair(question, candidate_text)
        enc = tokenizer(
            audit_prompt,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            score = self.forward_chamber_2(
                input_ids=enc["input_ids"],
                attention_mask=enc.get("attention_mask", None)
            )
        return float(score.item())

    def _prepare_causal_mask(
        self,
        batch_size: int,
        seq_length: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Constructs triangular causal attention mask."""
        mask = torch.full((seq_length, seq_length), torch.finfo(dtype).min, device=device, dtype=dtype)
        mask_cond = torch.arange(mask.size(-1), device=device)
        mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
        return mask[None, None, :, :].expand(batch_size, 1, seq_length, seq_length)


def get_auditor_lora_config(
    split_layer_idx: int,
    num_layers: int,
    r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    target_modules: Optional[List[str]] = None,
):
    """Builds LoRA config restricted strictly to Chamber 2 layers (split_layer_idx..num_layers-1)."""
    from peft import LoraConfig

    if target_modules is None:
        target_modules = ["q_proj", "v_proj"]
    return LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        layers_to_transform=list(range(split_layer_idx, num_layers)),
        layers_pattern="layers",
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )


class ZeroCopyBicameralPeftWrapper(nn.Module):
    """
    Zero-copy Bicameral wrapper for quantized (e.g. 4-bit NF4) multi-adapter PeftModel backbones.
    Shares a single quantized base model without copy.deepcopy:
      - Layers 0..split_layer_idx-1 run under no_grad + peft_model.disable_adapter() (strictly frozen trunk).
      - CorpusCallosumFirewall detaches hidden states at split_layer_idx.
      - Layers split_layer_idx..num_layers-1 run with the dedicated auditor adapter active.
      - Restores previous active adapter reliably in a finally block.
      - Uses an explicit FP32 audit_head returning raw logits (return_logits=True) for BCEWithLogitsLoss
        or calibrated probabilities via sigmoid (default).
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

        self.firewall = CorpusCallosumFirewall(self.hidden_size)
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
        self,
        batch_size: int,
        seq_length: int,
        device: torch.device,
        dtype: torch.dtype,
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
            position_ids = torch.arange(0, seq_length, dtype=torch.long, device=device).unsqueeze(0)

        prev_adapter = getattr(self.peft_model, "active_adapter", self.generator_adapter_name)
        if isinstance(prev_adapter, (list, tuple)):
            prev_adapter = prev_adapter[0] if prev_adapter else self.generator_adapter_name

        # 1. Frozen lower trunk (Layers 0..split_layer_idx-1) with adapters disabled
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

        # 2. Corpus Callosum Firewall detachment
        h_callosum = self.firewall(h)

        # 3. Chamber 2 layers (split_layer_idx..total_layers-1) with auditor adapter active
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
        self,
        tokenizer,
        question: str,
        candidate_text: str,
        device: torch.device,
        max_length: int = 128,
    ) -> float:
        self.eval()
        audit_prompt = format_audit_pair(question, candidate_text)
        enc = tokenizer(
            audit_prompt,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            score = self.forward_chamber_2(
                input_ids=enc["input_ids"],
                attention_mask=enc.get("attention_mask", None),
                return_logits=False,
            )
        return float(score.item())


def build_bicameral_model(
    model_id: str = "HuggingFaceTB/SmolLM-135M-Instruct",
    device: str = "cuda",
    split_layer_idx: Optional[int] = None,
) -> Tuple[BicameralTransformer, Any]:
    """Factory function: initializes pre-trained backbone and partitions into Bicameral architecture."""
    print(f"[Bicameral-LM] Loading base model weights: {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
    )

    total_layers = base_model.config.num_hidden_layers
    eff_split = split_layer_idx if split_layer_idx is not None else total_layers // 2
    print(f"[Bicameral-LM] Partitioning into {eff_split}-layer Chamber 1 + {total_layers - eff_split}-layer Chamber 2...")
    bicameral_model = BicameralTransformer(base_model, split_layer_idx=eff_split)
    bicameral_model.to(device)
    print(f"[Bicameral-LM] Model successfully created on {device.upper()}.")
    return bicameral_model, tokenizer
