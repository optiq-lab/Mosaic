from transformers import Glm4MoeForCausalLM, Glm4MoeConfig
import torch
import torch.nn as nn
from transformers.models.glm4_moe.modeling_glm4_moe import (
    Glm4MoeRMSNorm, ACT2FN, Glm4MoeAttention,
    Glm4MoeDecoderLayer, Glm4MoeRotaryEmbedding, Glm4MoeTopkRouter,
    apply_rotary_pos_emb,
)
from mosaic.model.cache import FullCache, BlockCache, MosaicCache
from mosaic.utils.cogfig import Config
from mosaic.model.moe_forward import (
    decode_forward, prefill_forward, _stack_and_free, _build_expert_maps,
)
import torch.nn.functional as F
import time
import math
from typing import List, Optional, Tuple


_FLASHINFER_MAX_HEADS = 64


def _patch_flashinfer_merge_state():
    """Patch flashinfer's cascade merge_state to chunk heads for num_heads > 64."""
    from flashinfer.cascade import get_cascade_module

    cascade_mod = get_cascade_module()
    if getattr(cascade_mod, "_glm_patched", False):
        return
    cascade_mod._glm_patched = True

    _orig = cascade_mod.merge_state

    def patched_merge(v_a, s_a, v_b, s_b, v_merged, s_merged):
        num_heads = v_a.shape[1]
        if num_heads <= _FLASHINFER_MAX_HEADS:
            _orig(v_a, s_a, v_b, s_b, v_merged, s_merged)
            return
        # Fold head dim into batch: (B, 96, D) -> (B*2, 48, D) stays ≤64.
        # All inputs/outputs are contiguous, so reshape is a zero-copy view.
        batch, head_dim = v_a.shape[0], v_a.shape[-1]
        factor = (num_heads + _FLASHINFER_MAX_HEADS - 1) // _FLASHINFER_MAX_HEADS
        new_heads = num_heads // factor
        _orig(
            v_a.view(batch * factor, new_heads, head_dim),
            s_a.view(batch * factor, new_heads),
            v_b.view(batch * factor, new_heads, head_dim),
            s_b.view(batch * factor, new_heads),
            v_merged.view(batch * factor, new_heads, head_dim),
            s_merged.view(batch * factor, new_heads),
        )

    cascade_mod.merge_state = patched_merge


class mlp(nn.Module):
    def __init__(self, config, layer_idx: int, device="cpu", intermediate_size=None):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = intermediate_size if intermediate_size is not None else config.intermediate_size
        self.layer_idx = layer_idx
        self.device = device

        self.gate_proj: nn.Linear = None
        self.up_proj: nn.Linear = None
        self.down_proj: nn.Linear = None

        self.act_fn = ACT2FN[config.hidden_act]
        self._gate_up_fused = False

    def init_parameters(self, hf_mlp):
        self.gate_proj = hf_mlp.gate_proj.to(self.device)
        self.up_proj = hf_mlp.up_proj.to(self.device)
        self.down_proj = hf_mlp.down_proj.to(self.device)

    def fuse_gate_up_weights(self):
        """
        In-place gate+up weight fusion. Memory-neutral.
        BEFORE: gate_proj.weight (I, H) + up_proj.weight (I, H)
        AFTER:  gate_proj.weight (2I, H) + up_proj.weight = None
        Reduces mlp forward from 3 F.linear → 2 F.linear (33% fewer kernel launches).
        """
        if self._gate_up_fused:
            return
        gate_w = self.gate_proj.weight.data
        up_w = self.up_proj.weight.data
        interm = gate_w.shape[0]

        fused = torch.cat([gate_w, up_w], dim=0)
        fused_bias = None
        if self.gate_proj.bias is not None and self.up_proj.bias is not None:
            fused_bias = torch.cat([self.gate_proj.bias.data, self.up_proj.bias.data], dim=0)
        elif self.gate_proj.bias is not None:
            fused_bias = torch.cat([self.gate_proj.bias.data, torch.zeros(interm, device=gate_w.device, dtype=gate_w.dtype)], dim=0)
        elif self.up_proj.bias is not None:
            fused_bias = torch.cat([torch.zeros(interm, device=gate_w.device, dtype=gate_w.dtype), self.up_proj.bias.data], dim=0)

        self.up_proj.weight = None
        self.up_proj.bias = None
        self.gate_proj.weight = torch.nn.Parameter(fused, requires_grad=False)
        if fused_bias is not None:
            self.gate_proj.bias = torch.nn.Parameter(fused_bias, requires_grad=False)
        self._gate_up_fused = True

    def forward(self, x):
        if self._gate_up_fused:
            gate_up = F.linear(x, self.gate_proj.weight, self.gate_proj.bias)
            gate, up = gate_up.chunk(2, dim=-1)
            return F.linear(F.silu(gate) * up, self.down_proj.weight, self.down_proj.bias)
        else:
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class topk_router(nn.Module):
    def __init__(self, config, device="cpu"):
        super().__init__()
        self.config = config
        self.device = device
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.routed_scaling_factor = config.routed_scaling_factor
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob

        self.weight: nn.Parameter = None
        self.e_score_correction_bias: torch.Tensor = None

    def init_parameters(self, hf_router: Glm4MoeTopkRouter):
        self.weight = nn.Parameter(hf_router.weight.data.to(self.device))
        self.e_score_correction_bias = hf_router.e_score_correction_bias.data.clone().to(self.device)

    @torch.no_grad()
    def get_topk_indices(self, scores):
        scores_for_choice = scores.view(-1, self.n_routed_experts) + self.e_score_correction_bias.unsqueeze(0)
        group_scores = (
            scores_for_choice.view(-1, self.n_group, self.n_routed_experts // self.n_group)
            .topk(2, dim=-1)[0]
            .sum(dim=-1)
        )
        group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(-1, self.n_group, self.n_routed_experts // self.n_group)
            .reshape(-1, self.n_routed_experts)
        )
        scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), 0.0)
        topk_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        return topk_indices

    def forward(self, hidden_states):
        hidden_states = hidden_states.view(-1, self.config.hidden_size)
        router_logits = F.linear(hidden_states.type(torch.float32), self.weight.type(torch.float32))
        scores = router_logits.sigmoid()
        topk_indices = self.get_topk_indices(scores)
        topk_weights = scores.gather(1, topk_indices)
        if self.norm_topk_prob:
            denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
            topk_weights /= denominator
        topk_weights = topk_weights * self.routed_scaling_factor
        return topk_indices, topk_weights


class moe(nn.Module):
    def __init__(self, config, layer_idx: int, device="cpu", parallel_devices=None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.device = device
        self.parallel_devices = parallel_devices if parallel_devices is not None else [device]
        self.num_devices = len(self.parallel_devices)
        self.n_routed_experts = config.n_routed_experts
        self.experts_per_device = self.n_routed_experts // self.num_devices

        self.gate = topk_router(config, device)
        self.experts = nn.ModuleList([
            mlp(config, layer_idx, device, intermediate_size=config.moe_intermediate_size)
            for _ in range(self.n_routed_experts)
        ])
        self.shared_experts = mlp(
            config, layer_idx, device,
            intermediate_size=config.moe_intermediate_size * config.n_shared_experts
        )
        self._stacked = False

    def _ensure_stacked(self):
        if self._stacked:
            return
        self._w1_stack, self._w2_stack, self._b1_stack, self._b2_stack = \
            _stack_and_free(self)
        self._expert_maps = _build_expert_maps(
            self.num_devices, self.experts_per_device, self.n_routed_experts)
        for di, dev in enumerate(self.parallel_devices):
            self._expert_maps[di] = self._expert_maps[di].to(dev)
        self._stacked = True

    def init_parameters(self, hf_moe):
        self.gate.init_parameters(hf_moe.gate)
        self.shared_experts.init_parameters(hf_moe.shared_experts)
        for expert_idx, hf_expert in enumerate(hf_moe.experts):
            dev_idx = expert_idx // self.experts_per_device
            dev = self.parallel_devices[dev_idx]
            self.experts[expert_idx].gate_proj = hf_expert.gate_proj.to(dev)
            self.experts[expert_idx].up_proj = hf_expert.up_proj.to(dev)
            self.experts[expert_idx].down_proj = hf_expert.down_proj.to(dev)
            self.experts[expert_idx].device = dev
            self.experts[expert_idx].fuse_gate_up_weights()
        self.shared_experts.fuse_gate_up_weights()

    def forward(self, hidden_states):
        residuals = hidden_states
        orig_shape = hidden_states.shape

        topk_ids, topk_weights = self.gate(hidden_states)
        x_flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        M, top_k = topk_ids.shape

        if not self._stacked:
            self._ensure_stacked()

        decode_limit = self.n_routed_experts // 2
        is_decode = (M * top_k) <= decode_limit

        if is_decode:
            result = decode_forward(
                x_flat, topk_ids, topk_weights,
                self._w1_stack, self._w2_stack,
                self._b1_stack, self._b2_stack, self._expert_maps,
                self.parallel_devices, self.device, self.shared_experts,
            )
        else:
            result = prefill_forward(
                x_flat, topk_ids, topk_weights,
                self._w1_stack, self._w2_stack,
                self._b1_stack, self._b2_stack,
                self.parallel_devices, self.device, self.shared_experts,
            )

        sh = self.shared_experts(
            residuals.reshape(-1, residuals.shape[-1])
        )
        return (result + sh).view(*orig_shape)


class attention(nn.Module):
    def __init__(self, config, layer_idx: int, device="cpu"):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.device = device
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.hidden_size = config.hidden_size

        self.head_dim = getattr(config, "head_dim", self.hidden_size // self.num_attention_heads)
        self.num_key_value_groups = self.num_attention_heads // self.num_key_value_heads
        self.scaling = self.head_dim**-0.5

        self.q_proj: nn.Linear = None
        self.k_proj: nn.Linear = None
        self.v_proj: nn.Linear = None
        self.o_proj: nn.Linear = None

    def init_parameters(self, hf_attention: Glm4MoeAttention):
        self.q_proj = hf_attention.q_proj.to(self.device)
        self.k_proj = hf_attention.k_proj.to(self.device)
        self.v_proj = hf_attention.v_proj.to(self.device)
        self.o_proj = hf_attention.o_proj.to(self.device)

    def prefill(
        self,
        hidden_states: torch.Tensor,
        past_key_value: FullCache = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        req_id: int = 0
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:

        prefill_length = hidden_states.size(1)

        query_states = self.q_proj(hidden_states).view(1, prefill_length, self.num_attention_heads, self.head_dim).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(1, prefill_length, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(1, prefill_length, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        attn_output = past_key_value.prefill(query_states, key_states, value_states, req_id, self.layer_idx)
        attn_output = self.o_proj(attn_output)
        return attn_output

    def decode(
        self,
        hidden_states: torch.Tensor,
        past_key_value: FullCache = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:

        query_states = self.q_proj(hidden_states).view(-1, self.num_attention_heads, 1, self.head_dim)
        key_states = self.k_proj(hidden_states).view(-1, self.num_key_value_heads, 1, self.head_dim)
        value_states = self.v_proj(hidden_states).view(-1, self.num_key_value_heads, 1, self.head_dim)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        attn_output = past_key_value.decode(query_states, key_states, value_states, self.layer_idx)
        attn_output = self.o_proj(attn_output)

        return attn_output


class decoder(nn.Module):
    def __init__(self, config: Glm4MoeConfig, layer_idx: int, device="cpu", parallel_devices=None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.device = device

        self.attention = attention(self.config, self.layer_idx, self.device)

        self.is_moe = layer_idx >= config.first_k_dense_replace
        if self.is_moe:
            self.mlp = moe(self.config, self.layer_idx, self.device, parallel_devices)
        else:
            self.mlp = mlp(self.config, self.layer_idx, self.device)

        self.input_layernorm: Glm4MoeRMSNorm = None
        self.post_attention_layernorm: Glm4MoeRMSNorm = None

        self.chunk = 4096

    def init_parameters(self, hf_decoder: Glm4MoeDecoderLayer):
        self.attention.init_parameters(hf_decoder.self_attn)
        self.mlp.init_parameters(hf_decoder.mlp)
        # Fuse gate+up for dense layers too (L0)
        if not self.is_moe:
            self.mlp.fuse_gate_up_weights()

        self.input_layernorm = hf_decoder.input_layernorm.to(self.device)
        self.post_attention_layernorm = hf_decoder.post_attention_layernorm.to(self.device)

    def prefill(
        self,
        hidden_states: torch.Tensor,
        past_key_value: FullCache = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        req_id: int = 0
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.attention.prefill(hidden_states, past_key_value, position_embeddings, req_id)
        hidden_states = residual + hidden_states

        for block_idx in range(math.ceil(hidden_states.size(-2) / self.chunk)):
            start = self.chunk * block_idx
            end = min(hidden_states.size(-2), self.chunk * (block_idx + 1))
            residual = self.post_attention_layernorm(hidden_states[:, start:end, :])
            residual = self.mlp(residual)
            hidden_states[:, start:end, :].add_(residual)

        return hidden_states

    def decode(
        self,
        hidden_states: torch.Tensor,
        past_key_value: FullCache = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.attention.decode(hidden_states, past_key_value, position_embeddings)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class glm4_5(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.model_name = config.model_name
        self.my_config = config
        self.config = Glm4MoeConfig.from_pretrained(config.model_path)
        self.device = self.my_config.main_device
        self.dtype = self.my_config.dtype
        self.parallel_devices = self.my_config.parallel_devices

        self.eos_token_id = [self.config.eos_token_id] if isinstance(self.config.eos_token_id, int) else (list(self.config.eos_token_id) if self.config.eos_token_id is not None else [])

        if self.my_config.sparse == "full":
            self.past_key_values = FullCache(self.config, self.my_config)
        elif self.my_config.sparse == "block":
            self.past_key_values = BlockCache(self.config, self.my_config)
        elif self.my_config.sparse == "mosaic":
            self.past_key_values = MosaicCache(self.config, self.my_config)
        else:
            raise NotImplementedError(f"Sparse attention type {self.my_config.sparse} not supported.")

        _patch_flashinfer_merge_state()

        self.embed_tokens: nn.Embedding = None
        self.layers = nn.ModuleList(
            [decoder(self.config, layer_idx, self.device, self.parallel_devices) for layer_idx in range(self.config.num_hidden_layers)]
        )
        self.norm: Glm4MoeRMSNorm = None
        self.rotary_emb: Glm4MoeRotaryEmbedding = None
        self.lm_head: nn.Linear = None

        self.position_embeddings = None
        self.cos, self.sin = None, None
        self.init_parameters()

    def init_parameters(self):
        from transformers import logging as hf_logging
        hf_logging.set_verbosity_error()
        hf_model = Glm4MoeForCausalLM.from_pretrained(self.my_config.model_path, torch_dtype=self.dtype)
        hf_logging.set_verbosity_warning()

        self.embed_tokens = hf_model.model.embed_tokens.to(self.device)
        for layer_idx, hf_layer in enumerate(hf_model.model.layers):
            self.layers[layer_idx].init_parameters(hf_layer)

        self.norm = hf_model.model.norm.to(self.device)
        self.rotary_emb = hf_model.model.rotary_emb.to(self.device)
        self.lm_head = hf_model.lm_head.to(self.device)

        position_ids = torch.arange(0, self.my_config.max_context_len + self.my_config.max_gen_len, device=self.device).unsqueeze(0)
        self.position_embeddings = self.rotary_emb(torch.zeros(0, dtype=self.dtype, device=self.device), position_ids)
        self.cos, self.sin = self.position_embeddings[0].squeeze(0), self.position_embeddings[1].squeeze(0)

    @torch.inference_mode()
    def prefill(self, input_ids: torch.LongTensor = None, req_id=0):
        prefill_length = input_ids.shape[1]
        self.past_key_values.update(prefill_length, req_id)

        hidden_states = self.embed_tokens(input_ids)
        cos, sin = self.cos[:prefill_length, :].unsqueeze(0), self.sin[:prefill_length, :].unsqueeze(0)
        for layer_idx, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            hidden_states = decoder_layer.prefill(
                hidden_states,
                past_key_value=self.past_key_values,
                position_embeddings=(cos, sin),
                req_id=req_id
            )
        hidden_states = self.norm(hidden_states)
        logits = self.lm_head(hidden_states[:, -1:, :])
        return logits

    @torch.inference_mode()
    def decode(self, input_ids: torch.LongTensor = None):
        self.past_key_values.update(input_ids.shape[1], -1)

        hidden_states = self.embed_tokens(input_ids)
        position_ids = self.past_key_values.get_seq_length() - 1
        cos, sin = self.cos[position_ids, :].unsqueeze(1), self.sin[position_ids, :].unsqueeze(1)
        for layer_idx, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            hidden_states = decoder_layer.decode(
                hidden_states,
                past_key_value=self.past_key_values,
                position_embeddings=(cos, sin)
            )

        hidden_states = self.norm(hidden_states)
        logits = self.lm_head(hidden_states[:, -1:, :])
        return logits

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.LongTensor,
        max_tokens: int = 128,
        verbose: bool = False,
        eos_token_id: List = None
    ):

        if eos_token_id is not None:
            self.eos_token_id.extend(eos_token_id)

        assert(input_ids.shape[0] == 1)

        generated = []
        prefill_length = input_ids.shape[1]
        self.past_key_values.clear()

        torch.cuda.synchronize()
        if verbose:
            t1 = time.time()

        logits = self.prefill(input_ids=input_ids, req_id=0)

        torch.cuda.synchronize()
        if verbose:
            t2 = time.time()

        for _ in range(max_tokens):
            input_ids = logits.argmax(dim=-1)
            logits = self.decode(input_ids=input_ids)
            generated.append(input_ids[0].item())

            if input_ids[0].item() in self.eos_token_id:
                break

        if verbose:
            torch.cuda.synchronize()
            t3 = time.time()
            print("\033[94m[INFO] Prefill {} tokens\033[0m".format(prefill_length))
            print("\033[94m[INFO] Generate {} tokens\033[0m".format(len(generated)))
            print("\033[94m[INFO] Prefill Latency {:.2f} ms/token\033[0m".format(1000 * (t2 - t1) / prefill_length))
            print("\033[94m[INFO] Decoding Latency {:.2f} ms/token\033[0m".format(1000 * (t3 - t2) / len(generated)))

        return [generated]

    @torch.inference_mode()
    def batch_generate(
        self,
        input_ids: list[torch.LongTensor],
        max_tokens: int = 128,
        verbose: bool = False
    ):

        bsz = len(input_ids)
        prefill_lengths = [ids.shape[1] for ids in input_ids]
        generated = []
        logits = []
        self.past_key_values.clear()

        torch.cuda.synchronize()
        if verbose:
            t1 = time.time()

        for req_id, ids in enumerate(input_ids):
            logits.append(self.prefill(input_ids=ids, req_id=req_id))

        torch.cuda.synchronize()
        if verbose:
            t2 = time.time()

        logits = torch.cat(logits, dim=0)
        for _ in range(max_tokens):
            input_ids = logits.argmax(dim=-1)
            logits = self.decode(input_ids=input_ids)
            generated.append(input_ids)

        if verbose:
            torch.cuda.synchronize()
            t3 = time.time()
            print("\033[94m[INFO] Total Prefill {} tokens\033[0m".format(sum(prefill_lengths)))
            print("\033[94m[INFO] Total Generate {} tokens\033[0m".format(len(generated) * bsz))
            print("\033[94m[INFO] Prefill Latency {:.2f} ms/token\033[0m".format(1000 * (t2 - t1) / sum(prefill_lengths)))
            print("\033[94m[INFO] Decoding Latency {:.2f} ms/token\033[0m".format(1000 * (t3 - t2) / len(generated) / bsz))

        return torch.cat(generated, dim=1).cpu().tolist()
