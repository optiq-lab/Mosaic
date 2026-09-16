from transformers import LlamaForCausalLM, LlamaConfig
import torch
import torch.nn as nn
from transformers.models.llama.modeling_llama import LlamaRMSNorm, ACT2FN, LlamaMLP, LlamaAttention, LlamaDecoderLayer, LlamaRotaryEmbedding
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
from mosaic.model.cache import FullCache, BlockCache, MosaicCache
from mosaic.utils.cogfig import Config
import time
import math
from typing import List, Optional, Tuple



class mlp(nn.Module):
    def __init__(self, config, layer_idx: int, device="cpu"):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.layer_idx = layer_idx
        self.device = device

        self.gate_proj: nn.Linear = None
        self.up_proj: nn.Linear = None
        self.down_proj: nn.Linear = None

        self.act_fn = ACT2FN[config.hidden_act]

    def init_parameters(self, hf_mlp: LlamaMLP):
        self.gate_proj = hf_mlp.gate_proj.to(self.device)
        self.up_proj = hf_mlp.up_proj.to(self.device)
        self.down_proj = hf_mlp.down_proj.to(self.device)

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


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

        self.q_proj: nn.Linear = None
        self.k_proj: nn.Linear = None
        self.v_proj: nn.Linear = None
        self.o_proj: nn.Linear = None

    def init_parameters(self, hf_attention: LlamaAttention):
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

        # QKV Project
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
    def __init__(self, config: LlamaConfig, layer_idx: int, device="cpu"):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.device = device

        self.attention = attention(self.config, self.layer_idx, self.device)
        self.mlp = mlp(self.config, self.layer_idx, self.device)

        self.input_layernorm: LlamaRMSNorm = None
        self.post_attention_layernorm: LlamaRMSNorm = None

        self.chunk = 4096

    def init_parameters(self, hf_decoder: LlamaDecoderLayer):
        self.attention.init_parameters(hf_decoder.self_attn)
        self.mlp.init_parameters(hf_decoder.mlp)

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

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class llama(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.model_name = config.model_name
        self.my_config = config
        self.config = LlamaConfig.from_pretrained(config.model_path)
        self.device = self.my_config.main_device
        self.dtype = self.my_config.dtype

        self.eos_token_id = [self.config.eos_token_id] if isinstance(self.config.eos_token_id, int) else (list(self.config.eos_token_id) if self.config.eos_token_id is not None else [])

        if self.my_config.sparse == "full":
            self.past_key_values = FullCache(self.config, self.my_config)
        elif self.my_config.sparse == "block":
            self.past_key_values = BlockCache(self.config, self.my_config)
        elif self.my_config.sparse == "mosaic":
            self.past_key_values = MosaicCache(self.config, self.my_config)
        else:
            raise NotImplementedError(f"Sparse attention type {self.my_config.sparse} not supported.")

        self.embed_tokens: nn.Embedding = None
        self.layers = nn.ModuleList(
            [decoder(self.config, layer_idx, self.device) for layer_idx in range(self.config.num_hidden_layers)]
        )
        self.norm: LlamaRMSNorm = None
        self.rotary_emb: LlamaRotaryEmbedding = None
        self.lm_head: nn.Linear = None

        self.position_embeddings = None
        self.cos, self.sin = None, None
        self.init_parameters()


    def init_parameters(self):
        hf_model = LlamaForCausalLM.from_pretrained(self.my_config.model_path, torch_dtype=self.dtype)

        self.embed_tokens = hf_model.model.embed_tokens.to(self.device)
        for layer_idx, hf_layer in enumerate(hf_model.model.layers):
            self.layers[layer_idx].init_parameters(hf_layer)

        self.norm = hf_model.model.norm.to(self.device)
        self.rotary_emb = hf_model.model.rotary_emb.to(self.device)
        self.lm_head = hf_model.lm_head.to(self.device)

        position_ids =  torch.arange(0, self.my_config.max_context_len + self.my_config.max_gen_len, device=self.device).unsqueeze(0)
        self.position_embeddings = self.rotary_emb(torch.zeros(0, dtype=self.dtype, device=self.device), position_ids)
        # [cos, sin]: [self.max_context_len + self.max_gen_len, self.head_dim]
        self.cos, self.sin = self.position_embeddings[0].squeeze(0), self.position_embeddings[1].squeeze(0)

    @torch.inference_mode()
    def prefill(self, input_ids: torch.LongTensor = None, req_id = 0):
        # prefill layers (Prefill: if req_id >= 0 and decode: if req_id == -1)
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
        # decoder layers (Prefill: if req_id >= 0 and decode: if req_id == -1)
        self.past_key_values.update(input_ids.shape[1], -1)

        hidden_states = self.embed_tokens(input_ids)
        position_ids = self.past_key_values.get_seq_length() - 1
        cos, sin = self.cos[position_ids, :].unsqueeze(1), self.sin[position_ids, :].unsqueeze(1)
        tt = 0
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

        # === 1) Prefill ===
        for req_id, ids in enumerate(input_ids):
            logits.append(self.prefill(input_ids=ids, req_id=req_id))

        torch.cuda.synchronize()
        if verbose:
            t2 = time.time()

        # === 2) Decode ===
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
