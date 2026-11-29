# SPDX-License-Identifier: Apache-2.0
"""Hugging Face ``transformers`` implementation of raon-1-nano.

Architecture (released 3.1B checkpoint): 24 decoder layers on a 4-stream Raon_mHC residual,
18 Raon Delta Attention (RDA) layers + 6 NoPE gated Multi-head Latent Attention (MLA) layers,
a dense SiLU-gated MLP in every layer, a per-layer embedding (PLE, layout version 2) added after
each layer's MLP, and an output head tied to the input embedding.

Every equation follows the training implementation's plain-PyTorch reference:

* Raon_mHC selector, attention softmax, RDA gates and the RDA recurrent state are computed in fp32;
  GEMM activations live in the model dtype.
* RDA prefill/decode use a pure-PyTorch recurrence; no custom kernel package is required.
* The parameter names are the release checkpoint's tensor names.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, ClassVar

import torch
import torch.nn.functional as F
from torch import nn
from transformers import initialization as init
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import logging

from .configuration_raon1_nano import Raon1NanoConfig

logger = logging.get_logger(__name__)


# ---------------------------------------------------------------------------------------------
# primitives
# ---------------------------------------------------------------------------------------------
class Raon1NanoRMSNorm(nn.Module):
    """RMSNorm with fp32 statistics, plain (non zero-centered) gamma, no bias."""

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, hidden: torch.Tensor, *, keep_fp32: bool = False) -> torch.Tensor:
        value = hidden.float()
        normed = (
            value
            * torch.rsqrt(value.pow(2).mean(-1, keepdim=True) + self.eps)
            * self.weight.float()
        )
        return normed if keep_fp32 else normed.to(hidden.dtype)

    def extra_repr(self) -> str:
        return f"{tuple(self.weight.shape)}, eps={self.eps}"


def helmert_basis(n: int) -> torch.Tensor:
    """Orthonormal ``Q`` in ``R^{n x (n-1)}`` with ``Q^T Q = I`` and ``Q^T 1 = 0``."""
    q = torch.zeros(n, n - 1, dtype=torch.float32)
    for k in range(1, n):
        q[:k, k - 1] = 1.0
        q[k, k - 1] = -float(k)
        q[:, k - 1] /= math.sqrt(k * (k + 1.0))
    return q


_RAON_MHC_CONSTANTS: dict[
    tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
] = {}


def _raon_mhc_constants(
    n: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(helmert Q [n, n-1], I [n, n], B = (I + 11^T/n)/2 [n, n])`` in fp32 on ``device``.

    Built on demand instead of as module buffers: ``from_pretrained`` materialises non-persistent buffers
    on the meta device without values. Created outside inference mode so a later autograd forward can
    reuse constants first built under ``torch.inference_mode()``.
    """
    key = (n, device)
    if key not in _RAON_MHC_CONSTANTS:
        with torch.inference_mode(False):
            _RAON_MHC_CONSTANTS[key] = _build_raon_mhc_constants(n, device)
    return _RAON_MHC_CONSTANTS[key]


def _build_raon_mhc_constants(
    n: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    eye = torch.eye(n, dtype=torch.float32, device=device)
    return (
        helmert_basis(n).to(device),
        eye,
        0.5 * (eye + torch.full_like(eye, 1.0 / n)),
    )


# ---------------------------------------------------------------------------------------------
# Raon_mHC multi-stream residual
# ---------------------------------------------------------------------------------------------
class RaonMHCStreamMix(nn.Module):
    """The ``res.*`` parameters of one Raon_mHC site: the stream-to-stream residual chart."""

    def __init__(self, num_streams: int, hidden_size: int) -> None:
        super().__init__()
        m = (num_streams - 1) ** 2
        self.phi_z = nn.Parameter(torch.zeros(m, num_streams * hidden_size))
        self.alpha_z = nn.Parameter(torch.ones(()))
        self.b_z = nn.Parameter(torch.zeros(m))
        self.eta = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def forward(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.phi_z, self.alpha_z, self.b_z, self.eta


class RaonMHC(nn.Module):
    """One Raon_mHC site (attention or MLP): selects the branch input from the streams and writes back.

    ``route`` returns fp32 coefficients ``h_pre [N, n]``, ``h_post [N, n]`` and ``h_res [N, n, n]``
    for ``N = batch*seq`` rows (Raon_mHC chart:
    ``E = Q Z Q^T``, ``rho = max(0, max(-E/B))``, ``Phi = B + E/(1+rho)``, ``H = (1-gamma) I + gamma Phi``
    with ``B = (I + 11^T/n)/2`` and ``gamma = sigmoid(eta)``).
    """

    def __init__(self, config: Raon1NanoConfig) -> None:
        super().__init__()
        n, c = config.raon_mhc_streams, config.hidden_size
        self.num_streams = n
        self.eps = config.raon_mhc_selector_eps
        self.post_factor = config.raon_mhc_post_factor
        self.phi_pre = nn.Parameter(torch.zeros(n, n * c))
        self.phi_post = nn.Parameter(torch.zeros(n, n * c))
        self.alpha_pre = nn.Parameter(torch.ones(()))
        self.alpha_post = nn.Parameter(torch.ones(()))
        self.b_pre = nn.Parameter(torch.zeros(n))
        self.b_post = nn.Parameter(torch.zeros(n))
        self.res = RaonMHCStreamMix(n, c)

    def route(
        self, stream: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self(stream)

    def forward(
        self, stream: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        phi_z, alpha_z, b_z, eta = self.res()
        n = self.num_streams
        rows = stream.shape[0] * stream.shape[1]
        flat = stream.reshape(rows, n * stream.shape[-1])
        weight = torch.cat([self.phi_pre, self.phi_post, phi_z], dim=0)
        # RMS scale applied AFTER the (model-dtype) selector GEMM, as in training.
        inv = torch.rsqrt(flat.float().pow(2).mean(-1, keepdim=True) + self.eps)
        z = F.linear(flat, weight.to(flat.dtype)).float() * inv
        t_pre = self.alpha_pre.float() * z[:, :n] + self.b_pre.float()
        t_post = self.alpha_post.float() * z[:, n : 2 * n] + self.b_post.float()
        t_z = alpha_z.float() * z[:, 2 * n :] + b_z.float()
        h_pre = torch.sigmoid(t_pre)
        h_post = self.post_factor * torch.sigmoid(t_post)
        nm = n - 1
        helmert, eye, chart_b = _raon_mhc_constants(n, z.device)
        e = torch.einsum("im,bmk,jk->bij", helmert, t_z.reshape(rows, nm, nm), helmert)
        rho = (-e / chart_b).amax(dim=(-2, -1)).clamp_min(0.0)
        phi = chart_b + e / (1.0 + rho)[:, None, None]
        gamma = torch.sigmoid(eta.float())
        h_res = (1.0 - gamma) * eye + gamma * phi
        return h_pre, h_post, h_res

    @staticmethod
    def aggregate(
        stream_f32: torch.Tensor, h_pre: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        """``[N, n, C]`` fp32 streams -> ``[N, C]`` branch input in the model dtype."""
        return torch.einsum("bn,bnc->bc", h_pre, stream_f32).to(dtype)

    @staticmethod
    def mix(
        stream_f32: torch.Tensor,
        branch_out: torch.Tensor,
        h_post: torch.Tensor,
        h_res: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Residual mixing plus the branch write-back, rounded once to the model dtype."""
        mixed = torch.einsum("bij,bjc->bic", h_res, stream_f32)
        return (mixed + h_post.unsqueeze(-1) * branch_out.float().unsqueeze(1)).to(
            dtype
        )


# ---------------------------------------------------------------------------------------------
# RDA (Raon Delta Attention)
# ---------------------------------------------------------------------------------------------
class Raon1NanoShortConv(nn.Module):
    """Depthwise causal conv (no bias) whose weight is stored squeezed as ``[channels, kernel]``."""

    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(channels, kernel_size))
        self.kernel_size = kernel_size

    def forward(
        self, x: torch.Tensor, state: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``x [B, T, C]`` raw rows -> silu(conv) ``[B, T, C]`` in x's dtype, plus the new raw window ``[B, C, K-1]``."""
        channels = x.shape[-1]
        k = self.kernel_size
        signal = x.transpose(1, 2)  # [B, C, T]
        padded = (
            F.pad(signal, (k - 1, 0))
            if state is None
            else torch.cat([state.to(signal.dtype), signal], dim=-1)
        )
        # fp32 accumulation and silu, one rounding on the output (causal_conv1d semantics).
        out = F.conv1d(
            padded.float(), self.weight.float().unsqueeze(1), groups=channels
        )
        new_state = padded[..., -(k - 1) :]
        return F.silu(out).to(x.dtype).transpose(1, 2), new_state


def torch_recurrent_rda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """V-first delta rule, token serial, fp32 state ``[B, H, V, K]``. Reference for the fused kernels.

    ``q/k/v [B, T, H, D]`` (q already l2-normalised and scaled, k l2-normalised), ``log_alpha [B, T, H, K]``
    fp32 log decay, ``beta [B, T, H]``. Returns ``out [B, T, H, V]`` in v's dtype and the final state.
    """
    batch, seq, heads, key_dim = k.shape
    value_dim = v.shape[-1]
    if state is None:
        state = torch.zeros(
            batch, heads, value_dim, key_dim, dtype=torch.float32, device=q.device
        )
    else:
        state = state.float()
    out = torch.empty(
        batch, seq, heads, value_dim, dtype=torch.float32, device=q.device
    )
    qf, kf, vf, bf = q.float(), k.float(), v.float(), beta.float()
    for t in range(seq):
        state = state * torch.exp(log_alpha[:, t]).unsqueeze(-2)
        predicted = torch.einsum("bhvk,bhk->bhv", state, kf[:, t])
        error = vf[:, t] - predicted
        state = state + bf[:, t][..., None, None] * torch.einsum(
            "bhv,bhk->bhvk", error, kf[:, t]
        )
        out[:, t] = torch.einsum("bhvk,bhk->bhv", state, qf[:, t])
    return out.to(v.dtype), state


class Raon1NanoRDA(nn.Module):
    """Raon Delta Attention layer: gated delta-rule linear attention with short convolutions and a write gate."""

    def __init__(self, config: Raon1NanoConfig) -> None:
        super().__init__()
        hidden = config.hidden_size
        self.num_heads = config.rda_num_heads
        self.head_dim = config.rda_head_dim
        self.proj_size = self.num_heads * self.head_dim
        self.gate_lower_bound = config.rda_gate_lower_bound
        self.norm_eps = config.rms_norm_eps
        kernel = config.rda_conv_kernel_size
        self.q_proj = nn.Linear(hidden, self.proj_size, bias=False)
        self.k_proj = nn.Linear(hidden, self.proj_size, bias=False)
        self.v_proj = nn.Linear(hidden, self.proj_size, bias=False)
        self.q_conv1d = Raon1NanoShortConv(self.proj_size, kernel)
        self.k_conv1d = Raon1NanoShortConv(self.proj_size, kernel)
        self.v_conv1d = Raon1NanoShortConv(self.proj_size, kernel)
        self.f_a_proj = nn.Linear(hidden, config.rda_decay_rank, bias=False)
        self.f_b_proj = nn.Linear(config.rda_decay_rank, self.proj_size, bias=False)
        self.b_proj = nn.Linear(hidden, self.num_heads, bias=False)
        self.rda_w_proj = nn.Linear(hidden, self.num_heads, bias=False)
        self.g_proj = nn.Linear(hidden, self.proj_size, bias=False)
        self.A_log = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.zeros(self.proj_size, dtype=torch.float32))
        self.o_norm = Raon1NanoRMSNorm(self.head_dim, config.rms_norm_eps)
        self.o_proj = nn.Linear(self.proj_size, hidden, bias=False)

    def forward(
        self,
        hidden: torch.Tensor,
        cache: Raon1NanoDynamicCache | None,
        layer_idx: int,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, seq, _ = hidden.shape
        dtype = hidden.dtype
        if token_mask is not None:
            # Left padding: padded rows must not enter the conv window or the recurrence.
            hidden = hidden * token_mask[..., None].to(dtype)
        q = self.q_proj(hidden)
        k = self.k_proj(hidden)
        v = self.v_proj(hidden)
        gate = self.g_proj(hidden)
        beta_raw = self.b_proj(hidden)
        rda_delta = self.rda_w_proj(hidden)
        decay_raw = self.f_b_proj(self.f_a_proj(hidden))

        conv_state = cache.conv_states[layer_idx] if cache is not None else None
        q_hist = k_hist = v_hist = None
        if conv_state is not None:
            q_hist, k_hist, v_hist = conv_state.split(self.proj_size, dim=1)
        q, q_hist = self.q_conv1d(q, q_hist)
        k, k_hist = self.k_conv1d(k, k_hist)
        v, v_hist = self.v_conv1d(v, v_hist)
        if cache is not None:
            cache.conv_states[layer_idx] = torch.cat([q_hist, k_hist, v_hist], dim=1)

        q = q.reshape(batch, seq, self.num_heads, self.head_dim)
        k = k.reshape(batch, seq, self.num_heads, self.head_dim)
        v = v.reshape(batch, seq, self.num_heads, self.head_dim)
        # _prepare_after_conv: l2-normalise q/k in fp32 (eps 1e-6), scale q by key_dim**-0.5.
        q = F.normalize(q.float(), dim=-1, eps=1e-6).to(dtype) * (self.head_dim**-0.5)
        k = F.normalize(k.float(), dim=-1, eps=1e-6).to(dtype)
        # Log decay (per-head scale, lower bound): fp32.
        decay = decay_raw.float().reshape(
            batch, seq, self.num_heads, self.head_dim
        ) + self.dt_bias.float().reshape(self.num_heads, self.head_dim)
        scaled = torch.exp(self.A_log.float())[None, None, :, None] * decay
        log_alpha = (
            -F.softplus(scaled)
            if self.gate_lower_bound is None
            else self.gate_lower_bound * torch.sigmoid(scaled)
        )
        beta = torch.sigmoid(beta_raw.float()).to(dtype)
        # RDA: write gate sigmoid(beta+delta), erase gate sigmoid(beta); realised as a fp32 value scale.
        ratio = torch.exp(
            F.logsigmoid(beta_raw.float() + rda_delta.float())
            - F.logsigmoid(beta_raw.float())
        )
        v = (v.float() * ratio.unsqueeze(-1)).to(dtype)

        recurrent_state = (
            cache.recurrent_states[layer_idx] if cache is not None else None
        )
        out, final_state = self._core(
            q, k, v, log_alpha.contiguous(), beta, recurrent_state
        )
        if cache is not None:
            cache.recurrent_states[layer_idx] = final_state
        # Per-head RMSNorm then sigmoid output gate, both in fp32, one rounding.
        normed = self.o_norm(out.reshape(-1, self.head_dim), keep_fp32=True)
        gated = (normed * torch.sigmoid(gate.float().reshape(-1, self.head_dim))).to(
            dtype
        )
        return self.o_proj(gated.reshape(batch, seq, self.proj_size))

    def _core(self, q, k, v, log_alpha, beta, state):
        return torch_recurrent_rda(q, k, v, log_alpha, beta, state)


# ---------------------------------------------------------------------------------------------
# NoPE gated MLA
# ---------------------------------------------------------------------------------------------
class Raon1NanoMLA(nn.Module):
    """Multi-head latent attention without positional encoding and with a sigmoid output gate.

    The 64 "rope" channels are never rotated: they are extra key/query channels shared across heads
    (``k_pe`` is expanded over heads), so scores are 192-wide dot products scaled by ``1/sqrt(192)``.
    """

    def __init__(self, config: Raon1NanoConfig) -> None:
        super().__init__()
        hidden = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.qk_nope = config.qk_nope_head_dim
        self.qk_pe = config.qk_rope_head_dim
        self.v_dim = config.v_head_dim
        self.q_head_dim = self.qk_nope + self.qk_pe
        self.kv_lora_rank = config.kv_lora_rank
        self.softmax_scale = self.q_head_dim**-0.5
        self.use_output_gate = config.mla_use_output_gate
        self.q_a_proj = nn.Linear(hidden, config.q_lora_rank, bias=False)
        self.q_a_layernorm = Raon1NanoRMSNorm(
            config.q_lora_rank, config.mla_latent_norm_eps
        )
        self.q_b_proj = nn.Linear(
            config.q_lora_rank, self.num_heads * self.q_head_dim, bias=False
        )
        self.kv_a_proj_with_mqa = nn.Linear(
            hidden, config.kv_lora_rank + self.qk_pe, bias=False
        )
        self.kv_a_layernorm = Raon1NanoRMSNorm(
            config.kv_lora_rank, config.mla_latent_norm_eps
        )
        self.kv_b_proj = nn.Linear(
            config.kv_lora_rank,
            self.num_heads * (self.qk_nope + self.v_dim),
            bias=False,
        )
        if self.use_output_gate:
            self.g_proj = nn.Linear(hidden, self.num_heads * self.v_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.v_dim, hidden, bias=False)

    def forward(
        self,
        hidden: torch.Tensor,
        cache: Raon1NanoDynamicCache | None,
        layer_idx: int,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        batch, seq, _ = hidden.shape
        dtype = hidden.dtype
        q_lat = self.q_a_layernorm(self.q_a_proj(hidden))
        q = self.q_b_proj(q_lat).reshape(batch, seq, self.num_heads, self.q_head_dim)
        kv_full = self.kv_a_proj_with_mqa(hidden)
        kv_lat, k_pe = torch.split(kv_full, [self.kv_lora_rank, self.qk_pe], dim=-1)
        kv = self.kv_b_proj(self.kv_a_layernorm(kv_lat)).reshape(
            batch, seq, self.num_heads, self.qk_nope + self.v_dim
        )
        k_nope, value = torch.split(kv, [self.qk_nope, self.v_dim], dim=-1)
        key = torch.cat(
            [k_nope, k_pe.unsqueeze(2).expand(batch, seq, self.num_heads, self.qk_pe)],
            dim=-1,
        )

        query = q.transpose(1, 2)  # [B, H, T, 192]
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        if cache is not None:
            key, value = cache.update(key, value, layer_idx)
        kv_len = key.shape[2]
        if attention_mask is None and seq > 1 and kv_len != seq:
            # Chunked prefill after cached tokens: explicit causal mask with the cache offset.
            offset = kv_len - seq
            attention_mask = torch.ones(
                seq, kv_len, dtype=torch.bool, device=hidden.device
            ).tril(offset)[None, None]
        context = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            is_causal=attention_mask is None and seq > 1,
            scale=self.softmax_scale,
        )
        context = context.transpose(1, 2).reshape(
            batch, seq, self.num_heads * self.v_dim
        )
        if self.use_output_gate:
            # The training NoPE path evaluates the gate in the activation dtype.
            context = context * torch.sigmoid(self.g_proj(hidden))
        return self.o_proj(context.to(dtype))


# ---------------------------------------------------------------------------------------------
# MLP and per-layer embedding
# ---------------------------------------------------------------------------------------------
class Raon1NanoMLP(nn.Module):
    """SwiGLU MLP: ``down(silu(gate(x)) * up(x))`` with the activation in fp32, one rounding."""

    def __init__(self, config: Raon1NanoConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        act = F.silu(self.gate_proj(hidden).float()) * self.up_proj(hidden).float()
        return self.down_proj(act.to(hidden.dtype))


class Raon1NanoPerLayerInputs(nn.Module):
    """Model-level PLE: ``p = (RMSNorm(W_mp e) + sqrt(d) T[token]) / sqrt(2)`` per layer."""

    def __init__(self, config: Raon1NanoConfig) -> None:
        super().__init__()
        self.num_layers = config.num_hidden_layers
        self.width = config.per_layer_embedding_dim
        self.table = nn.Parameter(
            torch.zeros(config.vocab_size, self.num_layers * self.width)
        )
        self.embedding_projection = nn.Parameter(
            torch.zeros(self.num_layers * self.width, config.hidden_size)
        )
        self.projection_norm = Raon1NanoRMSNorm(self.width, config.rms_norm_eps)

    def forward(self, input_ids: torch.Tensor, embeddings: torch.Tensor) -> torch.Tensor:
        """``input_ids [B, T]``, ``embeddings [B, T, C]`` -> ``[B, T, num_layers, d]``."""
        layers = (*embeddings.shape[:2], self.num_layers, self.width)
        projected = self.projection_norm(
            F.linear(embeddings, self.embedding_projection).reshape(layers)
        )
        rows = F.embedding(input_ids, self.table).reshape(layers) * math.sqrt(self.width)
        return (projected + rows) * (1.0 / math.sqrt(2.0))


class Raon1NanoPerLayerInputGate(nn.Module):
    """Layer-level PLE: reads the post-MLP streams, adds the gated per-layer input to every stream."""

    def __init__(self, config: Raon1NanoConfig) -> None:
        super().__init__()
        width = config.per_layer_embedding_dim
        self.gate = nn.Parameter(torch.zeros(width, config.hidden_size))
        self.projection = nn.Parameter(torch.zeros(config.hidden_size, width))
        self.output_norm = Raon1NanoRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, stream: torch.Tensor, layer_input: torch.Tensor) -> torch.Tensor:
        """``stream [B, T, n, C]``, ``layer_input [B, T, d]`` -> ``[B, T, n, C]``."""
        # The fp32 mean of the streams, cast to the gate's dtype, is the unnormalized post-FFN state.
        hidden = stream.float().mean(2).to(self.gate.dtype)
        gated = F.gelu(F.linear(hidden, self.gate), approximate="tanh") * layer_input
        delta = self.output_norm(F.linear(gated, self.projection))
        return stream + delta.to(stream.dtype).unsqueeze(2)


# ---------------------------------------------------------------------------------------------
# decoder layer
# ---------------------------------------------------------------------------------------------
class Raon1NanoDecoderLayer(nn.Module):
    """One Raon_mHC-wired layer: attention site, MLP site, then the layer's per-layer input."""

    def __init__(self, config: Raon1NanoConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_rda = config.is_rda_layer(layer_idx)
        self.layer_type = "linear_attention" if self.is_rda else "full_attention"
        self.input_layernorm = Raon1NanoRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Raon1NanoRMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.self_attn = Raon1NanoRDA(config) if self.is_rda else Raon1NanoMLA(config)
        self.self_attn_raon_mhc = RaonMHC(config)
        self.mlp_raon_mhc = RaonMHC(config)
        self.mlp = Raon1NanoMLP(config)
        self.per_layer_input_gate = (
            Raon1NanoPerLayerInputGate(config) if config.per_layer_embedding_dim else None
        )

    def forward(
        self,
        stream: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None,
        token_mask: torch.Tensor | None,
        cache: Raon1NanoDynamicCache | None,
        per_layer_input: torch.Tensor | None,
    ) -> torch.Tensor:
        batch, seq, n, dim = stream.shape
        dtype = stream.dtype
        rows = stream.reshape(batch * seq, n, dim)

        h_pre, h_post, h_res = self.self_attn_raon_mhc.route(stream)
        sf = rows.float()
        branch_in = self.input_layernorm(
            RaonMHC.aggregate(sf, h_pre, dtype)
        ).reshape(batch, seq, dim)
        if self.is_rda:
            branch_out = self.self_attn(branch_in, cache, self.layer_idx, token_mask)
        else:
            branch_out = self.self_attn(
                branch_in, cache, self.layer_idx, attention_mask
            )
        rows = RaonMHC.mix(
            sf, branch_out.reshape(batch * seq, dim), h_post, h_res, dtype
        )

        h_pre, h_post, h_res = self.mlp_raon_mhc.route(rows.reshape(batch, seq, n, dim))
        sf = rows.float()
        branch_in = self.post_attention_layernorm(
            RaonMHC.aggregate(sf, h_pre, dtype)
        ).reshape(batch, seq, dim)
        branch_out = self.mlp(branch_in)
        rows = RaonMHC.mix(
            sf, branch_out.reshape(batch * seq, dim), h_post, h_res, dtype
        )
        stream = rows.reshape(batch, seq, n, dim)
        if self.per_layer_input_gate is not None:
            stream = self.per_layer_input_gate(stream, per_layer_input)
        return stream


# ---------------------------------------------------------------------------------------------
# cache
# ---------------------------------------------------------------------------------------------
class Raon1NanoDynamicCache:
    """Hybrid cache: RDA conv windows + fp32 recurrent states, MLA key/value tensors.

    Per layer: ``conv_states[i]`` is ``[B, 3*proj, K-1]`` of RAW (pre-conv) q|k|v rows,
    ``recurrent_states[i]`` is ``[B, H, V, K]`` fp32; ``key_cache[i]`` / ``value_cache[i]`` are
    ``[B, H, T, 192]`` / ``[B, H, T, 128]``. Implements the hybrid-cache interface ``generate`` uses.
    """

    is_compileable = False

    def __init__(self, config: Raon1NanoConfig) -> None:
        self.layer_types = config.layer_types
        self.transformer_layers = [
            i for i, t in enumerate(self.layer_types) if t == "full_attention"
        ]
        self.last_linear_layer = (
            len(self.layer_types) - 1 - self.layer_types[::-1].index("linear_attention")
        )
        num = config.num_hidden_layers
        self.conv_states: list[torch.Tensor | None] = [None] * num
        self.recurrent_states: list[torch.Tensor | None] = [None] * num
        self.key_cache: list[torch.Tensor | None] = [None] * num
        self.value_cache: list[torch.Tensor | None] = [None] * num

    def __len__(self) -> int:
        return len(self.layer_types)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict | None = None,
    ):
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            self.key_cache[layer_idx] = torch.cat(
                [self.key_cache[layer_idx], key_states], dim=2
            )
            self.value_cache[layer_idx] = torch.cat(
                [self.value_cache[layer_idx], value_states], dim=2
            )
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        for i in range(len(self.layer_types)):
            for store in (
                self.key_cache,
                self.value_cache,
                self.conv_states,
                self.recurrent_states,
            ):
                if store[i] is not None:
                    store[i] = store[i].index_select(0, beam_idx.to(store[i].device))

    def get_seq_length(self, layer_idx: int | None = 0) -> int:
        layer_idx = (
            self.transformer_layers[0]
            if layer_idx not in self.transformer_layers
            else layer_idx
        )
        if self.key_cache[layer_idx] is None:
            return 0
        return self.key_cache[layer_idx].shape[-2]

    def get_mask_sizes(
        self, query_length: int, layer_idx: int
    ) -> tuple[int, int]:
        return query_length + self.get_seq_length(layer_idx), 0

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    @property
    def has_previous_state(self) -> bool:
        return self.conv_states[self.last_linear_layer] is not None


# ---------------------------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------------------------
class Raon1NanoPreTrainedModel(PreTrainedModel):
    config: Raon1NanoConfig
    config_class = Raon1NanoConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = False
    _no_split_modules: ClassVar[list[str]] = ["Raon1NanoDecoderLayer"]
    _skip_keys_device_placement = "past_key_values"
    _supports_sdpa = True
    _supports_flash_attn = False
    _is_stateful = True
    # The checkpoint stores these in fp32 and the math reads them in fp32; never downcast them on load.
    _keep_in_fp32_modules: ClassVar[list[str]] = ["A_log", "dt_bias", "eta"]
    _keep_in_fp32_modules_strict: ClassVar[list[str]] = ["A_log", "dt_bias", "eta"]

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        # Go through transformers.initialization: those initialisers are no-ops for parameters that
        # from_pretrained already loaded, so a plain in-place normal_() here would clobber checkpoints.
        super()._init_weights(module)
        std = self.config.initializer_range
        if isinstance(module, Raon1NanoRMSNorm):
            init.ones_(module.weight)
        elif isinstance(module, Raon1NanoShortConv):
            init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, Raon1NanoRDA):
            init.zeros_(module.A_log)
            init.zeros_(module.dt_bias)
        elif isinstance(module, Raon1NanoPerLayerInputs):
            init.normal_(module.table, mean=0.0, std=std)
            init.normal_(module.embedding_projection, mean=0.0, std=std)
        elif isinstance(module, Raon1NanoPerLayerInputGate):
            init.normal_(module.gate, mean=0.0, std=std)
            init.normal_(module.projection, mean=0.0, std=std)
        elif isinstance(module, RaonMHCStreamMix):
            init.normal_(module.phi_z, mean=0.0, std=std)
            init.ones_(module.alpha_z)
            init.zeros_(module.b_z)
            init.zeros_(module.eta)
        elif isinstance(module, RaonMHC):
            init.normal_(module.phi_pre, mean=0.0, std=std)
            init.normal_(module.phi_post, mean=0.0, std=std)
            init.ones_(module.alpha_pre)
            init.ones_(module.alpha_post)
            init.zeros_(module.b_pre)
            init.zeros_(module.b_post)


class Raon1NanoModel(Raon1NanoPreTrainedModel):
    """Embedding -> 4-stream expansion -> decoder layers (+PLE) -> mean reduction -> final norm."""

    def __init__(self, config: Raon1NanoConfig) -> None:
        super().__init__(config)
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, config.pad_token_id
        )
        self.per_layer_inputs = (
            Raon1NanoPerLayerInputs(config) if config.per_layer_embedding_dim else None
        )
        self.layers = nn.ModuleList(
            [Raon1NanoDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = Raon1NanoRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.embed_tokens = value

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Raon1NanoDynamicCache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        **kwargs: Any,
    ) -> BaseModelOutputWithPast | tuple:
        use_cache = self.config.use_cache if use_cache is None else use_cache
        output_hidden_states = (
            self.config.output_hidden_states
            if output_hidden_states is None else output_hidden_states
        )
        return_dict = self.config.return_dict if return_dict is None else return_dict
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Pass exactly one of input_ids or inputs_embeds.")
        if self.per_layer_inputs is not None and input_ids is None:
            raise ValueError("raon-1-nano's per-layer embedding table needs input_ids.")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if use_cache and past_key_values is None:
            past_key_values = Raon1NanoDynamicCache(self.config)
        causal_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )
        token_mask = None
        if (
            attention_mask is not None
            and attention_mask.dim() == 2
            and not bool(attention_mask.all())
        ):
            token_mask = attention_mask[:, -inputs_embeds.shape[1]:]
        per_layer = (
            self.per_layer_inputs(input_ids, inputs_embeds)
            if self.per_layer_inputs is not None else None
        )

        n = self.config.raon_mhc_streams
        stream = inputs_embeds.unsqueeze(2).expand(-1, -1, n, -1).contiguous()
        all_hidden_states = () if output_hidden_states else None
        for index, layer in enumerate(self.layers):
            if output_hidden_states:
                # Expose [batch, tokens, hidden] representations by reducing the Raon_mHC streams,
                # as at the model output. Intermediate states are not final-normalized.
                all_hidden_states += (stream.float().mean(2).to(inputs_embeds.dtype),)
            stream = layer(
                stream,
                attention_mask=causal_mask,
                token_mask=token_mask,
                cache=past_key_values,
                per_layer_input=per_layer[:, :, index] if per_layer is not None else None,
            )
        hidden = self.norm(stream.float().mean(2).to(inputs_embeds.dtype))
        if output_hidden_states:
            all_hidden_states += (hidden,)
        output = BaseModelOutputWithPast(
            last_hidden_state=hidden,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=all_hidden_states,
        )
        return output if return_dict else output.to_tuple()


class Raon1NanoPresencePenaltyLogitsProcessor:
    """Subtract ``penalty`` from the logits of every token generated so far.

    Matches vLLM's presence penalty: prompt tokens are not penalized and a token
    is penalized once however often it appeared. ``prompt_length`` is the padded
    prompt width, the same for every row of a batch.
    """

    def __init__(self, penalty: float, prompt_length: int) -> None:
        self.penalty = penalty
        self.prompt_length = prompt_length

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        generated = input_ids[:, self.prompt_length:]
        if generated.shape[1] == 0:
            return scores
        seen = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, generated, True)
        return scores - self.penalty * seen.to(scores.dtype)


class Raon1NanoForCausalLM(Raon1NanoPreTrainedModel, GenerationMixin):
    """raon-1-nano causal language model; ``lm_head`` is tied to ``embed_tokens``."""

    _tied_weights_keys: ClassVar[dict[str, str]] = {
        "lm_head.weight": "model.embed_tokens.weight"
    }

    @classmethod
    def _supports_default_dynamic_cache(cls) -> bool:
        # RDA conv windows and recurrent state require the Raon hybrid cache.
        return False

    def generate(self, *args, presence_penalty: float | None = None, **kwargs):
        # GenerationConfig rejects keys it does not define, so carry this one in ourselves.
        if presence_penalty is not None:
            config = copy.deepcopy(kwargs.get("generation_config") or self.generation_config)
            config.presence_penalty = presence_penalty
            kwargs["generation_config"] = config
        return super().generate(*args, **kwargs)

    def _get_logits_processor(self, generation_config, input_ids_seq_length=None, *args, **kwargs):
        # Transformers has no presence penalty; apply it ahead of temperature/top-k/top-p as vLLM does.
        processors = super()._get_logits_processor(generation_config, input_ids_seq_length, *args, **kwargs)
        penalty = getattr(generation_config, "presence_penalty", None)
        if penalty:
            processors.insert(0, Raon1NanoPresencePenaltyLogitsProcessor(float(penalty), input_ids_seq_length))
        return processors

    def __init__(self, config: Raon1NanoConfig) -> None:
        super().__init__(config)
        self.model = Raon1NanoModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def load_mtp(self, weights_path: str | Path) -> Raon1NanoMTP:
        """Explicitly load auxiliary MTP weights; normal generation remains target-only.

        Returns a reference-forward module, not a speculative decoding loop.
        The module uses the target embedding device. Use a single-device target
        and matching input dtype/device when calling its forward method.
        """
        return Raon1NanoMTP.from_file(self, weights_path)

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def set_output_embeddings(self, value: nn.Linear) -> None:
        self.lm_head = value

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Raon1NanoDynamicCache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast | tuple:
        return_dict = self.config.return_dict if return_dict is None else return_dict
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            **kwargs,
        )
        hidden = outputs.last_hidden_state
        slice_indices = (
            slice(-logits_to_keep, None)
            if isinstance(logits_to_keep, int)
            else logits_to_keep
        )
        logits = self.lm_head(hidden[:, slice_indices, :])
        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.vocab_size,
                **kwargs,
            )
        output = CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
        )
        return output if return_dict else output.to_tuple()


# ---------------------------------------------------------------------------------------------
# optional auxiliary multi-token prediction
# ---------------------------------------------------------------------------------------------
class Raon1NanoMTP(nn.Module):
    """One MLA MTP layer with fresh Raon-mHC streams and no per-layer embedding."""

    def __init__(self, target_model):
        super().__init__()
        config = copy.deepcopy(target_model.config)
        if config.model_type != "raon1_nano" or config.num_hidden_layers != 24:
            raise ValueError("These MTP weights require the 24-layer Raon-1 nano target")
        config.per_layer_embedding_dim = 0
        self.streams = config.raon_mhc_streams
        self.enorm = Raon1NanoRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.hnorm = Raon1NanoRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.eh_proj = nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False)
        self.block = Raon1NanoDecoderLayer(config, config.num_hidden_layers)
        if self.block.is_rda:
            raise ValueError("The exported MTP layer uses MLA attention")
        self.shared_head = nn.Module()
        self.shared_head.norm = Raon1NanoRMSNorm(config.hidden_size, config.rms_norm_eps)

    @classmethod
    def from_file(cls, target_model, weights_path: str | Path):
        """Load every MTP tensor, preserving its exported dtype and the target device."""
        from safetensors.torch import load_file

        module = cls(target_model)
        device = target_model.get_input_embeddings().weight.device
        weights = load_file(str(weights_path), device=str(device))
        state = {}
        prefix = "model.layers.24."
        for name, tensor in weights.items():
            if not name.startswith(prefix):
                raise ValueError(f"Unexpected MTP tensor: {name}")
            name = name[len(prefix):]
            if not name.startswith(("enorm.", "hnorm.", "eh_proj.", "shared_head.")):
                name = "block." + name
            state[name] = tensor
        module.load_state_dict(state, strict=True, assign=True)
        return module.eval()

    def forward(self, next_token_embeddings, hidden_states, attention_mask=None):
        """Predict hidden states for the following token, using aligned input pairs.

        Both inputs have shape [batch, sequence, hidden]. Pair the target output
        at position i with the embedding at position i+1. Apply the target's
        lm_head to the returned states to obtain logits for position i+2.
        Inputs must use the target's activation dtype and device. With padding,
        pass a broadcastable SDPA causal attention mask for the paired sequence.
        """
        if next_token_embeddings.shape != hidden_states.shape or hidden_states.ndim != 3:
            raise ValueError("Expected matching [batch, sequence, hidden] input shapes")
        hidden = self.eh_proj(torch.cat(
            (self.enorm(next_token_embeddings), self.hnorm(hidden_states)), dim=-1))
        stream = hidden.unsqueeze(2).expand(-1, -1, self.streams, -1).contiguous()
        stream = self.block(stream, attention_mask=attention_mask, token_mask=None,
                            cache=None, per_layer_input=None)
        return self.shared_head.norm(stream.float().mean(2).to(hidden.dtype))


__all__ = [
    "Raon1NanoDecoderLayer",
    "Raon1NanoDynamicCache",
    "Raon1NanoForCausalLM",
    "Raon1NanoRDA",
    "RaonMHC",
    "Raon1NanoMLA",
    "Raon1NanoModel",
    "Raon1NanoMTP",
    "Raon1NanoPreTrainedModel",
    "torch_recurrent_rda",
]
