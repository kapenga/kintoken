"""WhiteMatter Backbone for KinToken (All-to-All Cross-Layer Connections via KV Source Mixing).

Adapted cleanly from WhiteMatter (arXiv:2608.18486, MIT License, Cy-47/White-Matter) to plug directly
into KinToken's WardClusterLM (with WardMoE / SwiGLU FFN, Muon optimizer, packed document isolation,
strict-past use_dummy_token=False, L+1 depth sources, and zero external kernel dependencies):
  - Collects hidden states across all L+1 depths (block input + all L layer outputs).
  - Content-dependent signed depth Router mixes L+1 depths into k = L/2 shared KV channels (half KV cache!).
  - Every attention layer reads its assigned shared KV channel via strict-past cyclic attention (j < t,
    same document), so shallow layers at token t read deep-layer representations of past tokens < t!
  - Training & prefill use Cyclic Iteration (e.g. 1 detached + 2 gradient passes across G=8 cyclic groups);
    autoregressive decode is 1 single forward pass per token with half the KV cache!
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F
import torch.utils.checkpoint as _ckpt

from utils import RMSNorm
from ward_moe import WardMoEFFN


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


def _init_router_logits(num_channels: int, num_sources: int, mode: str = "cyclic:0.25") -> torch.Tensor:
    base, sep, peak_txt = mode.partition(":")
    peak = float(peak_txt) if sep else 0.25
    logits = torch.zeros(num_channels, num_sources)
    if base == "cyclic":
        bias = peak if max(num_channels, num_sources) > 1 else 0.0
        if num_channels >= num_sources:
            for r in range(num_channels):
                logits[r, r % num_sources] = bias
        else:
            for c in range(num_sources):
                logits[c % num_channels, c] = bias
        return logits
    if base == "identity":
        for r in range(min(num_channels, num_sources)):
            logits[r, r] = peak
        return logits
    if base == "top":
        logits[:, -1] = peak
        return logits
    raise ValueError(f"Unknown router prior: {mode}")


class WhiteMatterRouter(nn.Module):
    """Content-dependent signed cross-layer depth router with strided source context."""

    def __init__(
        self,
        num_sources: int,
        d_model: int,
        num_kv_channels: int,
        router_prior: str = "cyclic:0.25",
        layer_stride: int = 2,
    ):
        super().__init__()
        self.num_sources = num_sources
        self.d_model = d_model
        self.num_kv_channels = num_kv_channels
        self.layer_stride = max(1, int(layer_stride))
        self.source_start = (num_sources - 1) % self.layer_stride
        self.ctx_count = len(range(self.source_start, num_sources, self.layer_stride))
        self.linear = nn.Linear(self.ctx_count * d_model, num_kv_channels * num_sources, bias=True)
        with torch.no_grad():
            self.linear.weight.zero_()
            self.linear.bias.copy_(_init_router_logits(num_kv_channels, num_sources, router_prior).reshape(-1))

    def forward(self, stacked: torch.Tensor) -> torch.Tensor:
        # stacked: [B, T, L_src, D] -> alpha: [B, T, k, L_src]
        B, T, L_src, D = stacked.shape
        sel = stacked[:, :, self.source_start :: self.layer_stride, :]
        ctx = sel.reshape(B, T, self.ctx_count * D)
        return self.linear(ctx).view(B, T, self.num_kv_channels, L_src).to(stacked.dtype)


class WhiteMatterKVPool(nn.Module):
    """Shared k-channel KV pool mixing all L+1 depth hidden states into k <= L KV channels."""

    def __init__(
        self,
        d_model: int,
        n_kv_heads: int,
        head_dim: int,
        num_sources: int,
        num_kv_channels: int,
        router_prior: str = "cyclic:0.25",
        router_layer_stride: int = 2,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.num_sources = num_sources
        self.num_kv_channels = num_kv_channels
        self.kv_dim = n_kv_heads * head_dim

        self.pre_mix_k_weight = nn.Parameter(torch.ones(num_sources, d_model))
        self.pre_mix_v_weight = nn.Parameter(torch.ones(num_sources, d_model))
        self.k_router = WhiteMatterRouter(num_sources, d_model, num_kv_channels, router_prior, router_layer_stride)
        self.v_router = WhiteMatterRouter(num_sources, d_model, num_kv_channels, router_prior, router_layer_stride)
        self.post_mix_k_gain = nn.Parameter(torch.ones(num_kv_channels, d_model))
        self.post_mix_v_gain = nn.Parameter(torch.ones(num_kv_channels, d_model))

        self.k_proj_weight = nn.Parameter(torch.empty(num_kv_channels, self.kv_dim, d_model))
        self.v_proj_weight = nn.Parameter(torch.empty(num_kv_channels, self.kv_dim, d_model))
        nn.init.normal_(self.k_proj_weight, mean=0.0, std=0.02)
        nn.init.normal_(self.v_proj_weight, mean=0.0, std=0.02)
        self.k_norm_weight = nn.Parameter(torch.ones(num_kv_channels, head_dim))

    def project(
        self,
        stacked: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project stacked [B, T, L_src, D] -> K, V of shape [k, B, H_kv, T, dh]."""
        B, T, L_src, D = stacked.shape
        dt = stacked.dtype
        normed = F.rms_norm(stacked, (D,), None, 1e-6)
        sK = normed * self.pre_mix_k_weight.view(1, 1, L_src, D).to(dt)
        sV = normed * self.pre_mix_v_weight.view(1, 1, L_src, D).to(dt)

        aK = self.k_router(sK)
        aV = self.v_router(sV)
        hK = torch.einsum("btld,btkl->btkd", sK, aK)
        hV = torch.einsum("btld,btkl->btkd", sV, aV)

        hK = F.rms_norm(hK, (D,), None, 1e-4) * self.post_mix_k_gain.view(1, 1, self.num_kv_channels, D).to(dt)
        hV = F.rms_norm(hV, (D,), None, 1e-4) * self.post_mix_v_gain.view(1, 1, self.num_kv_channels, D).to(dt)

        # Batched projection across k shared KV channels!
        hK_c = hK.permute(2, 0, 1, 3).reshape(self.num_kv_channels, B * T, D)
        hV_c = hV.permute(2, 0, 1, 3).reshape(self.num_kv_channels, B * T, D)
        K_c = torch.bmm(hK_c, self.k_proj_weight.to(dt).transpose(1, 2))
        V_c = torch.bmm(hV_c, self.v_proj_weight.to(dt).transpose(1, 2))

        K = K_c.view(self.num_kv_channels, B, T, self.n_kv_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        V = V_c.view(self.num_kv_channels, B, T, self.n_kv_heads, self.head_dim).permute(0, 1, 3, 2, 4)

        # Per-channel K RMSNorm + RoPE (matches WhiteMatter QK-Norm stability!)
        K = F.rms_norm(K, (self.head_dim,), None, 1e-6) * self.k_norm_weight.view(self.num_kv_channels, 1, 1, 1, self.head_dim).to(dt)
        K = _apply_rope(K, cos.unsqueeze(0), sin.unsqueeze(0))
        return K.contiguous(), V.contiguous()

    def project_init(
        self,
        x_core: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pass-0 initialization: repeat input embedding x_core across all L+1 sources."""
        stacked = x_core.unsqueeze(2).expand(-1, -1, self.num_sources, -1)
        return self.project(stacked, cos, sin)


def _strict_past_cyclic_attn(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    q_slots: torch.Tensor,
    doc_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact strict-past cyclic attention: query at slot t attends ONLY to keys j < t in same document.

    First token of every document has zero valid past keys -> receives exact 0.0 output with zero NaN
    and zero gradient leak! Works cleanly on CPU fp32 (for zero-leak gate) and CUDA bf16 + torch.compile.
    """
    B, H, q_len, dh = Q.shape
    H_kv = K.shape[1]
    k_len = K.shape[2]
    k_slots = torch.arange(k_len, device=Q.device)
    keep = (q_slots.unsqueeze(-1) > k_slots.unsqueeze(0))  # [q_len, k_len], strictly j < t!
    if doc_ids is not None:
        q_doc = doc_ids.index_select(1, q_slots)  # [B, q_len]
        same_doc = (q_doc.unsqueeze(2) == doc_ids.unsqueeze(1))  # [B, q_len, k_len]
        keep = (keep.unsqueeze(0) & same_doc).unsqueeze(1)  # [B, 1, q_len, k_len]
    else:
        keep = keep.unsqueeze(0).unsqueeze(0).expand(B, 1, q_len, k_len)

    has_key = keep.any(dim=-1, keepdim=True)  # [B, 1, q_len, 1]
    # Ensure no all-False row enters SDPA softmax (zero NaN in forward & backward!)
    safe_keep = keep.clone()
    safe_keep[..., 0] = safe_keep[..., 0] | (~has_key.squeeze(-1))

    if H_kv != H:
        rep = H // H_kv
        K_exp = K.repeat_interleave(rep, dim=1)
        V_exp = V.repeat_interleave(rep, dim=1)
    else:
        K_exp, V_exp = K, V

    out = F.scaled_dot_product_attention(Q, K_exp, V_exp, attn_mask=safe_keep, is_causal=False)
    return out * has_key.to(out.dtype)


class WhiteMatterLayer(nn.Module):
    """Decoder layer reading shared KV channel `layer_idx % num_kv_channels` + WardMoE / SwiGLU FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_mult: float = 2.75,
        use_moe: bool = True,
        moe_experts: int = 8,
        moe_topk: int = 2,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.dh = d_model // n_heads
        self.use_moe = use_moe

        self.norm1 = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.dh)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.q_proj.weight, std=0.02)
        nn.init.normal_(self.o_proj.weight, std=0.02)

        self.norm2 = RMSNorm(d_model)
        if use_moe:
            h_sh = max(256, int(round(d_model * 1.2 / 64.0)) * 64)
            h_routed_tot = max(256, int(round(d_model * 1.6 / 64.0)) * 64)
            h_ex = max(128, (h_routed_tot // max(1, moe_topk) // 64) * 64)
            self.moe = WardMoEFFN(
                d_model, n_experts=moe_experts, top_k=moe_topk,
                h_shared=h_sh, h_exp=h_ex, use_ward_prior=False,
            )
            self.w13 = None
            self.w2 = None
        else:
            self.moe = None
            hdim = int(round(d_model * ffn_mult / 64)) * 64
            self.w13 = nn.Linear(d_model, 2 * hdim, bias=False)
            self.w2 = nn.Linear(hdim, d_model, bias=False)
            nn.init.normal_(self.w13.weight, std=0.02)
            nn.init.normal_(self.w2.weight, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        K_ch: torch.Tensor,
        V_ch: torch.Tensor,
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
        q_slots: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T_q, D = x.shape
        q = self.q_proj(self.norm1(x)).view(B, T_q, self.n_heads, self.dh).transpose(1, 2)
        q = _apply_rope(self.q_norm(q), cos_q, sin_q)
        y = _strict_past_cyclic_attn(q, K_ch, V_ch, q_slots, doc_ids=doc_ids)
        x = x + self.o_proj(y.transpose(1, 2).contiguous().view(B, T_q, D))

        h2 = self.norm2(x)
        if self.use_moe:
            x = x + self.moe(h2, ward_ema=None, prev_b=None)
        else:
            u, g = self.w13(h2).chunk(2, dim=-1)
            x = x + self.w2(F.silu(u) * g)
        return x


class WhiteMatterBackbone(nn.Module):
    """Full WhiteMatter L-layer backbone with shared k-channel KVPool & Cyclic Iteration."""

    def __init__(
        self,
        d_model: int,
        n_layers: int,
        n_heads: int,
        num_kv_channels: int = 6,
        n_kv_heads: int | None = None,
        num_passes: int = 3,
        num_grad_passes: int = 2,
        cyclic_groups: int = 8,
        router_prior: str = "cyclic:0.25",
        router_layer_stride: int = 2,
        ffn_mult: float = 2.75,
        use_moe: bool = True,
        moe_experts: int = 8,
        moe_topk: int = 2,
        ckpt_mode: str = "first",
    ):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.dh = d_model // n_heads
        self.n_kv_heads = n_kv_heads if n_kv_heads is not None else n_heads
        self.num_kv_channels = min(max(1, num_kv_channels), n_layers)
        self.num_passes = max(1, num_passes)
        self.num_grad_passes = min(max(1, num_grad_passes), self.num_passes)
        self.cyclic_groups = max(1, cyclic_groups)
        self.ckpt_mode = ckpt_mode

        self.kv_pool = WhiteMatterKVPool(
            d_model=d_model,
            n_kv_heads=self.n_kv_heads,
            head_dim=self.dh,
            num_sources=n_layers + 1,
            num_kv_channels=self.num_kv_channels,
            router_prior=router_prior,
            router_layer_stride=router_layer_stride,
        )
        self.layers = nn.ModuleList([
            WhiteMatterLayer(
                d_model=d_model,
                n_heads=n_heads,
                ffn_mult=ffn_mult,
                use_moe=use_moe,
                moe_experts=moe_experts,
                moe_topk=moe_topk,
            )
            for _ in range(n_layers)
        ])

    def _run_group(
        self,
        x_g: torch.Tensor,
        K_pool: torch.Tensor,
        V_pool: torch.Tensor,
        cos_g: torch.Tensor,
        sin_g: torch.Tensor,
        pos_g: torch.Tensor,
        doc_ids: torch.Tensor | None,
        project_kv: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
        states = [x_g]
        h = x_g
        for li, layer in enumerate(self.layers):
            ch = li % self.num_kv_channels
            h = layer(h, K_pool[ch], V_pool[ch], cos_g, sin_g, pos_g, doc_ids=doc_ids)
            states.append(h)
        stacked = torch.stack(states, dim=2)  # [B, T_g, L+1, D]
        if project_kv:
            K_g, V_g = self.kv_pool.project(stacked, cos_g, sin_g)
        else:
            K_g, V_g = None, None
        return h, K_g, V_g, stacked

    def forward(
        self,
        x_core: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Strictly-causal cyclic iteration over G interleaved token groups."""
        B, S, D = x_core.shape
        dev = x_core.device
        dt = x_core.dtype

        G = min(self.cyclic_groups, S)
        groups = [torch.arange(g, S, G, device=dev) for g in range(G)]
        restore_idx = torch.argsort(torch.cat(groups))
        cos_groups = [cos.index_select(2, p) for p in groups]
        sin_groups = [sin.index_select(2, p) for p in groups]

        n_no_grad = self.num_passes - self.num_grad_passes if torch.is_grad_enabled() else self.num_passes
        n_grad = self.num_passes - n_no_grad

        # 1. Detached passes (no autograd graph!)
        last_states = None
        h_last_groups = None
        with torch.no_grad():
            K_pool, V_pool = self.kv_pool.project_init(x_core, cos, sin)
            if n_no_grad > 0:
                last_states = torch.empty((B, S, self.n_layers + 1, D), device=dev, dtype=dt)
                for p_idx in range(n_no_grad):
                    is_final_eval = (n_grad == 0) and (p_idx == n_no_grad - 1)
                    if is_final_eval:
                        h_last_groups = []
                    for g in range(G):
                        pos_g = groups[g]
                        need_kv = not (is_final_eval and g == G - 1)
                        h_g, K_g, V_g, st_g = self._run_group(
                            x_core.index_select(1, pos_g), K_pool, V_pool,
                            cos_groups[g], sin_groups[g], pos_g, doc_ids, project_kv=need_kv,
                        )
                        if p_idx == n_no_grad - 1:
                            last_states.index_copy_(1, pos_g, st_g)
                        if need_kv:
                            K_pool.index_copy_(3, pos_g, K_g)
                            V_pool.index_copy_(3, pos_g, V_g)
                        if is_final_eval:
                            h_last_groups.append(h_g)

        if n_grad == 0:
            return torch.cat(h_last_groups, dim=1).index_select(1, restore_idx)

        # 2. Bridge into differentiated passes: re-project KVPool WITH gradients!
        if last_states is not None:
            K_pool, V_pool = self.kv_pool.project(last_states.detach(), cos, sin)
        else:
            K_pool, V_pool = self.kv_pool.project_init(x_core, cos, sin)

        # 3. Differentiated cyclic passes (functional index_copy + configurable activation checkpointing!)
        # ckpt_mode: "all" (lowest VRAM), "first" (checkpoint non-final grad passes only), "none" (fastest!)
        out_groups: list[torch.Tensor] = []
        for p_idx in range(n_grad):
            is_last_pass = (p_idx == n_grad - 1)
            use_ckpt = self.training and torch.is_grad_enabled() and (
                self.ckpt_mode == "all" or (self.ckpt_mode == "first" and not is_last_pass)
            )
            for g in range(G):
                pos_g = groups[g]
                x_g = x_core.index_select(1, pos_g)
                need_kv = not (is_last_pass and g == G - 1)
                if use_ckpt:
                    _use_amp = x_core.is_cuda and torch.is_autocast_enabled("cuda")
                    _amp_dt = torch.get_autocast_dtype("cuda") if _use_amp else x_core.dtype
                    def _fn(xg, kp, vp, cg=cos_groups[g], sg=sin_groups[g], pg=pos_g, nk=need_kv):
                        for ly in self.layers:
                            if ly.moe is not None:
                                ly.moe._freeze_bias = True
                        try:
                            with torch.amp.autocast("cuda", enabled=_use_amp, dtype=_amp_dt, cache_enabled=False):
                                hg, kg, vg, _ = self._run_group(xg, kp, vp, cg, sg, pg, doc_ids, project_kv=nk)
                        finally:
                            for ly in self.layers:
                                if ly.moe is not None:
                                    ly.moe._freeze_bias = False
                        if nk:
                            return hg, kg, vg
                        return hg, xg.new_empty(0), xg.new_empty(0)
                    h_g, K_g, V_g = _ckpt.checkpoint(_fn, x_g, K_pool, V_pool, use_reentrant=False)
                else:
                    # Freeze bias on non-final passes so MoE load balance updates cleanly once per step!
                    if self.training and not is_last_pass:
                        for ly in self.layers:
                            if ly.moe is not None:
                                ly.moe._freeze_bias = True
                    try:
                        h_g, K_g, V_g, _ = self._run_group(
                            x_g, K_pool, V_pool, cos_groups[g], sin_groups[g], pos_g, doc_ids, project_kv=need_kv
                        )
                    finally:
                        if self.training and not is_last_pass:
                            for ly in self.layers:
                                if ly.moe is not None:
                                    ly.moe._freeze_bias = False
                if need_kv:
                    K_pool = K_pool.index_copy(3, pos_g, K_g)
                    V_pool = V_pool.index_copy(3, pos_g, V_g)
                if is_last_pass:
                    out_groups.append(h_g)

        return torch.cat(out_groups, dim=1).index_select(1, restore_idx)
