"""WardClusterLM: Next-Gen 2025-2026 Two-Level Ward-Cluster Softmax + Modern Backbone + Muon + Ward-Engram v2.

Designed specifically for extreme 16GB Bre-Pair superword vocabularies (V ~ 530K, 6.66 B/tok!):
  1. Two-Level Exact Lossless Ward-Cluster Softmax (replaces binary DetailBitNet + NodeHyperNet!):
       P(v | h) = P(c(v) | h)  [C = 32,768 Concept Softmax]
                x P(v | c(v), h) [Flat parallel K_c-way Softmax over Ward cluster c, K_c <= 64, 0 bits on singletons!]
     Leaf classifier keys combine geometric/orthographic UTF-8 features + factorized rank-32 learned IDs
     + exact train log-prior bias, accelerated via batch-unique leaf materialization!
  2. Modern 2025-2026 Transformer Backbone (--modern-backbone):
       - Input embedding RMSNorm (eliminates Layer-0 INPUT_DROWN)
       - Per-head QK-Norm (Gemma 3 / Qwen 3 / Moonlight)
       - ResFormer Value Residual Learning (v_l mixes v_0 per head)
       - Canon-A 4-tap doc-isolated causal depthwise conv (Allen-Zhu, NeurIPS 2025)
       - Block Attention Residuals (Block AttnRes, Moonshot AI 2026)
  3. Ward-Engram v2 (--engram-v2):
       - 7 multi-resolution streams x 4 independent prime hash heads (Bloom-filter low collision):
         exact 2-gram, Ward-Concept 2-gram/3-gram/skip-bigram, Ward-Supercluster 3-gram,
         UTF-8 boundary char-n-gram (Hanzi/Arabic/Turkish morpheme joins!), UTF-8 suffix + Concept!
       - Context-gated injection at Layers (0, 3, 7) + direct Engram-to-Detail highway into Level-2 Leaf Softmax!
  4. Moonshot-style Muon optimizer (--use-muon) on all 2D hidden matrices + fused AdamW on embeddings/1D/Engram.

Strictly verifies CPU fp32 zero-leak (intra & inter doc) AND exact probability normalization BEFORE step 1!
"""
import argparse
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torch.utils.checkpoint as _ckpt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import RMSNorm, load_brt_bytes_u32, LANG_NAMES, CausalRoPEBlockV2
from ward_engram import build_ward_super_map, _shift_prev_k, _hash_ngram, WardEngramLayerGate
from muon_opt import MuonWithAuxAdamW
from ward_moe import build_ward_branch_map, compute_causal_ward_ema, WardMoEFFN
from whitematter_backbone import WhiteMatterBackbone

# Optional IGMA specialist modules (sibling repo ../igma or local copy alongside ward_cluster_lm.py)
_igma_root = Path(__file__).resolve().parent.parent.parent / "igma"
if _igma_root.exists() and str(_igma_root) not in sys.path:
    sys.path.insert(0, str(_igma_root))
try:
    from igma.specialists.delta_memory import FastWeightDeltaMemory
    from igma.specialists.async_bus_expert import AsyncThinBusSpecialist
    from igma.specialists.leaf_detail_experts import ConceptGroupLeafExperts, build_concept_detail_groups
except ImportError:
    try:
        from delta_memory import FastWeightDeltaMemory
    except ImportError:
        FastWeightDeltaMemory = None
    try:
        from async_bus_expert import AsyncThinBusSpecialist
    except ImportError:
        AsyncThinBusSpecialist = None
    try:
        from leaf_detail_experts import ConceptGroupLeafExperts, build_concept_detail_groups
    except ImportError:
        ConceptGroupLeafExperts = None
        build_concept_detail_groups = None


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


def _precompute_doc_masks(doc_ids: torch.Tensor, S: int, dt: torch.dtype):
    if doc_ids is None:
        return None
    masks = []
    for k_lag in (1, 2, 3):
        if S > k_lag:
            m = torch.zeros((doc_ids.shape[0], S, 1), device=doc_ids.device, dtype=dt)
            m[:, k_lag:, 0] = (doc_ids[:, k_lag:] == doc_ids[:, :-k_lag]).to(dt)
            masks.append(m)
        else:
            masks.append(None)
    return tuple(masks)


def _doc_causal_conv4(x: torch.Tensor, w: torch.Tensor, doc_ids: torch.Tensor = None, doc_masks=None) -> torch.Tensor:
    """Exact doc-isolated strictly causal 4-tap depthwise conv (0.00e+00 cross-doc leak!)."""
    B, S, D = x.shape
    dt = x.dtype
    w = w.to(dt)
    if doc_masks is None and doc_ids is not None:
        doc_masks = _precompute_doc_masks(doc_ids, S, dt)
    out = x * w[0]
    for idx_m, k_lag in enumerate((1, 2, 3)):
        if S > k_lag:
            x_lag = F.pad(x[:, :-k_lag], (0, 0, k_lag, 0))
            if doc_masks is not None and doc_masks[idx_m] is not None:
                x_lag = x_lag * doc_masks[idx_m]
            out = out + x_lag * w[k_lag]
    return out


class ModernRoPEBlock(nn.Module):
    """2025-2026 Transformer Block: QK-Norm + GQA + 1-Pass KV Sharing + ResFormer Value Residual + Canon-A/B + MoE."""

    def __init__(self, d_model: int, n_heads: int, ffn_mult: float = 2.75, use_canon: bool = True,
                 is_first: bool = False, use_moe: bool = False, moe_experts: int = 8,
                 moe_topk: int = 2, use_ward_prior: bool = True,
                 n_kv_heads: int = 0, share_kv: bool = False, use_grouped_mm: bool = False,
                 moe_h_exp: int = 0, mode_dim: int = 0):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads if (n_kv_heads and n_kv_heads > 0) else n_heads
        assert n_heads % self.n_kv_heads == 0, f"n_heads={n_heads} must be divisible by n_kv_heads={self.n_kv_heads}"
        self.dh = d_model // n_heads
        self.use_canon = use_canon
        self.is_first = is_first
        self.use_moe = use_moe
        self.share_kv = bool(share_kv)

        self.n1 = RMSNorm(d_model)
        if self.share_kv:
            # 1-pass CLA / YOCO consumer layer: reuses (k, v) from an earlier producer layer -> 0 K/V compute & 0 KV cache!
            self.qkv = None
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.q_norm = RMSNorm(self.dh)
            self.k_norm = None
            self.v_res_logit = None
        else:
            kv_dim = self.n_kv_heads * self.dh
            self.qkv = nn.Linear(d_model, d_model + 2 * kv_dim, bias=False)
            self.q_proj = None
            self.q_norm = RMSNorm(self.dh)
            self.k_norm = RMSNorm(self.dh)
            if not is_first:
                # Per-KV-head ResFormer value residual weight: sigmoid(-1.73) ~ 0.15 at init
                self.v_res_logit = nn.Parameter(torch.full((1, self.n_kv_heads, 1, 1), -1.73))
            else:
                self.v_res_logit = None
        self.wo = nn.Linear(d_model, d_model, bias=False)

        if use_canon:
            self.canon_a = nn.Parameter(torch.zeros(4, d_model))
            self.canon_b = nn.Parameter(torch.zeros(4, d_model))
            with torch.no_grad():
                self.canon_a[0].fill_(1.0)
                self.canon_b[0].fill_(1.0)
        else:
            self.canon_a = None
            self.canon_b = None

        self.n2 = RMSNorm(d_model)
        if use_moe:
            # Exact iso-FLOP match to dense 2.75x FFN (h_ff=1792 @ d=640):
            # E=8,K=2 -> h_sh=768 + 2*512 = 1792; E=16,K=4 -> h_sh=768 + 4*256 = 1792!
            h_sh = max(256, int(round(d_model * 1.2 / 64.0)) * 64)
            h_routed_tot = max(256, int(round(d_model * 1.6 / 64.0)) * 64)
            h_ex = int(moe_h_exp) if (moe_h_exp and moe_h_exp > 0) else max(128, (h_routed_tot // max(1, moe_topk) // 64) * 64)
            self.moe = WardMoEFFN(d_model, n_experts=moe_experts, top_k=moe_topk,
                                  h_shared=h_sh, h_exp=h_ex, use_ward_prior=use_ward_prior,
                                  use_grouped_mm=use_grouped_mm, mode_dim=mode_dim)
            self.w13 = None
            self.w2 = None
        else:
            h_ff = int(round(d_model * ffn_mult / 64.0)) * 64
            self.w13 = nn.Linear(d_model, 2 * h_ff, bias=False)
            self.w2 = nn.Linear(h_ff, d_model, bias=False)
            self.moe = None

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                attn_mask=None, doc_ids=None, doc_masks=None, v0: torch.Tensor = None,
                ward_ema: torch.Tensor = None, prev_b: torch.Tensor = None,
                shared_kv: tuple = None, block_mask=None, flex_fn=None,
                mode_probs: torch.Tensor = None):
        B, S, D = x.shape
        h = self.n1(x)
        if self.canon_a is not None:
            h = _doc_causal_conv4(h, self.canon_a, doc_ids=doc_ids, doc_masks=doc_masks)

        if self.share_kv:
            assert shared_kv is not None, "share_kv=True block requires shared_kv=(k, v) from producer layer!"
            q = self.q_proj(h).view(B, S, self.n_heads, self.dh).transpose(1, 2)
            k, v = shared_kv
            q = apply_rope(self.q_norm(q), cos.to(q.dtype), sin.to(q.dtype)).to(v.dtype)
            v_out0 = v0
        else:
            kv_dim = self.n_kv_heads * self.dh
            qkv = self.qkv(h)
            q, k, v = qkv.split((D, kv_dim, kv_dim), dim=-1)
            q = q.view(B, S, self.n_heads, self.dh).transpose(1, 2)
            k = k.view(B, S, self.n_kv_heads, self.dh).transpose(1, 2)
            v = v.view(B, S, self.n_kv_heads, self.dh).transpose(1, 2)
            q = apply_rope(self.q_norm(q), cos.to(q.dtype), sin.to(q.dtype)).to(v.dtype)
            k = apply_rope(self.k_norm(k), cos.to(k.dtype), sin.to(k.dtype)).to(v.dtype)
            if self.is_first:
                v_out0 = v
            else:
                v_out0 = v0
                lam = torch.sigmoid(self.v_res_logit).to(v.dtype)
                v = (1.0 - lam) * v + lam * v0

        use_gqa = (self.n_kv_heads != self.n_heads)
        if flex_fn is not None and block_mask is not None and q.is_cuda:
            y = flex_fn(q, k, v, block_mask=block_mask, enable_gqa=use_gqa)
        elif attn_mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=use_gqa)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False, enable_gqa=use_gqa)
        y = y.transpose(1, 2).contiguous().view(B, S, D)
        x = x + self.wo(y)

        h2 = self.n2(x)
        if self.canon_b is not None:
            h2 = _doc_causal_conv4(h2, self.canon_b, doc_ids=doc_ids, doc_masks=doc_masks)
        if self.moe is not None:
            x = x + self.moe(h2, ward_ema=ward_ema, prev_b=prev_b, mode_probs=mode_probs)
        else:
            u, g = self.w13(h2).chunk(2, dim=-1)
            x = x + self.w2(F.silu(u) * g)
        return x, v_out0, (k, v)


class BlockAttnRes(nn.Module):
    """Moonshot AI Block Attention Residuals: dynamic depth-wise softmax attention over prior block outputs."""

    def __init__(self, d_model: int, n_blocks: int):
        super().__init__()
        self.norms = nn.ModuleList([RMSNorm(d_model) for _ in range(n_blocks)])
        self.queries = nn.ParameterList([nn.Parameter(torch.zeros(d_model)) for _ in range(n_blocks)])
        self.cur_bias = nn.Parameter(torch.full((n_blocks,), 2.0))

    def mix(self, blk_idx: int, states: list) -> torch.Tensor:
        # states: list of M cumulative block states [x_0, x_3, ..., x_cur], each [B, S, D]
        S_stk = torch.stack(states, dim=0)  # [M, B, S, D]
        K = self.norms[blk_idx](S_stk).float()
        q = self.queries[blk_idx].float()
        logits = (K * q.view(1, 1, 1, -1)).sum(dim=-1) / math.sqrt(float(S_stk.shape[-1]))  # [M, B, S]
        logits[-1] = logits[-1] + self.cur_bias[blk_idx].float()
        w = F.softmax(logits, dim=0).to(S_stk.dtype).unsqueeze(-1)  # [M, B, S, 1]
        return (w * S_stk).sum(dim=0)


class WardEngramV2Memory(nn.Module):
    """Ward-Engram v2/v3: Multi-Resolution Streams x 4-Head Bloom Prime Hashing.

    v3 (--engram-v3) fixes v2 hash-collision saturation:
      - Drops redundant char/suffix streams (already covered by Canon-A/B + f4/l4 input bytes)
      - Halves d_head (16 -> 8) and widens hash tables 4x (262K-524K buckets) at ~same VRAM!
      - Always uses 1 fused lookup table + optional Engram dropout to prevent sparse overfitting!
    """

    def __init__(self, geom: dict, cut: dict, f4: torch.Tensor, l4: torch.Tensor,
                 d_head: int = 16, scale_mult: float = 1.0,
                 use_ortho: bool = False, fused_table: bool = False,
                 v3_mode: bool = False, dropout: float = 0.0):
        super().__init__()
        V = int(geom["V"])
        C = int(cut["C"])
        self.bos_tok = V
        self.bos_c = C
        self.use_ortho = use_ortho
        self.v3_mode = v3_mode
        self.fused = fused_table or v3_mode
        self.dropout_p = float(dropout)
        if v3_mode:
            d_head = 8

        l2c = torch.cat([cut["leaf_to_concept"].long(), torch.tensor([C], dtype=torch.long)], dim=0)
        l2s, n_super = build_ward_super_map(geom, cut, climb=3)
        self.n_super = n_super
        self.register_buffer("leaf_to_concept", l2c)
        self.register_buffer("leaf_to_super", l2s)

        # Pack first 4 UTF-8 bytes and last 4 UTF-8 bytes of every symbol into deterministic int64 keys!
        mult4 = torch.tensor([1, 257, 257 * 257, 257 * 257 * 257], dtype=torch.int64)
        f4_key = (f4.long() * mult4).sum(dim=-1)  # [V+1]
        l4_key = (l4.long() * mult4).sum(dim=-1)  # [V+1]
        self.register_buffer("tok_f4_key", f4_key)
        self.register_buffer("tok_l4_key", l4_key)

        def _sz(base_p: int) -> int:
            return max(4099, int(round(base_p * scale_mult)) | 1)

        self.n_heads = 4
        self.d_head = d_head
        P_SEEDS = [
            (2654435761, 2246822519, 3266489917, 668265263),
            (374761393,  1597334677, 2654435761, 2246822519),
            (3266489917, 668265263,  374761393,  1597334677),
            (1597334677, 2654435761, 668265263,  3266489917),
        ]
        self.p_seeds = P_SEEDS

        if self.v3_mode:
            # 4x wider low-collision tables at d_head=8 (~44.0M params @ scale_mult=0.75, e_dim=192 -> 2.7x faster gates!)
            self.specs = [
                ("ex2",     _sz(524287)),  # (p1, p2) exact superword bigram
                ("c2",      _sz(262147)),  # (c1, c2) KinToken Concept bigram
                ("c3",      _sz(524269)),  # (c1, c2, c3) KinToken Concept trigram
                ("c_skip",  _sz(262139)),  # (c1, c3) Concept skip-bigram
                ("s3",      _sz(131071)),  # (s1, s2, s3) Super-Concept trigram
            ]
            if self.use_ortho:
                self.specs.append(("ortho_m2", _sz(131063)))
        else:
            self.specs = [
                ("ex2",     _sz(131071)),  # (p1, p2) exact superword bigram
                ("c2",      _sz(65537)),   # (c1, c2) Ward Concept bigram
                ("c3",      _sz(131063)),  # (c1, c2, c3) Ward Concept trigram
                ("c_skip",  _sz(65521)),   # (c1, c3) Ward Concept skip-bigram (discontinuous syntax!)
                ("s3",      _sz(32771)),   # (s1, s2, s3) Ward Super-Cluster trigram
                ("utf8_b2", _sz(131059)),  # (l4(p2), f4(p1), l4(p1)) UTF-8 boundary char-n-gram
                ("suf_c2",  _sz(65519)),   # (l4(p1), c1, c2) morphological suffix + Concept bigram
            ]
            if self.use_ortho:
                # Causal surface-mode transition stream: (p1, prev_mode1, prev_mode2)
                self.specs.append(("ortho_m2", _sz(65519)))

        self.e_dim = len(self.specs) * self.n_heads * d_head

        if self.fused:
            offsets = []
            cur = 0
            for _name, sz in self.specs:
                for _hi in range(self.n_heads):
                    offsets.append(cur)
                    cur += sz
            self.fused_offsets = offsets
            self.fused_table = nn.Embedding(cur, d_head)
            nn.init.normal_(self.fused_table.weight, std=0.02)
            self.tables = None
        else:
            tables = nn.ModuleDict()
            for name, sz in self.specs:
                for hi in range(self.n_heads):
                    t = nn.Embedding(sz, d_head)
                    nn.init.normal_(t.weight, std=0.02)
                    tables[f"{name}_h{hi}"] = t
            self.tables = tables
            self.fused_table = None
            self.fused_offsets = None

    def forward(self, toks: torch.Tensor, doc_ids: torch.Tensor = None, modes: torch.Tensor = None) -> torch.Tensor:
        p1 = _shift_prev_k(toks, 1, self.bos_tok, doc_ids=doc_ids)
        p2 = _shift_prev_k(toks, 2, self.bos_tok, doc_ids=doc_ids)
        p3 = _shift_prev_k(toks, 3, self.bos_tok, doc_ids=doc_ids)

        c1 = self.leaf_to_concept[p1]; c2 = self.leaf_to_concept[p2]; c3 = self.leaf_to_concept[p3]
        s1 = self.leaf_to_super[p1]; s2 = self.leaf_to_super[p2]; s3 = self.leaf_to_super[p3]

        lookup_ids = {
            "ex2":     [p1, p2],
            "c2":      [c1, c2],
            "c3":      [c1, c2, c3],
            "c_skip":  [c1, c3],
            "s3":      [s1, s2, s3],
        }
        if not self.v3_mode:
            f4_1 = self.tok_f4_key[p1]; l4_1 = self.tok_l4_key[p1]; l4_2 = self.tok_l4_key[p2]
            lookup_ids["utf8_b2"] = [l4_2, f4_1, l4_1]
            lookup_ids["suf_c2"] = [l4_1, c1, c2]
        if self.use_ortho:
            if modes is not None:
                m1 = _shift_prev_k(modes, 1, 6, doc_ids=doc_ids)
                m2 = _shift_prev_k(modes, 2, 6, doc_ids=doc_ids)
            else:
                m1 = torch.full_like(p1, 6)
                m2 = torch.full_like(p1, 6)
            lookup_ids["ortho_m2"] = [p1, m1, m2]

        if self.fused:
            idx_all = []
            k_slot = 0
            for name, sz in self.specs:
                ids = lookup_ids[name]
                k_ord = len(ids)
                for hi in range(self.n_heads):
                    idx_all.append(_hash_ngram(ids, self.p_seeds[hi][:k_ord], sz) + self.fused_offsets[k_slot])
                    k_slot += 1
            out = self.fused_table(torch.stack(idx_all, dim=-1)).flatten(-2)
        else:
            parts = []
            for name, sz in self.specs:
                ids = lookup_ids[name]
                k_ord = len(ids)
                for hi in range(self.n_heads):
                    idx = _hash_ngram(ids, self.p_seeds[hi][:k_ord], sz)
                    parts.append(self.tables[f"{name}_h{hi}"](idx))
            out = torch.cat(parts, dim=-1)

        if self.training and self.dropout_p > 0.0:
            out = F.dropout(out, p=self.dropout_p, training=True)
        return out


class WardClusterLM(nn.Module):
    def __init__(
        self,
        geom: dict,
        cut: dict,
        extras: dict,
        f4: torch.Tensor,
        l4: torch.Tensor,
        blen: torch.Tensor,
        d_model: int = 640,
        n_layers: int = 12,
        n_heads: int = 10,
        d_leaf: int = 256,
        leaf_rank: int = 32,
        tok_in_rank: int = 24,
        softcap: float = 30.0,
        modern_backbone: bool = False,
        engram_v2: bool = False,
        engram_layers: tuple = (0, 3, 7),
        engram_scale: float = 1.0,
        engram_to_detail: bool = True,
        same_concept_mem: bool = False,
        use_moe: bool = False,
        moe_experts: int = 8,
        moe_topk: int = 2,
        ward_moe_prior: bool = True,
        moe_soft_proto: dict = None,
        ortho_types: torch.Tensor = None,
        ortho_logprior: torch.Tensor = None,
        untie_concept_head: bool = False,
        tie_tok_id: bool = False,
        drop_wsum: bool = False,
        fast_ortho_head: bool = False,
        fused_engram: bool = False,
        engram_ortho: bool = False,
        engram_v3: bool = False,
        engram_dropout: float = 0.0,
        in_doc_copy: bool = False,
        super_mtp: int = 0,
        super_mtp_weight: float = 0.15,
        use_white_matter: bool = False,
        wm_kv_channels: int = 6,
        wm_kv_heads: int = 0,
        wm_passes: int = 3,
        wm_grad_passes: int = 2,
        wm_cyclic_groups: int = 8,
        wm_ckpt: str = "first",
        n_kv_heads: int = 0,
        kv_share_mode: str = "none",
        swa_window: int = 0,
        swa_global_every: int = 4,
        use_grouped_mm: bool = False,
        use_flex_attn: bool = False,
        delta_layers: tuple = (),
        delta_heads: int = 4,
        delta_dim: int = 32,
        delta_kdim: int = 0,
        async_bus_taps: tuple = (),
        async_bus_dim: int = 128,
        async_bus_experts: int = 4,
        async_bus_hexp: int = 1024,
        concept_detail_groups: torch.Tensor = None,
        leaf_expert_rank: int = 96,
        moe_h_exp: int = 0,
        mode_detector: nn.Module = None,
        max_seq: int = 1024,
    ):
        super().__init__()
        V = int(geom["V"])
        C = int(cut["C"])
        max_K = int(cut["max_K"])
        self.V = V; self.bos_id = V; self.C = C; self.max_K = max_K
        self.d_model = d_model; self.n_layers = n_layers; self.n_heads = n_heads
        self.d_leaf = d_leaf; self.leaf_rank = leaf_rank; self.tok_in_rank = tok_in_rank
        self.softcap = softcap
        self.use_white_matter = use_white_matter
        self.modern_backbone = (modern_backbone or use_moe) and (not use_white_matter)
        self.use_engram_v2 = engram_v2 or engram_v3
        self.engram_v3 = engram_v3
        self.engram_dropout = float(engram_dropout)
        self.engram_layers = tuple(int(x) for x in engram_layers)
        self.engram_to_detail = engram_to_detail and self.use_engram_v2
        self.same_concept_mem = same_concept_mem
        self.in_doc_copy = in_doc_copy
        self.use_moe = use_moe
        self.moe_experts = moe_experts
        self.moe_topk = moe_topk
        self.ward_moe_prior = ward_moe_prior and use_moe
        self.untie_concept_head = untie_concept_head
        self.tie_tok_id = tie_tok_id
        self.drop_wsum = drop_wsum
        self.fast_ortho_head = fast_ortho_head
        self.fused_engram = fused_engram or engram_v3
        self.engram_ortho = engram_ortho and (ortho_types is not None)
        self.super_mtp = int(super_mtp)
        self.super_mtp_weight = float(super_mtp_weight)
        self.n_kv_heads = int(n_kv_heads) if (n_kv_heads and n_kv_heads > 0) else int(n_heads)
        self.kv_share_mode = str(kv_share_mode)
        self.swa_window = int(swa_window)
        self.swa_global_every = max(1, int(swa_global_every))
        self.use_grouped_mm = bool(use_grouped_mm)
        self.use_flex_attn = bool(use_flex_attn)
        self.delta_layers = tuple(int(x) for x in delta_layers)
        self.delta_heads = int(delta_heads)
        self.delta_dim = int(delta_dim)
        self.delta_kdim = int(delta_kdim) if (delta_kdim and delta_kdim > 0) else int(delta_dim)
        self.async_bus_taps = tuple((int(a), int(b)) for a, b in async_bus_taps)
        self.use_leaf_experts = (concept_detail_groups is not None)
        self.moe_h_exp = int(moe_h_exp)
        if mode_detector is not None:
            for p in mode_detector.parameters():
                p.requires_grad_(False)
            mode_detector.eval()
            self.mode_detector = mode_detector
            self.mode_dim = int(mode_detector.n_out)
            self.mode_in_proj = nn.Linear(self.mode_dim, d_model, bias=False)
            nn.init.zeros_(self.mode_in_proj.weight)
        else:
            self.mode_detector = None
            self.mode_dim = 0
            self.mode_in_proj = None
        self._flex_fn = None
        if self.use_flex_attn:
            from torch.nn.attention.flex_attention import flex_attention
            self._flex_fn = torch.compile(flex_attention)

        if self.ward_moe_prior:
            if moe_soft_proto is not None:
                assert int(moe_soft_proto["E"]) == moe_experts, f"Proto E={moe_soft_proto['E']} != {moe_experts}"
                self.register_buffer("leaf_to_branch", moe_soft_proto["hard_branch"].long())
                self.register_buffer("soft_proto_Q", moe_soft_proto["soft_Q"].float())
                self.ward_branch_shares = list(moe_soft_proto["shares"])
            else:
                l2b, b_shares = build_ward_branch_map(geom, extras, n_experts=moe_experts)
                self.register_buffer("leaf_to_branch", l2b)
                self.soft_proto_Q = None
                self.ward_branch_shares = b_shares
        else:
            self.leaf_to_branch = None
            self.soft_proto_Q = None
            self.ward_branch_shares = []

        # Frozen O(1) Ward Cluster buffers
        l2c = torch.cat([cut["leaf_to_concept"].long(), torch.tensor([C], dtype=torch.long)], dim=0)
        self.register_buffer("leaf_to_concept", l2c)
        self.register_buffer("cluster_members", cut["cluster_members"].long())    # [C, max_K]
        self.register_buffer("cluster_valid", cut["cluster_valid"].bool())        # [C, max_K]
        self.register_buffer("cluster_size", cut["cluster_size"].long())          # [C]
        self.register_buffer("leaf_slot", cut["leaf_slot"].long())                # [V]
        self.register_buffer("leaf_log_prior", cut["leaf_log_prior"].float())     # [V]

        # Frozen O(1) leaf geometric + orthographic + UTF-8 byte buffers (with BOS row at index V)
        te = torch.cat([extras["tok_emb128"].half(), torch.zeros(1, 128, dtype=torch.float16)], dim=0)
        lo8 = torch.cat([extras["leaf_ortho8"].half(), torch.zeros(1, 8, dtype=torch.float16)], dim=0)
        self.register_buffer("tok_emb128", te)
        if not self.drop_wsum:
            ws = torch.cat([geom["tok_w_sum"].half(), torch.zeros(1, 128, dtype=torch.float16)], dim=0)
            self.register_buffer("tok_w_sum", ws)
        else:
            self.tok_w_sum = None
        self.register_buffer("leaf_ortho8", lo8)
        self.register_buffer("tok_f4", f4.long())
        self.register_buffer("tok_l4", l4.long())
        self.register_buffer("tok_len", blen.long())

        # =====================================================================
        # PART 1: Input Representation (Concept + Orthographic/UTF-8 Detail + Factorized Word ID)
        # =====================================================================
        self.emb_concept = nn.Embedding(C + 1, d_model)
        nn.init.normal_(self.emb_concept.weight, std=0.02)
        if self.untie_concept_head:
            self.lm_head_c = nn.Linear(d_model, C, bias=False)
            with torch.no_grad():
                self.lm_head_c.weight.copy_(self.emb_concept.weight[:C])
        else:
            self.lm_head_c = None

        self.emb_byte = nn.Embedding(257, 16)
        self.emb_len = nn.Embedding(65, 16)
        nn.init.normal_(self.emb_byte.weight, std=0.04)
        nn.init.normal_(self.emb_len.weight, std=0.04)

        # Leaf raw feature dim: 280 when drop_wsum=True (-31% MLP FLOPs!), else 408
        leaf_raw_dim = (128 if self.drop_wsum else 256) + 8 + 16 + 64 + 64
        self.in_det_w13 = nn.Linear(leaf_raw_dim, 2 * d_model, bias=False)
        self.in_det_w2 = nn.Linear(d_model, d_model, bias=False)
        self.in_det_norm = RMSNorm(d_model)
        self.in_det_gate = nn.Parameter(torch.full((d_model,), 0.20))

        if self.tie_tok_id:
            r_id = max(int(tok_in_rank), int(leaf_rank), 16)
            self.tok_id_rank = r_id
            self.emb_tok_id = nn.Embedding(V + 1, r_id)
            nn.init.zeros_(self.emb_tok_id.weight)
            self.emb_tok_low = None
            self.emb_tok_up = nn.Linear(r_id, d_model, bias=False)
            nn.init.normal_(self.emb_tok_up.weight, std=0.05 / math.sqrt(r_id))
        elif tok_in_rank > 0:
            self.tok_id_rank = int(tok_in_rank)
            self.emb_tok_id = None
            self.emb_tok_low = nn.Embedding(V + 1, tok_in_rank)
            nn.init.zeros_(self.emb_tok_low.weight)
            self.emb_tok_up = nn.Linear(tok_in_rank, d_model, bias=False)
            nn.init.normal_(self.emb_tok_up.weight, std=0.05 / math.sqrt(tok_in_rank))
        else:
            self.tok_id_rank = 0
            self.emb_tok_id = None
            self.emb_tok_low = None
            self.emb_tok_up = None

        self.in_norm = RMSNorm(d_model) if modern_backbone else None

        # =====================================================================
        # PART 2: Transformer Core Backbone (Standard vs Modern 2025-2026!)
        # =====================================================================
        dh = d_model // n_heads
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dh, 2).float() / dh))
        pos = torch.arange(max_seq + 4).float()
        ang = torch.outer(pos, inv_freq)
        self.register_buffer("rope_cos", ang.cos(), persistent=False)
        self.register_buffer("rope_sin", ang.sin(), persistent=False)

        if self.use_white_matter:
            self.wm_backbone = WhiteMatterBackbone(
                d_model=d_model, n_layers=n_layers, n_heads=n_heads,
                num_kv_channels=wm_kv_channels,
                n_kv_heads=(wm_kv_heads if wm_kv_heads > 0 else n_heads),
                num_passes=wm_passes, num_grad_passes=wm_grad_passes,
                cyclic_groups=wm_cyclic_groups, ckpt_mode=wm_ckpt,
                ffn_mult=2.75, use_moe=self.use_moe, moe_experts=moe_experts, moe_topk=moe_topk,
            )
            self.blocks = nn.ModuleList()
            self.attn_res = None
            if self.in_norm is None:
                self.in_norm = RMSNorm(d_model)
        elif self.modern_backbone:
            self.wm_backbone = None
            half_L = max(1, n_layers // 2)
            def _is_shared_kv(li: int) -> bool:
                if self.kv_share_mode == "pairs":
                    return (li % 2 == 1)
                if self.kv_share_mode == "half":
                    return (li >= half_L)
                return False
            self.kv_share_src = []
            for li in range(n_layers):
                if self.kv_share_mode == "pairs" and (li % 2 == 1):
                    self.kv_share_src.append(li - 1)
                elif self.kv_share_mode == "half" and (li >= half_L):
                    self.kv_share_src.append(li % half_L)
                else:
                    self.kv_share_src.append(-1)
            self.is_global_layer = [
                (self.swa_window <= 0) or (((li + 1) % self.swa_global_every) == 0)
                for li in range(n_layers)
            ]
            self.blocks = nn.ModuleList([
                ModernRoPEBlock(
                    d_model, n_heads, ffn_mult=2.75, use_canon=True, is_first=(li == 0),
                    use_moe=self.use_moe, moe_experts=moe_experts, moe_topk=moe_topk,
                    use_ward_prior=self.ward_moe_prior,
                    n_kv_heads=self.n_kv_heads, share_kv=_is_shared_kv(li),
                    use_grouped_mm=self.use_grouped_mm,
                    moe_h_exp=self.moe_h_exp, mode_dim=self.mode_dim,
                )
                for li in range(n_layers)
            ])
            self.blk_size = 3
            self.n_res_blocks = max(1, (n_layers + self.blk_size - 1) // self.blk_size)
            self.attn_res = BlockAttnRes(d_model, self.n_res_blocks)
        else:
            self.wm_backbone = None
            self.blocks = nn.ModuleList([CausalRoPEBlockV2(d_model, n_heads, ffn_mult=2.75) for _ in range(n_layers)])
            self.attn_res = None
        self.out_norm = RMSNorm(d_model)

        # =====================================================================
        # PART 3: Ward-Engram v2 Conditional Memory (Multi-Layer + Engram-to-Detail Highway!)
        # =====================================================================
        if self.use_engram_v2:
            self.ward_engram = WardEngramV2Memory(
                geom, cut, f4, l4, d_head=16, scale_mult=engram_scale,
                use_ortho=self.engram_ortho, fused_table=self.fused_engram,
                v3_mode=self.engram_v3, dropout=self.engram_dropout,
            )
            if self.use_white_matter:
                self.engram_gates = nn.ModuleDict({
                    "in": WardEngramLayerGate(self.ward_engram.e_dim, d_model, init_gate=0.05),
                    "out": WardEngramLayerGate(self.ward_engram.e_dim, d_model, init_gate=0.05),
                })
            else:
                self.engram_gates = nn.ModuleDict({
                    str(li): WardEngramLayerGate(self.ward_engram.e_dim, d_model, init_gate=0.05)
                    for li in self.engram_layers
                })
            if self.engram_to_detail:
                self.engram_det_proj = nn.Linear(self.ward_engram.e_dim, 128, bias=False)
                nn.init.normal_(self.engram_det_proj.weight, std=0.02)
            else:
                self.engram_det_proj = None
        else:
            self.ward_engram = None
            self.engram_gates = None
            self.engram_det_proj = None

        # =====================================================================
        # PART 3B: IGMA FastWeightDeltaMemory & Staggered AsyncThinBusSpecialists
        # =====================================================================
        if len(self.delta_layers) > 0:
            assert FastWeightDeltaMemory is not None, "FastWeightDeltaMemory not found (ensure igma repo or delta_memory.py is on path!)"
            self.delta_gates = nn.ModuleDict({
                str(li): FastWeightDeltaMemory(
                    d_model=d_model, n_heads=self.delta_heads,
                    d_k=self.delta_kdim, d_v=self.delta_dim,
                    d_bus=128, chunk_size=64, init_gate=0.05,
                )
                for li in self.delta_layers
            })
        else:
            self.delta_gates = None

        if len(self.async_bus_taps) > 0:
            assert AsyncThinBusSpecialist is not None, "AsyncThinBusSpecialist not found!"
            self.async_specialists = nn.ModuleList([
                AsyncThinBusSpecialist(
                    d_model=d_model, d_bus=async_bus_dim,
                    n_experts=async_bus_experts, top_k=2,
                    h_exp=async_bus_hexp, init_gate=0.05,
                )
                for _ in self.async_bus_taps
            ])
        else:
            self.async_specialists = None

        # Optional Stack-Native S=2,048 Super-Cluster Multi-Token Prediction (t+2..t+1+K, zero inference cost!)
        if self.super_mtp > 0:
            l2s, n_super = build_ward_super_map(geom, cut, climb=3)
            self.n_super_mtp = int(n_super)
            self.register_buffer("leaf_to_super_mtp", l2s[:V])
            self.super_mtp_projs = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(d_model, d_model // 2, bias=False),
                    nn.SiLU(),
                    RMSNorm(d_model // 2),
                )
                for _ in range(self.super_mtp)
            ])
            self.super_mtp_heads = nn.ModuleList([
                nn.Linear(d_model // 2, self.n_super_mtp, bias=False)
                for _ in range(self.super_mtp)
            ])
            for hd in self.super_mtp_heads:
                nn.init.normal_(hd.weight, std=0.02)
        else:
            self.n_super_mtp = 0
            self.leaf_to_super_mtp = None
            self.super_mtp_projs = None
            self.super_mtp_heads = None

        # =====================================================================
        # PART 4: Level-2 Flat Ward-Cluster Softmax (Replaces Binary DetailBitNet + NodeHyperNet!)
        # =====================================================================
        self.prev_det_proj = nn.Linear(d_model, 256, bias=False)
        det_ctx_in = d_model + d_model + 256 + (128 if self.engram_to_detail else 0)
        self.det_ctx_w13 = nn.Linear(det_ctx_in, 2 * d_model, bias=False)
        self.det_ctx_w2 = nn.Linear(d_model, d_leaf, bias=False)
        self.det_ctx_norm = RMSNorm(d_leaf)
        if self.use_leaf_experts:
            assert ConceptGroupLeafExperts is not None, "ConceptGroupLeafExperts not found!"
            self.register_buffer("concept_detail_groups", concept_detail_groups.long())
            self.leaf_detail_experts = ConceptGroupLeafExperts(
                in_dim=det_ctx_in, d_leaf=d_leaf, n_groups=4, rank=int(leaf_expert_rank),
            )
        else:
            self.concept_detail_groups = None
            self.leaf_detail_experts = None

        # Geometric/Orthographic/UTF-8 Leaf Key Encoder (shared across all 530K leaves!)
        self.leaf_key_w13 = nn.Linear(leaf_raw_dim, 2 * d_leaf, bias=False)
        self.leaf_key_w2 = nn.Linear(d_leaf, d_leaf, bias=False)
        self.leaf_key_norm = RMSNorm(d_leaf)
        self.leaf_geo_scale = nn.Parameter(torch.tensor(0.5))

        # Exact Factorized Per-Leaf Learned Output Residual (optionally tied with input emb_tok_id!)
        if self.tie_tok_id:
            self.leaf_out_u = None
            self.leaf_out_v = nn.Linear(self.tok_id_rank, d_leaf, bias=False)
            nn.init.normal_(self.leaf_out_v.weight, std=0.25 / math.sqrt(self.tok_id_rank))
        else:
            self.leaf_out_u = nn.Embedding(V, leaf_rank)
            nn.init.zeros_(self.leaf_out_u.weight)
            self.leaf_out_v = nn.Linear(leaf_rank, d_leaf, bias=False)
            nn.init.normal_(self.leaf_out_v.weight, std=0.25 / math.sqrt(leaf_rank))
        self.leaf_out_b = nn.Parameter(torch.zeros(V, dtype=torch.float32))

        # Optional Factorized Orthographic Surface Mode (Option B: End-to-End Joint Surface Head!)
        self.use_ortho = (ortho_types is not None)
        if self.use_ortho:
            self.register_buffer("ortho_types", ortho_types.long())  # [V] in {0,1,2,3}
            self.register_buffer("ortho_logprior", ortho_logprior.float())  # [V, 6]
            vmask = torch.tensor([
                [True,  False, False, False, False, False],  # 0: FIXED
                [True,  True,  False, False, False, False],  # 1: SPACE_ONLY (2 modes)
                [True,  True,  True,  True,  True,  True ],  # 2: LATIN_FULL (6 modes)
                [True,  True,  True,  False, False, False],  # 3: SUBWORD_CASE (3 modes)
            ], dtype=torch.bool)
            self.register_buffer("ortho_valid_mask", vmask)
            self.emb_ortho = nn.Embedding(7, d_model)  # 0..5 + 6=BOS
            nn.init.normal_(self.emb_ortho.weight, std=0.02)
            self.prev_mode_det = nn.Embedding(7, 256)
            nn.init.normal_(self.prev_mode_det.weight, std=0.02)
            if self.fast_ortho_head:
                id_dim = self.tok_id_rank if self.tie_tok_id else leaf_rank
                ortho_in = d_model + d_model + 256 + 8 + id_dim
            else:
                ortho_in = d_model + d_model + 256 + d_leaf
            self.ortho_w13 = nn.Linear(ortho_in, 2 * 256, bias=False)
            self.ortho_w2 = nn.Linear(256, 6, bias=False)
            nn.init.zeros_(self.ortho_w2.weight)
            self.ortho_tok_delta = nn.Parameter(torch.zeros(V, 6, dtype=torch.float32))
        else:
            self.emb_ortho = None
            self.prev_mode_det = None
            self.ortho_w13 = None
            self.ortho_w2 = None
            self.ortho_tok_delta = None

        # Strictly-Causal In-Document Dynamic N-Gram Copy Pointer (zero external index, 0.00e+00 leak!)
        # Matches past (v_{t-1}), (v_{t-1}, v_{t-2}), and (c_{t-1}, c_{t-2}) strictly at j < t in the SAME doc,
        # boosting both Level-1 Concept logits and Level-2 Kin Leaf logits with context-gated log1p recency!
        if self.in_doc_copy:
            self.copy_c_gate = nn.Linear(d_model, 1, bias=True)
            self.copy_l_gate = nn.Linear(d_model, 1, bias=True)
            nn.init.zeros_(self.copy_c_gate.weight)
            nn.init.constant_(self.copy_c_gate.bias, -1.5)  # gentle ~0.18 init gate
            nn.init.zeros_(self.copy_l_gate.weight)
            nn.init.constant_(self.copy_l_gate.bias, -1.5)
            self.copy_w_tok1 = nn.Parameter(torch.tensor(0.35))
            self.copy_w_tok2 = nn.Parameter(torch.tensor(1.50))
            self.copy_w_con2 = nn.Parameter(torch.tensor(0.50))
            self.copy_w_lrep = nn.Parameter(torch.tensor(0.30))
            self.copy_decay = nn.Parameter(torch.tensor(0.25))
            self.copy_c_scale = nn.Parameter(torch.tensor(2.0))
            self.copy_l_scale = nn.Parameter(torch.tensor(2.0))
        else:
            self.copy_c_gate = None
            self.copy_l_gate = None

        # Optional Strictly-Causal In-Doc Same-Concept Leaf Copy Cache (direct slot probability boost!)
        if same_concept_mem:
            self.mem_q = nn.Linear(d_model, 64, bias=False)
            self.mem_k = nn.Linear(d_model, 64, bias=False)
            self.mem_q_norm = RMSNorm(64)
            self.mem_k_norm = RMSNorm(64)
            self.mem_decay = nn.Parameter(torch.tensor(0.25))
            self.mem_gain = nn.Parameter(torch.tensor(0.0))
            self.mem_sharp = nn.Parameter(torch.tensor(2.0))
        else:
            self.mem_q = None

    def concept_head_weight(self) -> torch.Tensor:
        return self.lm_head_c.weight if self.lm_head_c is not None else self.emb_concept.weight[:self.C]

    def _leaf_raw_feats(self, idx_t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        # Works for any shape [*dims]
        orig_shape = idx_t.shape
        flat = idx_t.reshape(-1)
        parts = [self.tok_emb128[flat].to(dt)]
        if self.tok_w_sum is not None:
            parts.append(self.tok_w_sum[flat].to(dt))
        parts.extend([
            self.leaf_ortho8[flat].to(dt),
            self.emb_len(self.tok_len[flat]).to(dt),
            self.emb_byte(self.tok_f4[flat]).reshape(-1, 64).to(dt),
            self.emb_byte(self.tok_l4[flat]).reshape(-1, 64).to(dt),
        ])
        return torch.cat(parts, dim=-1).view(*orig_shape, -1)

    def _tok_id_vec(self, ids: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        if self.emb_tok_id is not None:
            return self.emb_tok_id(ids).to(dt)
        return self.leaf_out_u(ids).to(dt)

    def _compute_leaf_keys(self, leaf_ids: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        raw = self._leaf_raw_feats(leaf_ids, dt)
        u, g = self.leaf_key_w13(raw).chunk(2, dim=-1)
        k_geo = self.leaf_key_norm(self.leaf_key_w2(F.silu(u) * g)) * self.leaf_geo_scale.to(dt)
        k_id = self.leaf_out_v(self._tok_id_vec(leaf_ids, dt))
        return k_geo + k_id

    @torch.no_grad()
    def materialize_all_leaf_keys(self, chunk: int = 65536):
        dev = self.emb_concept.weight.device
        dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
        W = torch.empty((self.V, self.d_leaf), device=dev, dtype=dt)
        for s in range(0, self.V, chunk):
            e = min(self.V, s + chunk)
            ids = torch.arange(s, e, device=dev, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                W[s:e] = self._compute_leaf_keys(ids, dt).to(dt)
        return W

    def encode_streams(self, toks: torch.Tensor, doc_ids=None, pos_ids=None, modes: torch.Tensor = None):
        B, S = toks.shape
        dev = toks.device
        prev1 = _shift_prev_k(toks, 1, self.bos_id, doc_ids=doc_ids)
        c1 = self.leaf_to_concept[prev1]
        x_c = self.emb_concept(c1)
        dt = x_c.dtype

        raw1 = self._leaf_raw_feats(prev1, dt)
        u1, g1 = self.in_det_w13(raw1).chunk(2, dim=-1)
        det_emb1 = self.in_det_norm(self.in_det_w2(F.silu(u1) * g1))
        x_core = x_c + det_emb1 * self.in_det_gate.to(dt)
        if self.emb_tok_id is not None:
            x_core = x_core + self.emb_tok_up(self.emb_tok_id(prev1).to(dt))
        elif self.emb_tok_low is not None:
            x_core = x_core + self.emb_tok_up(self.emb_tok_low(prev1).to(dt))
        prev_mode = _shift_prev_k(modes, 1, 6, doc_ids=doc_ids) if (self.use_ortho and modes is not None) else None
        if prev_mode is not None:
            x_core = x_core + self.emb_ortho(prev_mode).to(dt)
        if self.mode_detector is not None:
            with torch.no_grad():
                _, _, mode_probs = self.mode_detector(toks, doc_ids=doc_ids, modes=modes)
            mode_probs = mode_probs.to(dt)
            x_core = x_core + self.mode_in_proj(mode_probs)
        else:
            mode_probs = None
        if self.in_norm is not None:
            x_core = self.in_norm(x_core)
        prev_det = self.prev_det_proj(det_emb1)
        if prev_mode is not None:
            prev_det = prev_det + self.prev_mode_det(prev_mode).to(dt)

        e_ngram = self.ward_engram(toks, doc_ids=doc_ids, modes=modes) if self.ward_engram is not None else None
        if self.ward_moe_prior and self.leaf_to_branch is not None:
            ward_ema, prev_b = compute_causal_ward_ema(
                prev1, self.leaf_to_branch, self.moe_experts, doc_ids=doc_ids, soft_Q=self.soft_proto_Q
            )
        else:
            ward_ema, prev_b = None, None

        idx = torch.arange(S, device=dev)
        dist = idx[:, None] - idx[None, :]
        causal = dist >= 0
        need_swa = (self.modern_backbone and self.swa_window > 0)
        if doc_ids is None:
            attn_mask = None
            attn_mask_swa = ((dist >= 0) & (dist < self.swa_window)).unsqueeze(0).unsqueeze(1) if need_swa else None
            cos = self.rope_cos[:S].unsqueeze(0).unsqueeze(0).to(dt)
            sin = self.rope_sin[:S].unsqueeze(0).unsqueeze(0).to(dt)
        else:
            same_doc = (doc_ids[:, :, None] == doc_ids[:, None, :])
            attn_mask = (causal.unsqueeze(0) & same_doc).unsqueeze(1)
            attn_mask_swa = (((dist >= 0) & (dist < self.swa_window)).unsqueeze(0) & same_doc).unsqueeze(1) if need_swa else None
            p_cl = pos_ids.clamp(0, self.rope_cos.shape[0] - 1)
            cos = self.rope_cos[p_cl].unsqueeze(1).to(dt)
            sin = self.rope_sin[p_cl].unsqueeze(1).to(dt)

        block_mask_global = None
        block_mask_swa = None
        if self.modern_backbone and self._flex_fn is not None and x_core.is_cuda:
            from torch.nn.attention.flex_attention import create_block_mask
            if doc_ids is None:
                def _mask_g(b, h, q_idx, kv_idx):
                    return q_idx >= kv_idx
                block_mask_global = create_block_mask(_mask_g, B=None, H=None, Q_LEN=S, KV_LEN=S, device=dev)
                if need_swa:
                    W = self.swa_window
                    def _mask_s(b, h, q_idx, kv_idx):
                        return (q_idx >= kv_idx) & ((q_idx - kv_idx) < W)
                    block_mask_swa = create_block_mask(_mask_s, B=None, H=None, Q_LEN=S, KV_LEN=S, device=dev)
            else:
                def _mask_g(b, h, q_idx, kv_idx):
                    return (q_idx >= kv_idx) & (doc_ids[b, q_idx] == doc_ids[b, kv_idx])
                block_mask_global = create_block_mask(_mask_g, B=B, H=None, Q_LEN=S, KV_LEN=S, device=dev)
                if need_swa:
                    W = self.swa_window
                    def _mask_s(b, h, q_idx, kv_idx):
                        return (q_idx >= kv_idx) & ((q_idx - kv_idx) < W) & (doc_ids[b, q_idx] == doc_ids[b, kv_idx])
                    block_mask_swa = create_block_mask(_mask_s, B=B, H=None, Q_LEN=S, KV_LEN=S, device=dev)

        x = x_core
        v0 = None
        if self.use_white_matter:
            doc_masks = _precompute_doc_masks(doc_ids, S, dt)
            if self.engram_gates is not None and "in" in self.engram_gates:
                x = self.engram_gates["in"](x, e_ngram, doc_ids=doc_ids, doc_masks=doc_masks)
            x = self.wm_backbone(x, cos, sin, doc_ids=doc_ids)
            if self.engram_gates is not None and "out" in self.engram_gates:
                x = self.engram_gates["out"](x, e_ngram, doc_ids=doc_ids, doc_masks=doc_masks)
        elif self.modern_backbone:
            doc_masks = _precompute_doc_masks(doc_ids, S, dt)
            block_states = [x_core]
            kv_bank = [None] * len(self.blocks)
            async_pending = {}  # tap_idx -> delta_bus packet computed asynchronously from L_send!
            for li, blk in enumerate(self.blocks):
                if li > 0 and (li % self.blk_size == 0):
                    block_states.append(x)
                    x = self.attn_res.mix(li // self.blk_size - 1, block_states)
                src_i = self.kv_share_src[li]
                s_kv = kv_bank[src_i] if src_i >= 0 else None
                is_g = self.is_global_layer[li]
                a_mask = attn_mask if is_g else attn_mask_swa
                b_mask = block_mask_global if is_g else block_mask_swa
                x, v0, kv_cur = blk(
                    x, cos, sin, attn_mask=a_mask, doc_ids=doc_ids, doc_masks=doc_masks,
                    v0=v0, ward_ema=ward_ema, prev_b=prev_b,
                    shared_kv=s_kv, block_mask=b_mask, flex_fn=self._flex_fn,
                    mode_probs=mode_probs,
                )
                kv_bank[li] = kv_cur
                if self.engram_gates is not None and str(li) in self.engram_gates:
                    x = self.engram_gates[str(li)](x, e_ngram, doc_ids=doc_ids, doc_masks=doc_masks)
                if self.delta_gates is not None and str(li) in self.delta_gates:
                    x = self.delta_gates[str(li)](x, doc_ids=doc_ids)
                if self.async_specialists is not None:
                    # Merge any async specialist whose L_recv == li BEFORE sending from L_send == li
                    for ti, (l_send, l_recv) in enumerate(self.async_bus_taps):
                        if l_recv == li and ti in async_pending:
                            x = self.async_specialists[ti].merge_bus(x, async_pending.pop(ti))
                    for ti, (l_send, l_recv) in enumerate(self.async_bus_taps):
                        if l_send == li:
                            z_bus = self.async_specialists[ti].encode_bus(x)
                            delta_bus = self.async_specialists[ti].specialist_forward(z_bus)
                            if l_recv == li:
                                x = self.async_specialists[ti].merge_bus(x, delta_bus)
                            else:
                                async_pending[ti] = delta_bus
            block_states.append(x)
            x = self.attn_res.mix(len(block_states) - 2, block_states)
        else:
            for li, blk in enumerate(self.blocks):
                x = blk(x, cos, sin, attn_mask=attn_mask)
                if self.engram_gates is not None and str(li) in self.engram_gates:
                    x = self.engram_gates[str(li)](x, e_ngram, doc_ids=doc_ids)

        h_core = self.out_norm(x)
        return h_core, prev_det, e_ngram

    def compute_indoc_copy_weights(self, toks: torch.Tensor, doc_ids=None):
        """Strictly-causal in-doc n-gram match matrix [B, S, S] (nonzero ONLY for j < t, same doc, non-BOS!)."""
        B, S = toks.shape
        dev = toks.device
        prev1 = _shift_prev_k(toks, 1, self.bos_id, doc_ids=doc_ids)
        prev2 = _shift_prev_k(toks, 2, self.bos_id, doc_ids=doc_ids)
        c1 = self.leaf_to_concept[prev1]
        c2 = self.leaf_to_concept[prev2]

        idx = torch.arange(S, device=dev)
        dist = idx[:, None] - idx[None, :]  # [S, S], > 0 strictly for j < t!
        causal_strict = (dist > 0).unsqueeze(0)
        if doc_ids is not None:
            causal_strict = causal_strict & (doc_ids[:, :, None] == doc_ids[:, None, :])

        v1_ok = (prev1 != self.bos_id)
        v2_ok = v1_ok & (prev2 != self.bos_id)
        m_tok1 = causal_strict & v1_ok[:, :, None] & (prev1[:, :, None] == prev1[:, None, :])
        m_tok2 = m_tok1 & v2_ok[:, :, None] & (prev2[:, :, None] == prev2[:, None, :])
        m_con2 = (
            causal_strict
            & v2_ok[:, :, None]
            & (c1[:, :, None] == c1[:, None, :])
            & (c2[:, :, None] == c2[:, None, :])
        )

        rec = torch.exp(-F.softplus(self.copy_decay) * torch.log1p(dist.clamp(min=0).float())).unsqueeze(0)
        w1 = F.softplus(self.copy_w_tok1)
        w2 = F.softplus(self.copy_w_tok2)
        wc2 = F.softplus(self.copy_w_con2)
        score = (w1 * m_tok1.float() + w2 * m_tok2.float() + wc2 * m_con2.float()) * rec
        return score, causal_strict, rec

    @staticmethod
    def _apply_sparse_indoc_copy(lg: torch.Tensor, past_c: torch.Tensor, score: torch.Tensor, alpha_c: torch.Tensor) -> torch.Tensor:
        """Exact sparse replacement for buf.scatter_add_(1, past_c, score) (~98% of score entries are exact 0!)."""
        nz = score > 0
        if not nz.any():
            return lg
        r_nz, c_nz = nz.nonzero(as_tuple=True)
        C = lg.shape[1]
        flat_idx = r_nz * C + past_c[r_nz, c_nz]
        buf = torch.zeros_like(lg)
        buf.view(-1).index_add_(0, flat_idx, score[r_nz, c_nz])
        return lg + alpha_c * torch.log1p(buf)

    def compute_concept_logits(self, h_core: torch.Tensor, toks: torch.Tensor = None, doc_ids=None) -> torch.Tensor:
        logits_c = F.linear(h_core, self.concept_head_weight()).float()
        if self.in_doc_copy and toks is not None:
            B, S, _ = h_core.shape
            score, _, _ = self.compute_indoc_copy_weights(toks, doc_ids=doc_ids)  # [B, S, S]
            tgt_c = self.leaf_to_concept[toks]                                     # [B, S]
            alpha_c = torch.sigmoid(self.copy_c_gate(h_core).float()) * F.softplus(self.copy_c_scale)  # [B, S, 1]
            past_c = tgt_c.unsqueeze(1).expand(B, S, S).reshape(B * S, S)
            logits_c = self._apply_sparse_indoc_copy(
                logits_c.reshape(B * S, self.C), past_c, score.reshape(B * S, S), alpha_c.reshape(B * S, 1)
            ).view(B, S, self.C)
        if self.softcap > 0.0:
            logits_c = self.softcap * torch.tanh(logits_c / self.softcap)
        return logits_c

    def compute_cluster_leaf_loss(
        self,
        h_core: torch.Tensor,
        prev_det: torch.Tensor,
        e_ngram: torch.Tensor,
        toks: torch.Tensor,
        doc_ids=None,
        W_leaf_all: torch.Tensor = None,
        copy_cache=None,
    ):
        """Exact Flat K_c-way Softmax over Ward Cluster c for all non-singleton tokens (0 bits on singletons!)."""
        tgt_c = self.leaf_to_concept[toks]  # [B, S]
        k_c = self.cluster_size[tgt_c]      # [B, S]
        is_mul = k_c > 1
        if not is_mul.any():
            return torch.zeros((), device=toks.device, dtype=torch.float32), None

        bi, ti = is_mul.nonzero(as_tuple=True)
        c_sel = tgt_c[bi, ti]          # [N]
        t_sel = toks[bi, ti]           # [N]
        h_sel = h_core[bi, ti]         # [N, D]
        pd_sel = prev_det[bi, ti]      # [N, 256]
        dt = h_sel.dtype

        c_emb = self.emb_concept(c_sel).to(dt)
        ctx_parts = [h_sel, c_emb, pd_sel.to(dt)]
        if self.engram_det_proj is not None and e_ngram is not None:
            ctx_parts.append(self.engram_det_proj(e_ngram[bi, ti].to(dt)))
        det_in = torch.cat(ctx_parts, dim=-1)
        u, g = self.det_ctx_w13(det_in).chunk(2, dim=-1)
        q_raw = self.det_ctx_w2(F.silu(u) * g)
        if self.leaf_detail_experts is not None:
            q_raw = q_raw + self.leaf_detail_experts(det_in, self.concept_detail_groups[c_sel])
        q_det = self.det_ctx_norm(q_raw).float()  # [N, d_leaf]

        # Trim K to actual max cluster size in this batch for extra speed!
        k_max_b = int(k_c[bi, ti].max().item())
        cand_ids = self.cluster_members[c_sel, :k_max_b]    # [N, K_b]
        cand_val = self.cluster_valid[c_sel, :k_max_b]      # [N, K_b]

        if W_leaf_all is not None:
            K_mat = W_leaf_all[cand_ids].float()            # [N, K_b, d_leaf]
        else:
            # Batch-unique materialization: 10x less compute & VRAM than dense [N, K_b] forward!
            uniq_ids, inv = torch.unique(cand_ids, return_inverse=True)
            K_uniq = self._compute_leaf_keys(uniq_ids, dt).float()
            K_mat = K_uniq[inv]                             # [N, K_b, d_leaf]

        scale = 1.0 / math.sqrt(float(self.d_leaf))
        logits_l = torch.bmm(K_mat, q_det.unsqueeze(-1)).squeeze(-1) * scale  # [N, K_b]
        logits_l = logits_l + self.leaf_log_prior[cand_ids] + self.leaf_out_b[cand_ids]

        # Strictly-Causal In-Doc Same-Concept Leaf Copy Boost (t' < t, same doc, same concept!)
        if self.same_concept_mem:
            B, S, _ = h_core.shape
            dev = toks.device
            idx_s = torch.arange(S, device=dev)
            dist = idx_s[:, None] - idx_s[None, :]
            valid_mem = (dist > 0).unsqueeze(0) & (tgt_c[:, :, None] == tgt_c[:, None, :])
            if doc_ids is not None:
                valid_mem = valid_mem & (doc_ids[:, :, None] == doc_ids[:, None, :])
            h_det = h_core.detach()
            qm = self.mem_q_norm(self.mem_q(h_det)).float()  # [B, S, 64]
            km = self.mem_k_norm(self.mem_k(h_det)).float()  # [B, S, 64]
            att = torch.bmm(qm, km.transpose(1, 2)) * (1.0 / 8.0) - F.softplus(self.mem_decay) * torch.log1p(dist.clamp(min=0).float()).unsqueeze(0)
            att = att.masked_fill(~valid_mem, -1e9)
            has_past = valid_mem.any(dim=-1)  # [B, S]
            w_mem = F.softmax(att, dim=-1) * has_past.unsqueeze(-1).float()  # [B, S, S]
            # Gather slot probabilities for selected (bi, ti) positions!
            w_sel = w_mem[bi, ti]              # [N, S]
            past_slots = self.leaf_slot[toks[bi]]  # [N, S] in [0..max_K-1]
            p_copy = torch.zeros((bi.shape[0], k_max_b), device=dev, dtype=torch.float32)
            # Only past positions with same concept have valid non-zero w_sel -> safe clamp!
            p_copy.scatter_add_(1, past_slots.clamp(max=k_max_b - 1), w_sel)
            gain = F.softplus(self.mem_gain - 2.0) * 4.0
            sharp = F.softplus(self.mem_sharp)
            logits_l = logits_l + gain * torch.log1p(sharp * p_copy)

        # Strictly-Causal In-Document Dynamic N-Gram Leaf Copy Boost (j < t, same doc, same concept!)
        if self.in_doc_copy:
            if copy_cache is not None:
                score_c, causal_strict, rec = copy_cache
            else:
                score_c, causal_strict, rec = self.compute_indoc_copy_weights(toks, doc_ids=doc_ids)
            same_c_past = causal_strict & (tgt_c[:, :, None] == tgt_c[:, None, :])
            w_lrep = F.softplus(self.copy_w_lrep)
            leaf_score = (score_c + w_lrep * rec) * same_c_past.float()  # [B, S, S]
            w_sel = leaf_score[bi, ti]                                    # [N, S]
            past_slots = self.leaf_slot[toks[bi]]                         # [N, S]
            p_copy = torch.zeros((bi.shape[0], k_max_b), device=toks.device, dtype=torch.float32)
            p_copy.scatter_add_(1, past_slots.clamp(max=k_max_b - 1), w_sel)
            alpha_l = torch.sigmoid(self.copy_l_gate(h_sel).float()) * F.softplus(self.copy_l_scale)
            logits_l = logits_l + alpha_l * torch.log1p(p_copy)

        if self.softcap > 0.0:
            logits_l = self.softcap * torch.tanh(logits_l / self.softcap)
        logits_l = logits_l.masked_fill(~cand_val, -1e9)

        tgt_slot = self.leaf_slot[t_sel]                    # [N] in [0..K_b-1]
        loss_d = F.cross_entropy(logits_l, tgt_slot, reduction="sum").float()
        return loss_d, logits_l

    def compute_ortho_loss(
        self,
        h_core: torch.Tensor,
        prev_det: torch.Tensor,
        toks: torch.Tensor,
        modes: torch.Tensor,
        W_leaf_all: torch.Tensor = None,
    ):
        """Exact End-to-End Joint Orthographic Surface Head P(mode | h_core, prev_det, v) [0 bits on FIXED tokens!]."""
        if not self.use_ortho or modes is None:
            return torch.zeros((), device=toks.device, dtype=torch.float32), None
        ot = self.ortho_types[toks]  # [B, S]
        is_act = ot > 0
        if not is_act.any():
            return torch.zeros((), device=toks.device, dtype=torch.float32), None

        bi, ti = is_act.nonzero(as_tuple=True)
        t_sel = toks[bi, ti]
        m_sel = modes[bi, ti]
        ot_sel = ot[bi, ti]
        h_sel = h_core[bi, ti]
        pd_sel = prev_det[bi, ti]
        dt = h_sel.dtype

        c_emb = self.emb_concept(self.leaf_to_concept[t_sel]).to(dt)
        if self.fast_ortho_head:
            # Zero redundant _compute_leaf_keys / torch.unique sync!
            oin = torch.cat([
                h_sel, c_emb, pd_sel.to(dt),
                self.leaf_ortho8[t_sel].to(dt),
                self._tok_id_vec(t_sel, dt),
            ], dim=-1)
        else:
            if W_leaf_all is not None:
                k_sel = W_leaf_all[t_sel].to(dt)
            else:
                uniq_ids, inv = torch.unique(t_sel, return_inverse=True)
                k_sel = self._compute_leaf_keys(uniq_ids, dt)[inv]
            oin = torch.cat([h_sel, c_emb, pd_sel.to(dt), k_sel], dim=-1)
        u, g = self.ortho_w13(oin).chunk(2, dim=-1)
        lg = self.ortho_w2(F.silu(u) * g).float() + self.ortho_logprior[t_sel] + self.ortho_tok_delta[t_sel]
        if self.softcap > 0.0:
            lg = self.softcap * torch.tanh(lg / self.softcap)
        vmask = self.ortho_valid_mask[ot_sel]  # [N, 6]
        lg = lg.masked_fill(~vmask, -1e9)
        loss_m = F.cross_entropy(lg, m_sel, reduction="sum").float()
        return loss_m, lg

    def compute_super_mtp_loss(self, h_core: torch.Tensor, toks: torch.Tensor, doc_ids=None):
        """Stack-native S=2,048 Super-Cluster Multi-Token Prediction (t+2..t+1+K, strictly same-doc, 0 inference cost!)."""
        if self.super_mtp <= 0:
            return torch.zeros((), device=toks.device, dtype=torch.float32)
        B, S, _ = h_core.shape
        tgt_s = self.leaf_to_super_mtp[toks]  # [B, S] in [0..n_super-1]
        tot_loss = torch.zeros((), device=toks.device, dtype=torch.float32)
        for k_idx in range(self.super_mtp):
            lag = k_idx + 1  # lag=1 predicts toks[t+1] from h_core[t] (which predicts toks[t] -> t+1 ahead!)
            if S <= lag:
                continue
            h_src = h_core[:, :-lag]
            s_tgt = tgt_s[:, lag:]
            if doc_ids is not None:
                valid = (doc_ids[:, :-lag] == doc_ids[:, lag:])
                if not valid.any():
                    continue
                h_src = h_src[valid]
                s_tgt = s_tgt[valid]
            else:
                h_src = h_src.reshape(-1, self.d_model)
                s_tgt = s_tgt.reshape(-1)
            z = self.super_mtp_projs[k_idx](h_src)
            lg = self.super_mtp_heads[k_idx](z).float()
            if self.softcap > 0.0:
                lg = self.softcap * torch.tanh(lg / self.softcap)
            tot_loss = tot_loss + F.cross_entropy(lg, s_tgt, reduction="mean")
        return tot_loss / float(self.super_mtp)

    def forward_loss(self, toks: torch.Tensor, doc_ids=None, pos_ids=None, modes: torch.Tensor = None):
        h_core, prev_det, e_ngram = self.encode_streams(toks, doc_ids=doc_ids, pos_ids=pos_ids, modes=modes)
        B, S, _ = h_core.shape
        tgt_c = self.leaf_to_concept[toks]
        # Chunked Concept CE to keep peak VRAM low!
        h_flat = h_core.reshape(-1, self.d_model)
        c_flat = tgt_c.reshape(-1)
        w_c = self.concept_head_weight()
        if self.in_doc_copy:
            copy_cache = self.compute_indoc_copy_weights(toks, doc_ids=doc_ids)  # (score, causal_strict, rec)
            copy_score = copy_cache[0]
            alpha_c_flat = (torch.sigmoid(self.copy_c_gate(h_core).float()) * F.softplus(self.copy_c_scale)).reshape(-1, 1)
            past_c_flat = tgt_c.unsqueeze(1).expand(B, S, S).reshape(-1, S)
            score_flat = copy_score.reshape(-1, S)
        else:
            copy_cache = None; alpha_c_flat = None; past_c_flat = None; score_flat = None
        loss_c = torch.zeros((), device=toks.device, dtype=torch.float32)
        chunk_sz = max(128, min(4096, (32768 * 1024) // max(self.C, 1)))
        use_ckpt_ce = (self.C >= 65536) and torch.is_grad_enabled()

        def _ce_chunk(h_sub, w_sub, c_sub, a_sub, p_sub, s_sub):
            lg = F.linear(h_sub, w_sub).float()
            if a_sub is not None:
                lg = self._apply_sparse_indoc_copy(lg, p_sub, s_sub, a_sub)
            if self.softcap > 0.0:
                lg = self.softcap * torch.tanh(lg / self.softcap)
            return F.cross_entropy(lg, c_sub, reduction="sum")

        for i in range(0, h_flat.shape[0], chunk_sz):
            j = i + chunk_sz
            h_sub = h_flat[i:j]
            c_sub = c_flat[i:j]
            a_sub = alpha_c_flat[i:j] if alpha_c_flat is not None else None
            p_sub = past_c_flat[i:j] if past_c_flat is not None else None
            s_sub = score_flat[i:j] if score_flat is not None else None
            if use_ckpt_ce:
                loss_c = loss_c + _ckpt.checkpoint(
                    _ce_chunk, h_sub, w_c, c_sub, a_sub, p_sub, s_sub, use_reentrant=False
                )
            else:
                loss_c = loss_c + _ce_chunk(h_sub, w_c, c_sub, a_sub, p_sub, s_sub)
        loss_d, _ = self.compute_cluster_leaf_loss(h_core, prev_det, e_ngram, toks, doc_ids=doc_ids, copy_cache=copy_cache)
        loss_m, _ = self.compute_ortho_loss(h_core, prev_det, toks, modes)
        loss_main = (loss_c + loss_d + loss_m) / float(B * S)
        if self.super_mtp > 0 and self.super_mtp_weight > 0.0:
            loss_mtp = self.compute_super_mtp_loss(h_core, toks, doc_ids=doc_ids)
            return loss_main + self.super_mtp_weight * loss_mtp
        return loss_main


def verify_zero_leak_cpu(model: WardClusterLM, data_dir: Path, device):
    model.eval(); model.cpu()
    dev_toks = np.fromfile(data_dir / "dev_sym_id.u32", dtype=np.uint32)
    dev_modes = np.fromfile(data_dir / "dev_sym_mode.u8", dtype=np.uint8) if model.use_ortho else None
    dsym = np.fromfile(data_dir / "dev_doc_sym_offs.u64", dtype=np.uint64)
    s0a, s0b = int(dsym[0]), min(int(dsym[1]), int(dsym[0]) + 64)
    s1a, s1b = int(dsym[1]), min(int(dsym[2]), int(dsym[1]) + 64)
    L0, L1 = s0b - s0a, s1b - s1a
    idx = np.concatenate([np.arange(s0a, s0b), np.arange(s1a, s1b)])
    t_cat = torch.from_numpy(dev_toks[idx].astype(np.int64)).unsqueeze(0)
    m_cat = torch.from_numpy(dev_modes[idx].astype(np.int64)).unsqueeze(0) if dev_modes is not None else None
    did = torch.cat([torch.zeros(L0, dtype=torch.long), torch.ones(L1, dtype=torch.long)]).unsqueeze(0)
    pid = torch.cat([torch.arange(L0), torch.arange(L1)]).unsqueeze(0)

    # Temporarily perturb zero-init weights so EVERY path (incl. OrthoMode, InDocCopy & v2 heads!) is tested non-trivially!
    saved = {}
    for nm, p in model.named_parameters():
        if any(k in nm for k in ("canon_", "attn_res.queries", "emb_tok_low", "emb_tok_id", "leaf_out_u", "mem_gain", "ortho_w2", "ortho_tok_delta", "copy_c_gate", "copy_l_gate", "delta_gates.", "async_specialists.", "leaf_detail_experts.")):
            saved[nm] = p.data.clone()
            torch.manual_seed(123)
            p.data.add_(torch.randn_like(p.data) * 0.5)

    with torch.no_grad():
        W_all = model.materialize_all_leaf_keys(chunk=131072)
        hc_f, pd_f, en_f = model.encode_streams(t_cat, doc_ids=did, pos_ids=pid, modes=m_cat)
        lc_f = model.compute_concept_logits(hc_f, toks=t_cat, doc_ids=did)
        _, ld_f = model.compute_cluster_leaf_loss(hc_f, pd_f, en_f, t_cat, doc_ids=did, W_leaf_all=W_all)
        _, lm_f = model.compute_ortho_loss(hc_f, pd_f, t_cat, m_cat, W_leaf_all=W_all)
        p_c_err = (F.softmax(lc_f[0], dim=-1).sum(dim=-1) - 1.0).abs().max().item()
        p_l_err = (F.softmax(ld_f, dim=-1).sum(dim=-1) - 1.0).abs().max().item() if ld_f is not None else 0.0
        p_m_err = (F.softmax(lm_f, dim=-1).sum(dim=-1) - 1.0).abs().max().item() if lm_f is not None else 0.0

        cut = 25
        t_cor = t_cat.clone(); t_cor[0, cut:] = (t_cor[0, cut:] + 17) % model.V
        m_cor = m_cat.clone() if m_cat is not None else None
        if m_cor is not None: m_cor[0, cut:] = 0
        hc_c, pd_c, en_c = model.encode_streams(t_cor, doc_ids=did, pos_ids=pid, modes=m_cor)
        lc_c = model.compute_concept_logits(hc_c, toks=t_cor, doc_ids=did)
        _, ld_c = model.compute_cluster_leaf_loss(hc_c, pd_c, en_c, t_cor, doc_ids=did, W_leaf_all=W_all)
        _, lm_c = model.compute_ortho_loss(hc_c, pd_c, t_cor, m_cor, W_leaf_all=W_all)
        intra_c = (lc_f[0, :cut] - lc_c[0, :cut]).abs().max().item()
        n_mul_cut = int((model.cluster_size[model.leaf_to_concept[t_cat[0, :cut]]] > 1).sum().item())
        intra_d = (ld_f[:n_mul_cut, :min(ld_f.shape[1], ld_c.shape[1])] - ld_c[:n_mul_cut, :min(ld_f.shape[1], ld_c.shape[1])]).abs().max().item() if n_mul_cut > 0 else 0.0
        intra_m = 0.0
        if lm_f is not None and lm_c is not None:
            n_om_cut = int((model.ortho_types[t_cat[0, :cut]] > 0).sum().item())
            if n_om_cut > 0:
                intra_m = (lm_f[:n_om_cut] - lm_c[:n_om_cut]).abs().max().item()

        t_iso = t_cat.clone(); t_iso[0, :L0] = (t_iso[0, :L0] + 23) % model.V
        m_iso = m_cat.clone() if m_cat is not None else None
        if m_iso is not None: m_iso[0, :L0] = 0
        hc_i, pd_i, en_i = model.encode_streams(t_iso, doc_ids=did, pos_ids=pid, modes=m_iso)
        lc_i = model.compute_concept_logits(hc_i, toks=t_iso, doc_ids=did)
        _, ld_i = model.compute_cluster_leaf_loss(hc_i, pd_i, en_i, t_iso, doc_ids=did, W_leaf_all=W_all)
        _, lm_i = model.compute_ortho_loss(hc_i, pd_i, t_iso, m_iso, W_leaf_all=W_all)
        inter_c = (lc_f[0, L0:] - lc_i[0, L0:]).abs().max().item()
        inter_d = 0.0
        if ld_f is not None and ld_i is not None:
            n0_f = int((model.cluster_size[model.leaf_to_concept[t_cat[0, :L0]]] > 1).sum().item())
            n0_i = int((model.cluster_size[model.leaf_to_concept[t_iso[0, :L0]]] > 1).sum().item())
            kmin = min(ld_f.shape[1], ld_i.shape[1])
            if ld_f.shape[0] > n0_f and ld_i.shape[0] > n0_i:
                inter_d = (ld_f[n0_f:, :kmin] - ld_i[n0_i:, :kmin]).abs().max().item()
        inter_m = 0.0
        if lm_f is not None and lm_i is not None:
            o0_f = int((model.ortho_types[t_cat[0, :L0]] > 0).sum().item())
            o0_i = int((model.ortho_types[t_iso[0, :L0]] > 0).sum().item())
            if lm_f.shape[0] > o0_f:
                inter_m = (lm_f[o0_f:] - lm_i[o0_i:]).abs().max().item()

    for nm, p in model.named_parameters():
        if nm in saved:
            p.data.copy_(saved[nm])
    model.to(device)
    print(f"[WARD-CLUSTER] CPU FP32 ZERO-LEAK: intra_c={intra_c:.2e} intra_leaf={intra_d:.2e} intra_ortho={intra_m:.2e} | "
          f"inter_c={inter_c:.2e} inter_leaf={inter_d:.2e} inter_ortho={inter_m:.2e} | "
          f"p_err=({p_c_err:.1e}, {p_l_err:.1e}, {p_m_err:.1e})", flush=True)
    assert max(intra_c, intra_d, intra_m, inter_c, inter_d, inter_m) < 5e-5, "CAUSAL LEAK DETECTED!"
    assert max(p_c_err, p_l_err, p_m_err) < 1e-4, "PROB NORMALIZATION ERROR!"


@torch.no_grad()
def eval_dev_exact(model: WardClusterLM, data_dir: Path, device, domain_names=None):
    t0 = time.time()
    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    sym_id = np.fromfile(data_dir / "dev_sym_id.u32", dtype=np.uint32)
    sym_mode = np.fromfile(data_dir / "dev_sym_mode.u8", dtype=np.uint8) if model.use_ortho else None
    sb = np.fromfile(data_dir / "dev_sym_bytes.u8", dtype=np.uint8)
    dsym = np.fromfile(data_dir / "dev_doc_sym_offs.u64", dtype=np.uint64)
    dlang = np.fromfile(data_dir / "dev_doc_lang.u8", dtype=np.uint8)
    assert int(sb.astype(np.int64).sum()) >= 1_000_000
    dnames = list(domain_names) if domain_names else list(LANG_NAMES)

    inv_ln2 = 1.0 / math.log(2.0)
    lang_bits = np.zeros(5, dtype=np.float64)
    lang_bytes = np.zeros(5, dtype=np.int64)
    tot_c_bits = 0.0; tot_d_bits = 0.0; tot_m_bits = 0.0

    W_leaf_all = model.materialize_all_leaf_keys(chunk=131072)
    w_c = model.concept_head_weight()

    chunks = []
    for di in range(len(dsym) - 1):
        s0, s1 = int(dsym[di]), int(dsym[di + 1])
        lg = int(dlang[di])
        lang_bytes[lg] += int(sb[s0:s1].astype(np.int64).sum())
        p = s0
        while p < s1:
            e = min(s1, p + 1024)
            chunks.append((p, e, lg))
            p = e

    BATCH = 16
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i:i + BATCH]
        B = len(batch); S = max(e - s for s, e, _ in batch)
        toks_t = torch.full((B, S), model.bos_id, device=device, dtype=torch.long)
        modes_t = torch.full((B, S), 6, device=device, dtype=torch.long) if sym_mode is not None else None
        for bi, (s0, s1, _) in enumerate(batch):
            toks_t[bi, :s1 - s0] = torch.from_numpy(sym_id[s0:s1].astype(np.int64))
            if modes_t is not None:
                modes_t[bi, :s1 - s0] = torch.from_numpy(sym_mode[s0:s1].astype(np.int64))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h_core, prev_det, e_ngram = model.encode_streams(toks_t, modes=modes_t)

        for bi, (s0, s1, lg) in enumerate(batch):
            L = s1 - s0
            t_seq = toks_t[bi:bi + 1, :L]
            m_seq = modes_t[bi:bi + 1, :L] if modes_t is not None else None
            c_seq = model.leaf_to_concept[t_seq[0]]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lc = model.compute_concept_logits(h_core[bi:bi + 1, :L], toks=t_seq)[0]
                en_sub = e_ngram[bi:bi + 1, :L] if e_ngram is not None else None
                loss_d, _ = model.compute_cluster_leaf_loss(
                    h_core[bi:bi + 1, :L], prev_det[bi:bi + 1, :L], en_sub, t_seq, W_leaf_all=W_leaf_all
                )
                loss_m, _ = model.compute_ortho_loss(
                    h_core[bi:bi + 1, :L], prev_det[bi:bi + 1, :L], t_seq, m_seq, W_leaf_all=W_leaf_all
                )
            bits_c = float(F.cross_entropy(lc, c_seq, reduction="sum").item()) * inv_ln2
            bits_d = float(loss_d.item()) * inv_ln2
            bits_m = float(loss_m.item()) * inv_ln2
            tot_c_bits += bits_c; tot_d_bits += bits_d; tot_m_bits += bits_m
            lang_bits[lg] += (bits_c + bits_d + bits_m)

    tot_bytes = float(lang_bytes.sum())
    per_lang = {dnames[k]: float(lang_bits[k] / lang_bytes[k]) for k in range(len(dnames)) if lang_bytes[k] > 0}
    model.train()
    return float(lang_bits.sum()) / tot_bytes, per_lang, tot_c_bits / tot_bytes, tot_d_bits / tot_bytes, tot_m_bits / tot_bytes, time.time() - t0


class PackedDocStreamer:
    def __init__(self, toks: np.ndarray, doffs: np.ndarray, seq_len: int, batch_size: int, seed: int, modes: np.ndarray = None):
        self.toks = toks; self.doffs = doffs; self.modes = modes
        self.n_docs = len(doffs) - 1
        self.seq_len = seq_len; self.batch_size = batch_size; self.seed = seed

    def iter_batches(self, epoch_idx: int):
        rng = np.random.default_rng(self.seed + 10007 * epoch_idx)
        perm = rng.permutation(self.n_docs)
        q = queue.Queue(maxsize=16)
        sentinel = object()

        def producer():
            S, B = self.seq_len, self.batch_size
            cur_doc = 1
            b_tok = np.empty((B, S), dtype=np.int64)
            b_mod = np.empty((B, S), dtype=np.int64) if self.modes is not None else None
            b_doc = np.empty((B, S), dtype=np.int64)
            b_pos = np.empty((B, S), dtype=np.int64)
            row, col = 0, 0
            for di in perm:
                s0, s1 = int(self.doffs[di]), int(self.doffs[di + 1])
                if s1 <= s0: continue
                arr = self.toks[s0:s1]
                marr = self.modes[s0:s1] if self.modes is not None else None
                p, L = 0, len(arr)
                while p < L:
                    take = min(S - col, L - p)
                    b_tok[row, col:col + take] = arr[p:p + take]
                    if b_mod is not None:
                        b_mod[row, col:col + take] = marr[p:p + take]
                    b_doc[row, col:col + take] = cur_doc
                    b_pos[row, col:col + take] = np.arange(p, p + take, dtype=np.int64)
                    col += take; p += take
                    if col == S:
                        col = 0; row += 1
                        if row == B:
                            if b_mod is not None:
                                q.put((torch.from_numpy(b_tok.copy()), torch.from_numpy(b_mod.copy()),
                                       torch.from_numpy(b_doc.copy()), torch.from_numpy(b_pos.copy())))
                            else:
                                q.put((torch.from_numpy(b_tok.copy()), None,
                                       torch.from_numpy(b_doc.copy()), torch.from_numpy(b_pos.copy())))
                            row = 0
                cur_doc += 1
            q.put(sentinel)

        th = threading.Thread(target=producer, daemon=True)
        th.start()
        while True:
            item = q.get()
            if item is sentinel: break
            yield item
        th.join()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--geom", type=str, default="embfirst_minham_geom.pt")
    ap.add_argument("--cut", type=str, default="concept_cut_32k_k64.pt")
    ap.add_argument("--extras", type=str, default="node_v2_extras.pt")
    ap.add_argument("--brt", type=str, default="vocab.brt")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--d-model", type=int, default=640)
    ap.add_argument("--n-layers", type=int, default=12)
    ap.add_argument("--n-heads", type=int, default=10)
    ap.add_argument("--d-leaf", type=int, default=256)
    ap.add_argument("--leaf-rank", type=int, default=32)
    ap.add_argument("--tok-in-rank", type=int, default=24)
    ap.add_argument("--softcap", type=float, default=30.0)
    ap.add_argument("--modern-backbone", action="store_true")
    ap.add_argument("--engram-v2", action="store_true")
    ap.add_argument("--engram-layers", type=str, default="0,3,7")
    ap.add_argument("--engram-scale", type=float, default=1.0)
    ap.add_argument("--engram-lr-mult", type=float, default=2.5)
    ap.add_argument("--no-engram-detail", action="store_true")
    ap.add_argument("--same-concept-mem", action="store_true")
    ap.add_argument("--use-moe", action="store_true")
    ap.add_argument("--moe-experts", type=int, default=8)
    ap.add_argument("--moe-topk", type=int, default=2)
    ap.add_argument("--no-ward-moe-prior", action="store_true", help="Disable Ward-Tree EMA/branch prior (blind MoE control)")
    ap.add_argument("--moe-soft-proto", type=str, default="", help="Optional soft spherical prototype file (e.g. soft_prototypes_e8.pt)")
    ap.add_argument("--ortho-factor", action="store_true", help="Enable Option-B end-to-end factorized (canonical_id, ortho_mode) surface head")
    ap.add_argument("--untie-concept-head", action="store_true", help="Untie output lm_head_c from input emb_concept")
    ap.add_argument("--tie-tok-id", action="store_true", help="Tie input & output per-token low-rank ID table (emb_tok_id)")
    ap.add_argument("--drop-wsum", action="store_true", help="Drop obsolete binary-tree tok_w_sum (-31% leaf/input MLP FLOPs)")
    ap.add_argument("--fast-ortho-head", action="store_true", help="Avoid redundant _compute_leaf_keys/torch.unique in ortho head")
    ap.add_argument("--fused-engram", action="store_true", help="Fuse all Ward-Engram hash tables into 1 contiguous lookup table")
    ap.add_argument("--engram-ortho", action="store_true", help="Add causal ortho_mode transition stream to Ward-Engram v2")
    ap.add_argument("--engram-v3", action="store_true", help="Low-collision Engram v3 (d_head=8, 4x wider fused tables, drops redundant char/suffix streams)")
    ap.add_argument("--engram-dropout", type=float, default=0.0, help="Dropout on sparse Engram lookup embeddings during training")
    ap.add_argument("--engram-wd", type=float, default=0.0, help="Weight decay on sparse Engram hash tables")
    ap.add_argument("--in-doc-copy", action="store_true", help="Strictly-causal in-doc dynamic n-gram copy pointer into Concept & Leaf logits (0 external index)")
    ap.add_argument("--super-mtp", type=int, default=0, help="Number of S=2,048 Super-Cluster Multi-Token Prediction heads (0=off)")
    ap.add_argument("--super-mtp-weight", type=float, default=0.15, help="Loss weight for Super-Cluster MTP auxiliary heads")
    ap.add_argument("--white-matter", action="store_true", help="Use WhiteMatter all-to-all KV source mixing backbone (arXiv:2608.18486)")
    ap.add_argument("--wm-kv-channels", type=int, default=6, help="Number of shared KV channels k (default 6 = half KV cache for 12L)")
    ap.add_argument("--wm-kv-heads", type=int, default=0, help="Number of KV heads per channel (0 = match n_heads)")
    ap.add_argument("--wm-passes", type=int, default=3, help="Total cyclic passes (default 3 = 1 detached + 2 grad)")
    ap.add_argument("--wm-grad-passes", type=int, default=2, help="Number of differentiated cyclic passes")
    ap.add_argument("--wm-cyclic-groups", type=int, default=8, help="Interleaved cyclic token groups G")
    ap.add_argument("--wm-ckpt", type=str, default="first", choices=["all", "first", "none"], help="WhiteMatter activation checkpointing mode")
    ap.add_argument("--n-kv-heads", type=int, default=0, help="GQA KV heads per layer (0 = full MHA matching n-heads)")
    ap.add_argument("--kv-share-mode", type=str, default="none", choices=["none", "pairs", "half"], help="1-pass cross-layer KV sharing (none, pairs=CLA-2, half=YOCO)")
    ap.add_argument("--swa-window", type=int, default=0, help="Sliding-window attention size for local layers (0 = all global)")
    ap.add_argument("--swa-global-every", type=int, default=4, help="Every Nth layer is full global attention when --swa-window > 0")
    ap.add_argument("--grouped-mm", action="store_true", help="Use zero-sync torch._grouped_mm for MoE expert dispatch on CUDA bf16")
    ap.add_argument("--flex-attn", action="store_true", help="Use PyTorch FlexAttention BlockMask for packed doc-isolated attention on CUDA")
    ap.add_argument("--compile", action="store_true", help="torch.compile ModernRoPE blocks on CUDA after CPU fp32 zero-leak gate")
    ap.add_argument("--delta-layers", type=str, default="", help="IGMA FastWeightDeltaMemory injection layers (e.g. '2,7')")
    ap.add_argument("--delta-heads", type=int, default=4, help="IGMA FastWeightDeltaMemory heads per injection layer")
    ap.add_argument("--delta-dim", type=int, default=32, help="IGMA FastWeightDeltaMemory value dim per head")
    ap.add_argument("--delta-kdim", type=int, default=0, help="IGMA FastWeightDeltaMemory key dim per head (0 = match delta-dim)")
    ap.add_argument("--async-bus-taps", type=str, default="", help="IGMA Staggered AsyncThinBusSpecialist taps 'send:recv,...' (e.g. '2:6,6:10')")
    ap.add_argument("--async-bus-dim", type=int, default=128, help="IGMA Thin-Bus bottleneck dim (128 = 256 B/tok in bf16)")
    ap.add_argument("--async-bus-experts", type=int, default=4, help="Experts per AsyncThinBusSpecialist")
    ap.add_argument("--async-bus-hexp", type=int, default=1024, help="SwiGLU hidden dim per AsyncThinBusSpecialist expert")
    ap.add_argument("--leaf-experts", action="store_true", help="Enable G=4 Concept-Group Partitioned Detail Sub-NNs in Level-2 Leaf Head")
    ap.add_argument("--leaf-expert-rank", type=int, default=96, help="Bottleneck rank per ConceptGroupLeafExpert")
    ap.add_argument("--moe-h-exp", type=int, default=0, help="Explicit SwiGLU hidden dim per routed MoE expert (0 = auto iso-FLOP)")
    ap.add_argument("--mode-detector-ckpt", type=str, default="", help="Path to pre-trained frozen IGMA CausalModeDetector (.pt) for Layer-0..11 switchboard routing")
    ap.add_argument("--use-muon", action="store_true")
    ap.add_argument("--muon-lr", type=float, default=2.0e-3)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--min-lr", type=float, default=6.0e-5)
    ap.add_argument("--weight-decay", type=float, default=0.10)
    ap.add_argument("--beta2", type=float, default=0.99)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=6)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--max-steps", type=int, required=True)
    ap.add_argument("--total-schedule-steps", type=int, required=True)
    ap.add_argument("--eval-steps", type=str, default="906,1812,2265")
    ap.add_argument("--log-every", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--domain-names", type=str, default=",".join(LANG_NAMES))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    geom = torch.load(args.data_dir / args.geom, map_location="cpu", weights_only=False)
    cut = torch.load(args.data_dir / args.cut, map_location="cpu", weights_only=False)
    extras = torch.load(args.data_dir / args.extras, map_location="cpu", weights_only=False)
    f4, l4, blen, raw_b = load_brt_bytes_u32(args.data_dir / args.brt)
    c_detail_grp = build_concept_detail_groups(cut, raw_b) if args.leaf_experts else None
    async_taps = tuple(tuple(int(z) for z in p.split(":")) for p in args.async_bus_taps.split(",") if p.strip())
    mode_det = None
    if args.mode_detector_ckpt:
        try:
            from mode_detector import CausalModeDetector, build_vocab_char_features
        except ImportError:
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "igma"))
            from igma.specialists.mode_detector import CausalModeDetector, build_vocab_char_features
        V_tmp = int(geom["V"])
        l2c_det = torch.full((V_tmp + 1,), int(cut["C"]), dtype=torch.long)
        l2c_det[:V_tmp] = cut["leaf_to_concept"].long()
        ch_feats = build_vocab_char_features(raw_b)
        mode_det = CausalModeDetector(l2c_det, ch_feats, bos_id=V_tmp)
        ck_md = torch.load(args.mode_detector_ckpt, map_location="cpu", weights_only=False)
        mode_det.load_state_dict(ck_md["state_dict"], strict=True)
        print(f"[MODE-DET] Loaded frozen IGMA Switchboard: {args.mode_detector_ckpt} "
              f"({sum(p.numel() for p in mode_det.parameters()):,} params, out={mode_det.n_out})", flush=True)

    soft_proto = torch.load(args.data_dir / args.moe_soft_proto, map_location="cpu", weights_only=False) if args.moe_soft_proto else None
    if args.ortho_factor:
        V_tmp = int(geom["V"])
        ortho_types = torch.from_numpy(np.fromfile(args.data_dir / "tok_ortho_type.u8", dtype=np.uint8).copy())
        ortho_lp = torch.from_numpy(np.fromfile(args.data_dir / "tok_mode_logprior.f32", dtype=np.float32).reshape(V_tmp, 6).copy())
    else:
        ortho_types = None; ortho_lp = None
    eng_layers = tuple(int(x) for x in args.engram_layers.split(",") if x.strip())
    model = WardClusterLM(
        geom, cut, extras, f4, l4, blen,
        d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
        d_leaf=args.d_leaf, leaf_rank=args.leaf_rank, tok_in_rank=args.tok_in_rank,
        softcap=args.softcap, modern_backbone=args.modern_backbone,
        engram_v2=args.engram_v2, engram_layers=eng_layers,
        engram_scale=args.engram_scale, engram_to_detail=(not args.no_engram_detail),
        same_concept_mem=args.same_concept_mem,
        use_moe=args.use_moe, moe_experts=args.moe_experts, moe_topk=args.moe_topk,
        ward_moe_prior=(not args.no_ward_moe_prior),
        moe_soft_proto=soft_proto,
        ortho_types=ortho_types, ortho_logprior=ortho_lp,
        untie_concept_head=args.untie_concept_head,
        tie_tok_id=args.tie_tok_id,
        drop_wsum=args.drop_wsum,
        fast_ortho_head=args.fast_ortho_head,
        fused_engram=args.fused_engram,
        engram_ortho=args.engram_ortho,
        engram_v3=args.engram_v3,
        engram_dropout=args.engram_dropout,
        in_doc_copy=args.in_doc_copy,
        super_mtp=args.super_mtp,
        super_mtp_weight=args.super_mtp_weight,
        use_white_matter=args.white_matter,
        wm_kv_channels=args.wm_kv_channels,
        wm_kv_heads=args.wm_kv_heads,
        wm_passes=args.wm_passes,
        wm_grad_passes=args.wm_grad_passes,
        wm_cyclic_groups=args.wm_cyclic_groups,
        wm_ckpt=args.wm_ckpt,
        n_kv_heads=args.n_kv_heads,
        kv_share_mode=args.kv_share_mode,
        swa_window=args.swa_window,
        swa_global_every=args.swa_global_every,
        use_grouped_mm=args.grouped_mm,
        use_flex_attn=args.flex_attn,
        delta_layers=tuple(int(x) for x in args.delta_layers.split(",") if x.strip()),
        delta_heads=args.delta_heads,
        delta_dim=args.delta_dim,
        delta_kdim=args.delta_kdim,
        async_bus_taps=async_taps,
        async_bus_dim=args.async_bus_dim,
        async_bus_experts=args.async_bus_experts,
        async_bus_hexp=args.async_bus_hexp,
        concept_detail_groups=c_detail_grp,
        leaf_expert_rank=args.leaf_expert_rank,
        moe_h_exp=args.moe_h_exp,
        mode_detector=mode_det,
    ).to(device)

    n_tot = sum(p.numel() for p in model.parameters())
    n_eng = sum(p.numel() for n, p in model.named_parameters() if n.startswith("ward_engram."))
    n_leaf_emb = sum(p.numel() for n, p in model.named_parameters() if n.startswith("leaf_out_u") or n.startswith("emb_tok_low") or n.startswith("emb_tok_id"))
    n_moe_exp = sum(p.numel() for n, p in model.named_parameters() if "exp_w13" in n or "exp_w2" in n)
    n_core = n_tot - n_eng - n_leaf_emb - n_moe_exp
    n_act = n_core + n_leaf_emb + int(n_moe_exp * (args.moe_topk / max(1, args.moe_experts))) if args.use_moe else (n_core + n_leaf_emb)
    kv_layers = sum(1 for s in getattr(model, "kv_share_src", [-1] * args.n_layers) if s < 0)
    print(f"[INIT] tag={args.tag} | V={model.V:,} C={model.C:,} maxK={model.max_K} | "
          f"total={n_tot/1e6:.2f}M (active={n_act/1e6:.2f}M | moe_exp={n_moe_exp/1e6:.2f}M | engram={n_eng/1e6:.2f}M) | "
          f"modern={model.modern_backbone} kv={model.n_kv_heads}h/{kv_layers}L(share={args.kv_share_mode},swa={args.swa_window}) "
          f"moe={args.use_moe}(E={args.moe_experts},K={args.moe_topk},gmm={args.grouped_mm}) "
          f"engram={model.use_engram_v2} muon={args.use_muon} compile={args.compile} flex={args.flex_attn}", flush=True)
    if args.use_moe:
        print(f"[WARD-MOE] Mass-balanced top-{args.moe_experts} Ward branch shares (%): {model.ward_branch_shares}", flush=True)
    verify_zero_leak_cpu(model, args.data_dir, device=device)

    if args.compile and device.type == "cuda" and model.modern_backbone:
        print("[COMPILE] Compiling ModernRoPEBlock modules in-place (dynamic=True)...", flush=True)
        for li in range(len(model.blocks)):
            model.blocks[li].compile(dynamic=True)
        if model.delta_gates is not None:
            for k in model.delta_gates:
                model.delta_gates[k].compile(dynamic=True)
        if model.async_specialists is not None:
            for sp in model.async_specialists:
                sp.compile(dynamic=True)

    toks_mm = np.fromfile(args.data_dir / "train3gb_toks.u32", dtype=np.uint32)
    modes_mm = np.fromfile(args.data_dir / "train3gb_mode.u8", dtype=np.uint8) if args.ortho_factor else None
    doffs = np.fromfile(args.data_dir / "train3gb_doc_offs.u64", dtype=np.uint64)
    streamer = PackedDocStreamer(toks_mm, doffs, seq_len=args.seq_len, batch_size=args.batch_size, seed=args.seed, modes=modes_mm)

    # Build optimizer (Muon on 2D hidden weights + fused AdamW on embeddings/1D/Engram, OR pure fused AdamW!)
    muon_p, adam_dec, adam_nd, adam_leaf_reg, eng_tbl = [], [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("ward_engram.tables") or n.startswith("ward_engram.fused_table"):
            eng_tbl.append(p)
            continue
        if n.startswith("leaf_out_u") or n.startswith("emb_tok_low") or n.startswith("emb_tok_id") or n.startswith("ortho_tok_delta"):
            adam_leaf_reg.append(p)
            continue
        is_emb_or_head = any(k in n for k in ("emb_", "lm_head_c", "super_mtp_heads", "leaf_out_b", "canon_", "dw_w", "router", "ward_branch_emb", "prev_mode_det", "ortho_w2", "copy_"))
        if args.use_muon and (p.ndim == 2 or p.ndim == 3) and (not is_emb_or_head) and min(p.shape[-2], p.shape[-1]) >= 16:
            muon_p.append(p)
        else:
            is_dec = (p.ndim >= 2 and (not is_emb_or_head))
            (adam_dec if is_dec else adam_nd).append(p)

    adam_pgs = []
    if adam_dec:
        adam_pgs.append({"params": adam_dec, "weight_decay": args.weight_decay, "lr_mult": 1.0})
    if adam_nd:
        adam_pgs.append({"params": adam_nd, "weight_decay": 0.0, "lr_mult": 1.0})
    if adam_leaf_reg:
        adam_pgs.append({"params": adam_leaf_reg, "weight_decay": 0.05, "lr_mult": 0.5})
    if eng_tbl:
        adam_pgs.append({"params": eng_tbl, "weight_decay": args.engram_wd, "lr_mult": args.engram_lr_mult})

    if args.use_muon:
        opt = MuonWithAuxAdamW(
            muon_p, adam_pgs,
            muon_lr=args.muon_lr, muon_momentum=0.95, muon_wd=args.weight_decay,
            adam_lr=args.lr, adam_betas=(0.9, args.beta2), fused=(device.type == "cuda"),
        )
        print(f"[OPT] MuonWithAuxAdamW: muon_mats={len(muon_p)} ({sum(p.numel() for p in muon_p)/1e6:.2f}M) "
              f"| adam_groups={len(adam_pgs)}", flush=True)
    else:
        opt = torch.optim.AdamW(adam_pgs, lr=args.lr, betas=(0.9, args.beta2), eps=1e-8, fused=(device.type == "cuda"))
        print(f"[OPT] Fused AdamW: groups={len(adam_pgs)}", flush=True)

    def get_mult(st):
        if st < args.warmup_steps:
            return float(st + 1) / float(max(1, args.warmup_steps))
        prog = min(1.0, float(st - args.warmup_steps) / float(max(1, args.total_schedule_steps - args.warmup_steps)))
        min_r = args.min_lr / max(args.lr, 1e-9)
        return min_r + 0.5 * (1.0 - min_r) * (1.0 + math.cos(math.pi * prog))

    eval_set = set(int(x) for x in args.eval_steps.split(",") if x.strip())
    eval_set.add(args.max_steps)

    model.train(); opt.zero_grad(set_to_none=True)
    step = 0; accum = 0; ep = 0
    t_start = time.time(); t_log = time.time()
    steps_log = 0; loss_acc = 0.0; loss_cnt = 0
    best_bpb = 999.0; history = []

    while step < args.max_steps:
        for batch in streamer.iter_batches(ep):
            tok_t, mod_t, doc_t, pos_t = batch
            tok_t = tok_t.to(device, non_blocking=True)
            mod_t = mod_t.to(device, non_blocking=True) if mod_t is not None else None
            doc_t = doc_t.to(device, non_blocking=True)
            pos_t = pos_t.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss = model.forward_loss(tok_t, doc_ids=doc_t, pos_ids=pos_t, modes=mod_t)
                (loss / args.grad_accum).backward()
            loss_acc += float(loss.detach().item()); loss_cnt += 1
            accum += 1
            if accum == args.grad_accum:
                mult = get_mult(step)
                for pg in opt.param_groups:
                    base_lr = args.muon_lr if pg.get("is_muon", False) else args.lr
                    pg["lr"] = base_lr * pg.get("lr_mult", 1.0) * mult
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); opt.zero_grad(set_to_none=True)
                accum = 0; step += 1; steps_log += 1

                if step == 1 or step % args.log_every == 0:
                    dt = max(1e-6, time.time() - t_log)
                    tps = (steps_log * args.batch_size * args.grad_accum * args.seq_len) / dt
                    vram = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
                    el_m = (time.time() - t_start) / 60.0
                    eta_m = ((args.max_steps - step) * (dt / max(1, steps_log))) / 60.0
                    print(f"[{args.tag} STEP {step:5d}/{args.max_steps}] loss={loss_acc/max(1,loss_cnt):.4f} "
                          f"lr={args.lr*mult:.2e} tok/s={tps/1e3:.1f}k vram={vram:.2f}GB el={el_m:.1f}m ETA={eta_m:.1f}m", flush=True)
                    t_log = time.time(); steps_log = 0; loss_acc = 0.0; loss_cnt = 0

                if step in eval_set:
                    dnames = [x.strip() for x in args.domain_names.split(",") if x.strip()]
                    bpb, pl, cb, db, mb, esec = eval_dev_exact(model, args.data_dir, device, domain_names=dnames)
                    if bpb < best_bpb:
                        best_bpb = bpb
                        torch.save({"model": model.state_dict(), "bpb": bpb, "step": step, "args": vars(args)},
                                   args.out_dir / "best.pt")
                    pl_s = " ".join(f"{k[:3]}={v:.5f}" for k, v in pl.items())
                    ortho_s = f" + ortho={mb:.5f}" if model.use_ortho else ""
                    print(f"*** [EVAL {args.tag} step={step}] DEV_BPB={bpb:.5f} (best={best_bpb:.5f}) "
                          f"[concept={cb:.5f} + leaf={db:.5f}{ortho_s}] | {pl_s} | eval={esec:.1f}s ***", flush=True)
                    history.append({
                        "step": step, "dev_bpb": bpb, "concept_bpb": cb, "detail_bpb": db, "ortho_bpb": mb,
                        "per_lang": pl, "elapsed_sec": time.time() - t_start,
                    })
                    (args.out_dir / "history.json").write_text(json.dumps(history, indent=2))
                if step >= args.max_steps:
                    break
        ep += 1

    summary = {
        "tag": args.tag, "V": model.V, "C": model.C, "max_K": model.max_K,
        "params": n_tot, "core_params": n_core, "leaf_id_params": n_leaf_emb, "engram_params": n_eng,
        "best_dev_bpb": best_bpb, "final": history[-1], "history": history,
        "total_time_min": round((time.time() - t_start) / 60.0, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else 0.0,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[DONE {args.tag}] DEV_BPB={best_bpb:.5f} | time={summary['total_time_min']:.1f}m | peak_vram={summary['peak_vram_gb']:.2f}GB", flush=True)


if __name__ == "__main__":
    main()
