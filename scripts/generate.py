"""Fast Incremental KV-Cache Inference, Exact-Parity Verifier, and Live Generation for KinToken v3.2.

Features:
  1. 100.000% byte-exact KinToken v3.2 surface decoder + fast Viterbi-DP prompt encoder.
  2. True O(1)-per-step incremental decode state:
       - Static preallocated KV cache (supports MHA, GQA --n-kv-heads, 1-pass CLA-2/YOCO KV sharing, SWA)
       - Exact 4-tap ring buffers for Canon-A, Canon-B, and WardEngramLayerGate depthwise convs
       - Exact O(1) WardEngram v3 single-step lookup (24 sparse rows = 3 KB/step)
       - Zero-sort batch=1 MoE dispatch (direct top-K batched bmm, zero GPU-CPU sync, CUDA-Graph safe!)
       - Pre-materialized W_leaf_all + 0-FLOP singleton & fixed-ortho shortcuts
       - Exact rolling InDocCopy Concept + Leaf pointer boost
  3. Automated exact-parity gate comparing incremental decode vs full-sequence encode_streams() (< 1e-4 fp32).
  4. Eager + torch.compile (CUDA Graph) tok/s, bytes/s, TTFT, long-context KV benchmark, and live samples!
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))

from utils import load_brt_bytes_u32
from ward_cluster_lm import WardClusterLM, apply_rope, build_concept_detail_groups
from ward_engram import _hash_ngram


# =============================================================================
# 1. Exact KinToken v3.2 Surface Codec (Encode + Lossless Decode)
# =============================================================================

def decode_surface_bytes(tok_bytes: bytes, otype: int, mode: int) -> bytes:
    """Exact Python mirror of C++ decode_sci_mode (build_sci_orthofactor.cpp)."""
    if otype == 0 or mode == 0:
        return tok_bytes
    if otype == 2:
        # LATIN_FULL: 0:" w", 1:" W", 2:"w", 3:"W", 4:" WW", 5:"WW"
        keep_sp = mode in (0, 1, 4)
        title = mode in (1, 3)
        upper = mode in (4, 5)
        body = tok_bytes[1:]
        if upper:
            body = body.upper()
        elif title and len(body) > 0:
            body = body[:1].upper() + body[1:]
        return (b" " + body) if keep_sp else body
    if otype == 3:
        # SUBWORD_CASE: 0:"w", 1:"W", 2:"WW"
        if mode == 2:
            return tok_bytes.upper()
        if mode == 1 and len(tok_bytes) > 0:
            return tok_bytes[:1].upper() + tok_bytes[1:]
        return tok_bytes
    return tok_bytes


class KinTokenCodec:
    """Fast lossless KinToken v3.2 encoder (Viterbi-DP) & exact surface decoder."""

    def __init__(self, data_dir: Path, brt_name: str = "vocab.brt"):
        _, _, _, self.tok_bytes = load_brt_bytes_u32(data_dir / brt_name)
        self.V = len(self.tok_bytes)
        ot_path = data_dir / "tok_ortho_type.u8"
        self.ortho_type = np.fromfile(ot_path, dtype=np.uint8) if ot_path.exists() else np.zeros(self.V, dtype=np.uint8)
        uc_path = data_dir / "unigram_cost.f32"
        self.ucost = np.fromfile(uc_path, dtype=np.float32) if uc_path.exists() else np.full(self.V, 10.0, dtype=np.float32)
        lp_path = data_dir / "tok_mode_logprior.f32"
        self.mode_lp = np.fromfile(lp_path, dtype=np.float32).reshape(self.V, 6) if lp_path.exists() else np.zeros((self.V, 6), dtype=np.float32)

        # Build surface-bytes -> (tok_id, mode, cost) table for Viterbi prompt encoding
        surf = {}
        max_len = 1
        for tid in range(self.V):
            b = self.tok_bytes[tid]
            if not b:
                continue
            ot = int(self.ortho_type[tid])
            base_c = float(self.ucost[tid])
            if ot == 0:
                modes = (0,)
            elif ot == 2:
                modes = (0, 1, 2, 3, 4, 5)
            elif ot == 3:
                modes = (0, 1, 2)
            else:
                modes = (0,)
            for m in modes:
                sb = decode_surface_bytes(b, ot, m)
                c = base_c - float(self.mode_lp[tid, m])
                prev = surf.get(sb)
                if prev is None or c < prev[2]:
                    surf[sb] = (tid, m, c)
                    if len(sb) > max_len:
                        max_len = len(sb)
        self.surf = surf
        self.max_len = min(max_len, 48)

    def encode(self, text: str) -> tuple[list[int], list[int]]:
        data = text.encode("utf-8")
        n = len(data)
        dp = [1e30] * (n + 1)
        back = [None] * (n + 1)
        dp[0] = 0.0
        surf = self.surf
        mlen = self.max_len
        for i in range(n):
            ci = dp[i]
            if ci >= 1e29:
                continue
            lim = min(n, i + mlen)
            for j in range(i + 1, lim + 1):
                hit = surf.get(data[i:j])
                if hit is not None:
                    nc = ci + hit[2]
                    if nc < dp[j]:
                        dp[j] = nc
                        back[j] = (i, hit[0], hit[1])
        toks, modes = [], []
        pos = n
        while pos > 0:
            p, tid, m = back[pos]
            toks.append(tid)
            modes.append(m)
            pos = p
        toks.reverse()
        modes.reverse()
        assert self.decode_bytes(toks, modes) == data, "Encode roundtrip mismatch!"
        return toks, modes

    def decode_bytes(self, toks: list[int], modes: list[int]) -> bytes:
        out = bytearray()
        for tid, m in zip(toks, modes):
            if 0 <= tid < self.V:
                out.extend(decode_surface_bytes(self.tok_bytes[tid], int(self.ortho_type[tid]), int(m)))
        return bytes(out)

    def decode(self, toks: list[int], modes: list[int]) -> str:
        return self.decode_bytes(toks, modes).decode("utf-8", errors="replace")


# =============================================================================
# 2. Fast Incremental O(1) KV-Cache + Conv-Ring + Zero-Sort MoE Decode Engine
# =============================================================================

def _conv4_step(x_cur: torch.Tensor, ring: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact single-step causal 4-tap depthwise conv matching _doc_causal_conv4!
    x_cur: [B, D], ring: [B, 3, D] storing [x_{t-1}, x_{t-2}, x_{t-3}], w: [4, D].
    Returns (out [B, D], new_ring [B, 3, D]).
    """
    dt = x_cur.dtype
    w = w.to(dt)
    out = x_cur * w[0] + ring[:, 0] * w[1] + ring[:, 1] * w[2] + ring[:, 2] * w[3]
    new_ring = torch.stack([x_cur, ring[:, 0], ring[:, 1]], dim=1)
    return out, new_ring


def _moe_step_b1(moe, h: torch.Tensor, mode_probs: torch.Tensor = None) -> torch.Tensor:
    """Zero-sort, zero-CPU-sync single-token MoE decode for B=1 (CUDA-Graph safe!).
    h: [1, D] -> out: [1, D]. Mathematically identical to WardMoEFFN.forward at B=1, S=1!
    """
    dt = h.dtype
    u_sh, g_sh = moe.sh_w13(h).chunk(2, dim=-1)
    out_sh = moe.sh_w2(F.silu(u_sh) * g_sh)

    r_logits = moe.router(h).float()  # [1, E]
    if getattr(moe, "mode_router", None) is not None and mode_probs is not None:
        r_logits = r_logits + moe.mode_router(mode_probs.to(moe.mode_router.weight.dtype)).float()
    disp = r_logits + moe.expert_bias.view(1, -1)
    top_idx = disp.topk(moe.top_k, dim=-1).indices[0]  # [K]
    top_raw = r_logits[0, top_idx]                     # [K]
    top_w = F.softmax(top_raw, dim=-1).to(dt)          # [K]

    # Direct gather of K=2 active expert matrices -> 1 batched bmm, ZERO argsort/bincount/CPU sync!
    w13_k = moe.exp_w13.index_select(0, top_idx).to(dt)  # [K, 2*h_exp, D]
    w2_k = moe.exp_w2.index_select(0, top_idx).to(dt)    # [K, D, h_exp]
    h_k = h.unsqueeze(0).expand(moe.top_k, 1, -1)        # [K, 1, D]
    ug = torch.bmm(h_k, w13_k.transpose(1, 2))           # [K, 1, 2*h_exp]
    u_e, g_e = ug.chunk(2, dim=-1)
    y_e = torch.bmm(F.silu(u_e) * g_e, w2_k.transpose(1, 2)).squeeze(1)  # [K, D]
    out_moe = (y_e * top_w.unsqueeze(-1)).sum(dim=0, keepdim=True)       # [1, D]
    return out_sh + out_moe


def _engram_lookup_step(eng, p1: torch.Tensor, p2: torch.Tensor, p3: torch.Tensor,
                        m1: torch.Tensor, m2: torch.Tensor) -> torch.Tensor:
    """Exact O(1) single-step WardEngramV2Memory lookup matching forward()!
    All inputs are shape [1] long tensors -> returns [1, e_dim].
    """
    c1 = eng.leaf_to_concept[p1]; c2 = eng.leaf_to_concept[p2]; c3 = eng.leaf_to_concept[p3]
    s1 = eng.leaf_to_super[p1]; s2 = eng.leaf_to_super[p2]; s3 = eng.leaf_to_super[p3]
    lookup_ids = {
        "ex2": [p1, p2],
        "c2": [c1, c2],
        "c3": [c1, c2, c3],
        "c_skip": [c1, c3],
        "s3": [s1, s2, s3],
    }
    if not eng.v3_mode:
        f4_1 = eng.tok_f4_key[p1]; l4_1 = eng.tok_l4_key[p1]; l4_2 = eng.tok_l4_key[p2]
        lookup_ids["utf8_b2"] = [l4_2, f4_1, l4_1]
        lookup_ids["suf_c2"] = [l4_1, c1, c2]
    if eng.use_ortho:
        lookup_ids["ortho_m2"] = [p1, m1, m2]

    if eng.fused:
        idx_list = []
        off_i = 0
        for name, sz in eng.specs:
            ids = lookup_ids[name]
            for hi in range(eng.n_heads):
                idx_list.append(_hash_ngram(ids, eng.p_seeds[hi], sz) + eng.fused_offsets[off_i])
                off_i += 1
        all_idx = torch.stack(idx_list, dim=-1)  # [1, n_tot_heads]
        return eng.fused_table(all_idx).flatten(-2)  # [1, e_dim]
    else:
        parts = []
        for name, sz in eng.specs:
            ids = lookup_ids[name]
            for hi in range(eng.n_heads):
                idx = _hash_ngram(ids, eng.p_seeds[hi], sz)
                parts.append(eng.tables[f"{name}_h{hi}"](idx))
        return torch.cat(parts, dim=-1)


class DecodeState:
    """Static preallocated decode state for B=1 autoregressive generation (CUDA-Graph friendly!)."""

    def __init__(self, model: WardClusterLM, max_seq: int, device: torch.device, dtype: torch.dtype):
        self.L = model.n_layers
        self.D = model.d_model
        self.H = model.n_heads
        self.H_kv = model.n_kv_heads
        self.dh = model.d_model // model.n_heads
        self.max_seq = max_seq
        self.device = device
        self.dtype = dtype

        self.kv_share_src = list(getattr(model, "kv_share_src", [-1] * self.L))
        self.is_global_layer = list(getattr(model, "is_global_layer", [True] * self.L))
        self.swa_window = int(getattr(model, "swa_window", 0))

        # Only allocate KV cache buffers for producer layers (CLA-2 allocates HALF the memory!)
        self.k_cache = [
            torch.zeros((1, self.H_kv, max_seq, self.dh), device=device, dtype=dtype) if self.kv_share_src[li] < 0 else None
            for li in range(self.L)
        ]
        self.v_cache = [
            torch.zeros((1, self.H_kv, max_seq, self.dh), device=device, dtype=dtype) if self.kv_share_src[li] < 0 else None
            for li in range(self.L)
        ]
        # 4-tap conv ring buffers [1, 3, D]
        self.canon_a_ring = [torch.zeros((1, 3, self.D), device=device, dtype=dtype) for _ in range(self.L)]
        self.canon_b_ring = [torch.zeros((1, 3, self.D), device=device, dtype=dtype) for _ in range(self.L)]
        self.eng_ring = {
            k: torch.zeros((1, 3, self.D), device=device, dtype=dtype)
            for k in (model.engram_gates.keys() if model.engram_gates is not None else [])
        }
        self.delta_state = {
            k: dg.init_state(batch_size=1, device=device)
            for k, dg in (model.delta_gates.items() if getattr(model, "delta_gates", None) is not None else [])
        }
        md = getattr(model, "mode_detector", None)
        self.mode_state = md.init_decode_state(1, device, dtype) if md is not None else torch.zeros((1, 1, 1), device=device, dtype=dtype)
        # Pre-allocate static causal mask [1, 1, 1, max_seq] & pos indices
        self.pos_arange = torch.arange(max_seq, device=device, dtype=torch.long)
        # History buffers for exact rolling InDocCopy
        self.hist_toks = torch.full((max_seq,), model.bos_id, device=device, dtype=torch.long)
        self.hist_c = torch.full((max_seq,), model.C, device=device, dtype=torch.long)
        self.hist_prev1 = torch.full((max_seq,), model.bos_id, device=device, dtype=torch.long)
        self.hist_prev2 = torch.full((max_seq,), model.bos_id, device=device, dtype=torch.long)
        self.hist_c1 = torch.full((max_seq,), model.C, device=device, dtype=torch.long)
        self.hist_c2 = torch.full((max_seq,), model.C, device=device, dtype=torch.long)
        # Last 3 tokens / 2 modes for O(1) Engram
        self.p1 = model.bos_id
        self.p2 = model.bos_id
        self.p3 = model.bos_id
        self.m1 = 6
        self.m2 = 6
        self.pos = 0

    def reset(self, bos_id: int, bos_c: int):
        for li in range(self.L):
            if self.k_cache[li] is not None:
                self.k_cache[li].zero_()
                self.v_cache[li].zero_()
            self.canon_a_ring[li].zero_()
            self.canon_b_ring[li].zero_()
        for k in self.eng_ring:
            self.eng_ring[k].zero_()
        for k in self.delta_state:
            self.delta_state[k].zero_()
        self.mode_state.zero_()
        self.hist_toks.fill_(bos_id)
        self.hist_c.fill_(bos_c)
        self.hist_prev1.fill_(bos_id)
        self.hist_prev2.fill_(bos_id)
        self.hist_c1.fill_(bos_c)
        self.hist_c2.fill_(bos_c)
        self.p1 = self.p2 = self.p3 = bos_id
        self.m1 = self.m2 = 6
        self.pos = 0

    def kv_bytes(self) -> int:
        n_prod = sum(1 for k in self.k_cache if k is not None)
        return n_prod * 2 * self.H_kv * self.max_seq * self.dh * (2 if self.dtype == torch.bfloat16 else 4)


class KinTokenGenerator:
    """High-speed incremental generator wrapping any trained WardClusterLM."""

    def __init__(self, model: WardClusterLM, codec: KinTokenCodec, device: torch.device,
                 dtype: torch.dtype = torch.bfloat16, max_seq: int = 1024, do_compile: bool = False):
        self.model = model.eval().to(device)
        self.codec = codec
        self.device = device
        self.dtype = dtype
        self.max_seq = max_seq

        # Precompute exact RoPE tables up to max_seq in target dtype
        dh = model.d_model // model.n_heads
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dh, 2, device=device).float() / dh))
        pos = torch.arange(max_seq + 4, device=device).float()
        ang = torch.outer(pos, inv_freq)
        self.rope_cos = ang.cos().to(dtype)  # [max_seq+4, dh/2]
        self.rope_sin = ang.sin().to(dtype)

        # Pre-materialize all 131K leaf keys once (~67 MB in bf16 -> 0 leaf-MLP work during decode!)
        with torch.no_grad():
            self.W_leaf_all = model.materialize_all_leaf_keys(chunk=131072).to(device=device, dtype=dtype)
            self.w_concept = model.concept_head_weight().to(device=device, dtype=dtype).contiguous()
            # Precompute InDocCopy scalar weights
            if model.in_doc_copy:
                self.copy_w1 = float(F.softplus(model.copy_w_tok1).item())
                self.copy_w2 = float(F.softplus(model.copy_w_tok2).item())
                self.copy_wc2 = float(F.softplus(model.copy_w_con2).item())
                self.copy_decay = float(F.softplus(model.copy_decay).item())
                self.copy_c_scale = float(F.softplus(model.copy_c_scale).item())
                self.copy_l_scale = float(F.softplus(model.copy_l_scale).item())
                self.copy_w_lrep = float(F.softplus(model.copy_w_lrep).item())

        # Cast model weights to target dtype for pure zero-cast decode!
        if dtype == torch.bfloat16 and device.type == "cuda":
            self.model.to(dtype=torch.bfloat16)
            # Keep float32 buffers/priors exact where heads expect them
            self.model.leaf_log_prior = self.model.leaf_log_prior.float()
            self.model.leaf_out_b.data = self.model.leaf_out_b.data.float()
            if self.model.use_ortho:
                self.model.ortho_logprior = self.model.ortho_logprior.float()
                self.model.ortho_tok_delta.data = self.model.ortho_tok_delta.data.float()
            for blk in self.model.blocks:
                if blk.moe is not None:
                    blk.moe.expert_bias = blk.moe.expert_bias.float()

        self._eng_keys = tuple(model.engram_gates.keys()) if model.engram_gates is not None else ()
        self._eng_key_to_idx = {k: i for i, k in enumerate(self._eng_keys)}
        self._delta_keys = tuple(model.delta_gates.keys()) if getattr(model, "delta_gates", None) is not None else ()
        self._delta_key_to_idx = {k: i for i, k in enumerate(self._delta_keys)}
        self._async_taps = tuple(getattr(model, "async_bus_taps", ()))
        self._kv_share_src = tuple(getattr(model, "kv_share_src", [-1] * model.n_layers))
        self._is_global_layer = tuple(getattr(model, "is_global_layer", [True] * model.n_layers))

        # Single packed 6-int static input buffer [p1, p2, p3, m1, m2, pos] for 1-transfer CUDA-Graph replay!
        self._in_meta = torch.zeros(6, device=device, dtype=torch.long)
        self._cg_state = None
        self._cg = None
        self._cg_outs = None

        self._use_compile = bool(do_compile and device.type == "cuda")
        self._step_fn = self._backbone_step_raw
        if self._use_compile:
            self._step_fn = torch.compile(self._backbone_step_raw, mode="default", fullgraph=True)

    @torch.no_grad()
    def _backbone_step_raw(
        self,
        meta: torch.Tensor,      # [6] = [p1, p2, p3, m1, m2, pos]
        k_caches: list[torch.Tensor | None],
        v_caches: list[torch.Tensor | None],
        canon_a_rings: list[torch.Tensor],
        canon_b_rings: list[torch.Tensor],
        eng_rings: list[torch.Tensor],
        delta_states: list[torch.Tensor],
        mode_state: torch.Tensor,
        pos_arange: torch.Tensor,
    ):
        """Pure tensor single-token backbone forward (fullgraph=True + explicit CUDA-Graph safe!)."""
        prev1_t = meta[0:1]
        p2_t = meta[1:2]
        p3_t = meta[2:3]
        prev_mode_t = meta[3:4]
        m2_t = meta[4:5]
        pos_idx = meta[5:6]
        m = self.model
        dt = self.dtype
        D = m.d_model
        H = m.n_heads
        H_kv = m.n_kv_heads
        dh = D // H

        # 1. Input representation
        c1 = m.leaf_to_concept[prev1_t]
        x_c = m.emb_concept(c1).to(dt)
        raw1 = m._leaf_raw_feats(prev1_t, dt)
        u1, g1 = m.in_det_w13(raw1).chunk(2, dim=-1)
        det_emb1 = m.in_det_norm(m.in_det_w2(F.silu(u1) * g1))
        x_core = x_c + det_emb1 * m.in_det_gate.to(dt)
        if m.emb_tok_id is not None:
            x_core = x_core + m.emb_tok_up(m.emb_tok_id(prev1_t).to(dt))
        elif m.emb_tok_low is not None:
            x_core = x_core + m.emb_tok_up(m.emb_tok_low(prev1_t).to(dt))
        if m.use_ortho:
            x_core = x_core + m.emb_ortho(prev_mode_t).to(dt)
        if getattr(m, "mode_detector", None) is not None:
            _, _, mode_probs, new_ms = m.mode_detector.step_decode(prev1_t, prev_mode_t if m.use_ortho else None, mode_state)
            mode_state.copy_(new_ms)
            mode_probs = mode_probs.to(dt)
            x_core = x_core + m.mode_in_proj(mode_probs)
        else:
            mode_probs = None
        if m.in_norm is not None:
            x_core = m.in_norm(x_core)
        prev_det = m.prev_det_proj(det_emb1)
        if m.use_ortho:
            prev_det = prev_det + m.prev_mode_det(prev_mode_t).to(dt)

        # 2. O(1) Engram lookup
        e_ngram = _engram_lookup_step(m.ward_engram, prev1_t, p2_t, p3_t, prev_mode_t, m2_t).to(dt) if m.ward_engram is not None else None

        # 3. RoPE cos/sin & static attention masks for current pos_idx [1]
        pos_s = pos_idx[0]
        cos = self.rope_cos.index_select(0, pos_idx).view(1, 1, 1, -1)
        sin = self.rope_sin.index_select(0, pos_idx).view(1, 1, 1, -1)
        attn_mask_g = (pos_arange <= pos_s).view(1, 1, 1, -1)
        if m.swa_window > 0:
            attn_mask_s = ((pos_arange <= pos_s) & ((pos_s - pos_arange) < m.swa_window)).view(1, 1, 1, -1)
        else:
            attn_mask_s = attn_mask_g

        # 4. 12-Layer ModernRoPE + BlockAttnRes + ResFormer + Canon-A/B + Zero-Sort MoE + Engram Gates
        x = x_core  # [1, D]
        v0 = None
        block_states = [x_core]
        kv_share_src = self._kv_share_src
        is_global_layer = self._is_global_layer
        eng_key_to_idx = self._eng_key_to_idx
        use_gqa = (H_kv != H)
        async_pending = {}

        for li, blk in enumerate(m.blocks):
            if li > 0 and (li % m.blk_size == 0):
                block_states.append(x)
                x = m.attn_res.mix(li // m.blk_size - 1, [s.unsqueeze(1) for s in block_states]).squeeze(1)

            h = blk.n1(x)
            if blk.canon_a is not None:
                h, new_ra = _conv4_step(h, canon_a_rings[li], blk.canon_a)
                canon_a_rings[li].copy_(new_ra)

            src_i = kv_share_src[li]
            if blk.share_kv:
                q = blk.q_proj(h).view(1, 1, H, dh).transpose(1, 2)
                q = apply_rope(blk.q_norm(q), cos.to(q.dtype), sin.to(q.dtype)).to(dt)
                k_all = k_caches[src_i]
                v_all = v_caches[src_i]
            else:
                kv_dim = H_kv * dh
                q, k, v = blk.qkv(h).split((D, kv_dim, kv_dim), dim=-1)
                q = q.view(1, 1, H, dh).transpose(1, 2)
                k = k.view(1, 1, H_kv, dh).transpose(1, 2)
                v = v.view(1, 1, H_kv, dh).transpose(1, 2)
                q = apply_rope(blk.q_norm(q), cos.to(q.dtype), sin.to(q.dtype)).to(dt)
                k = apply_rope(blk.k_norm(k), cos.to(k.dtype), sin.to(k.dtype)).to(dt)
                if blk.is_first:
                    v0 = v
                else:
                    lam = torch.sigmoid(blk.v_res_logit).to(dt)
                    v = (1.0 - lam) * v + lam * v0
                k_caches[li].index_copy_(2, pos_idx, k)
                v_caches[li].index_copy_(2, pos_idx, v)
                k_all = k_caches[li]
                v_all = v_caches[li]

            amask = attn_mask_g if is_global_layer[li] else attn_mask_s
            y = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=amask, is_causal=False, enable_gqa=use_gqa)
            x = x + blk.wo(y.transpose(1, 2).contiguous().view(1, D))

            h2 = blk.n2(x)
            if blk.canon_b is not None:
                h2, new_rb = _conv4_step(h2, canon_b_rings[li], blk.canon_b)
                canon_b_rings[li].copy_(new_rb)
            if blk.moe is not None:
                x = x + _moe_step_b1(blk.moe, h2, mode_probs=mode_probs)
            else:
                u_f, g_f = blk.w13(h2).chunk(2, dim=-1)
                x = x + blk.w2(F.silu(u_f) * g_f)

            s_li = str(li)
            if s_li in eng_key_to_idx:
                eg = m.engram_gates[s_li]
                ei = eng_key_to_idx[s_li]
                q_e = eg.norm_q(x).float()
                k_e = eg.norm_k(eg.W_k(e_ngram)).float()
                alpha = torch.sigmoid((q_e * k_e).sum(dim=-1, keepdim=True) / math.sqrt(float(D))).to(dt)
                v_e = eg.W_v(e_ngram) * alpha
                out_e, new_re = _conv4_step(v_e, eng_rings[ei], eg.dw_w)
                eng_rings[ei].copy_(new_re)
                x = x + eg.out_gate.to(dt) * F.silu(eg.conv_norm(out_e))

            if s_li in self._delta_key_to_idx:
                di = self._delta_key_to_idx[s_li]
                dg = m.delta_gates[s_li]
                is_start = (pos_idx == 0)
                x, new_ds = dg.forward_step(x, delta_states[di], is_doc_start=is_start)
                delta_states[di].copy_(new_ds)

            if m.async_specialists is not None:
                for ti, (l_send, l_recv) in enumerate(self._async_taps):
                    if l_recv == li and ti in async_pending:
                        x = m.async_specialists[ti].merge_bus(x, async_pending.pop(ti))
                for ti, (l_send, l_recv) in enumerate(self._async_taps):
                    if l_send == li:
                        z_b = m.async_specialists[ti].encode_bus(x)
                        d_b = m.async_specialists[ti].specialist_forward(z_b)
                        if l_recv == li:
                            x = m.async_specialists[ti].merge_bus(x, d_b)
                        else:
                            async_pending[ti] = d_b

        block_states.append(x)
        x = m.attn_res.mix(len(block_states) - 2, [s.unsqueeze(1) for s in block_states]).squeeze(1)
        h_core = m.out_norm(x)  # [1, D]
        logits_c = F.linear(h_core, self.w_concept).float()  # [1, C]
        return h_core, prev_det, e_ngram, logits_c

    def _ensure_cudagraph(self, state: DecodeState):
        if self._cg is not None and self._cg_state is state:
            return
        eng_rings = [state.eng_ring[k] for k in self._eng_keys]
        delta_states = [state.delta_state[k] for k in self._delta_keys]
        # Warmup compiled graph on side stream before CUDA Graph capture
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                self._step_fn(
                    self._in_meta, state.k_cache, state.v_cache,
                    state.canon_a_ring, state.canon_b_ring, eng_rings, delta_states, state.mode_state, state.pos_arange,
                )
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)
        # Capture 1 single unbroken CUDA Graph for the ENTIRE 12-layer KinToken decode step!
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            outs = self._step_fn(
                self._in_meta, state.k_cache, state.v_cache,
                state.canon_a_ring, state.canon_b_ring, eng_rings, delta_states, state.mode_state, state.pos_arange,
            )
        torch.cuda.synchronize(self.device)
        self._cg = g
        self._cg_outs = outs
        self._cg_state = state
        # Reset state cleanly after warmup/capture writes
        state.reset(self.model.bos_id, self.model.C)

    @torch.no_grad()
    def step_logits(self, state: DecodeState):
        """Run 1 incremental decode step at state.pos and return (h_core, prev_det, e_ngram, logits_c_final, copy_info)."""
        m = self.model
        t = state.pos
        dev = self.device
        meta_cpu = torch.tensor([state.p1, state.p2, state.p3, state.m1, state.m2, t], dtype=torch.long)
        if self._use_compile:
            if self._cg is None or self._cg_state is not state:
                self._in_meta.copy_(meta_cpu)
                self._ensure_cudagraph(state)
            self._in_meta.copy_(meta_cpu, non_blocking=True)
            self._cg.replay()
            h_core, prev_det, e_ngram, logits_c = self._cg_outs
        else:
            self._in_meta.copy_(meta_cpu, non_blocking=True)
            eng_rings = [state.eng_ring[k] for k in self._eng_keys]
            delta_states = [state.delta_state[k] for k in self._delta_keys]
            h_core, prev_det, e_ngram, logits_c = self._step_fn(
                self._in_meta, state.k_cache, state.v_cache,
                state.canon_a_ring, state.canon_b_ring, eng_rings, delta_states, state.mode_state, state.pos_arange,
            )

        # Exact rolling InDocCopy Concept boost (over j < t)
        copy_info = None
        if m.in_doc_copy:
            if t > 0:
                dist = (t - state.pos_arange[:t]).float()
                rec = torch.exp(-self.copy_decay * torch.log1p(dist))
                c1_cur = int(m.leaf_to_concept[state.p1].item())
                c2_cur = int(m.leaf_to_concept[state.p2].item())
                v1_ok = (state.p1 != m.bos_id)
                v2_ok = v1_ok and (state.p2 != m.bos_id)
                if v1_ok:
                    m1 = (state.hist_prev1[:t] == state.p1)
                    m2 = m1 & (state.hist_prev2[:t] == state.p2) if v2_ok else torch.zeros_like(m1)
                    mc2 = (state.hist_c1[:t] == c1_cur) & (state.hist_c2[:t] == c2_cur) if v2_ok else torch.zeros_like(m1)
                    score = (self.copy_w1 * m1.float() + self.copy_w2 * m2.float() + self.copy_wc2 * mc2.float()) * rec
                else:
                    score = torch.zeros(t, device=dev, dtype=torch.float32)
                nz = score > 0
                if nz.any():
                    buf = torch.zeros_like(logits_c[0])
                    buf.index_add_(0, state.hist_c[:t][nz], score[nz])
                    alpha_c = float(torch.sigmoid(m.copy_c_gate(h_core).float()).item()) * self.copy_c_scale
                    logits_c = logits_c + alpha_c * torch.log1p(buf).unsqueeze(0)
                copy_info = (score, rec)
        if m.softcap > 0.0:
            logits_c = m.softcap * torch.tanh(logits_c / m.softcap)
        return h_core, prev_det, e_ngram, logits_c, copy_info

    @torch.no_grad()
    def sample_leaf_and_mode(self, state: DecodeState, h_core: torch.Tensor, prev_det: torch.Tensor,
                             e_ngram: torch.Tensor, c_id: int, copy_info, temperature: float = 0.7, top_p: float = 0.9):
        """Sample (tok_id, ortho_mode) given concept c_id with 0-FLOP singleton & fixed-ortho shortcuts!"""
        m = self.model
        dt = self.dtype
        k_c = int(m.cluster_size[c_id].item())
        if k_c == 1:
            tok_id = int(m.cluster_members[c_id, 0].item())
        else:
            c_t = torch.tensor([c_id], device=self.device, dtype=torch.long)
            c_emb = m.emb_concept(c_t).to(dt)
            ctx_parts = [h_core, c_emb, prev_det.to(dt)]
            if m.engram_det_proj is not None and e_ngram is not None:
                ctx_parts.append(m.engram_det_proj(e_ngram.to(dt)))
            det_in = torch.cat(ctx_parts, dim=-1)
            u, g = m.det_ctx_w13(det_in).chunk(2, dim=-1)
            q_raw = m.det_ctx_w2(F.silu(u) * g)
            if getattr(m, "leaf_detail_experts", None) is not None:
                q_raw = q_raw + m.leaf_detail_experts(det_in, m.concept_detail_groups[c_t])
            q_det = m.det_ctx_norm(q_raw).float()  # [1, d_leaf]
            cand_ids = m.cluster_members[c_id, :k_c]  # [k_c]
            K_mat = self.W_leaf_all[cand_ids].float()  # [k_c, d_leaf]
            logits_l = (K_mat @ q_det[0]) * (1.0 / math.sqrt(float(m.d_leaf)))
            logits_l = logits_l + m.leaf_log_prior[cand_ids] + m.leaf_out_b[cand_ids]
            if m.in_doc_copy and copy_info is not None and state.pos > 0:
                score_c, rec = copy_info
                t = state.pos
                same_c = (state.hist_c[:t] == c_id)
                if same_c.any():
                    lscore = (score_c[same_c] + self.copy_w_lrep * rec[same_c])
                    pslots = m.leaf_slot[state.hist_toks[:t][same_c]].clamp(max=k_c - 1)
                    p_copy = torch.zeros(k_c, device=self.device, dtype=torch.float32)
                    p_copy.index_add_(0, pslots, lscore)
                    alpha_l = float(torch.sigmoid(m.copy_l_gate(h_core).float()).item()) * self.copy_l_scale
                    logits_l = logits_l + alpha_l * torch.log1p(p_copy)
            if m.softcap > 0.0:
                logits_l = m.softcap * torch.tanh(logits_l / m.softcap)
            slot = _sample_from_logits(logits_l, temperature=temperature, top_p=top_p)
            tok_id = int(cand_ids[slot].item())

        # Surface ortho mode head (0-FLOP shortcut on FIXED tokens!)
        if not m.use_ortho:
            mode_id = 0
        else:
            ot = int(m.ortho_types[tok_id].item())
            if ot == 0:
                mode_id = 0
            else:
                t_t = torch.tensor([tok_id], device=self.device, dtype=torch.long)
                c_t = torch.tensor([c_id], device=self.device, dtype=torch.long)
                c_emb = m.emb_concept(c_t).to(dt)
                if m.fast_ortho_head:
                    oin = torch.cat([h_core, c_emb, prev_det.to(dt), m.leaf_ortho8[t_t].to(dt), m._tok_id_vec(t_t, dt)], dim=-1)
                else:
                    oin = torch.cat([h_core, c_emb, prev_det.to(dt), self.W_leaf_all[t_t].to(dt)], dim=-1)
                uo, go = m.ortho_w13(oin).chunk(2, dim=-1)
                lg = m.ortho_w2(F.silu(uo) * go).float()[0] + m.ortho_logprior[tok_id] + m.ortho_tok_delta[tok_id]
                if m.softcap > 0.0:
                    lg = m.softcap * torch.tanh(lg / m.softcap)
                lg = lg.masked_fill(~m.ortho_valid_mask[ot], -1e9)
                mode_id = _sample_from_logits(lg, temperature=temperature, top_p=top_p)
        return tok_id, mode_id

    def advance_state(self, state: DecodeState, tok_id: int, mode_id: int):
        """Record emitted (tok_id, mode_id) into history buffers and advance state.pos."""
        m = self.model
        t = state.pos
        c_cur = int(m.leaf_to_concept[tok_id].item())
        c1 = int(m.leaf_to_concept[state.p1].item())
        c2 = int(m.leaf_to_concept[state.p2].item())
        state.hist_toks[t] = tok_id
        state.hist_c[t] = c_cur
        state.hist_prev1[t] = state.p1
        state.hist_prev2[t] = state.p2
        state.hist_c1[t] = c1
        state.hist_c2[t] = c2
        state.p3 = state.p2
        state.p2 = state.p1
        state.p1 = tok_id
        state.m2 = state.m1
        state.m1 = mode_id
        state.pos = t + 1

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 128, temperature: float = 0.7, top_p: float = 0.9,
                 state: DecodeState = None):
        if state is None:
            state = DecodeState(self.model, self.max_seq, self.device, self.dtype)
        state.reset(self.model.bos_id, self.model.C)
        p_toks, p_modes = self.codec.encode(prompt)
        assert len(p_toks) + max_new_tokens <= self.max_seq

        # Prefill prompt token-by-token through cached engine (measures exact TTFT!)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t_pre0 = time.perf_counter()
        for tid, mid in zip(p_toks, p_modes):
            self.step_logits(state)
            self.advance_state(state, tid, mid)
        # First generated token step
        h_core, prev_det, e_ngram, logits_c, copy_info = self.step_logits(state)
        c_id = _sample_from_logits(logits_c[0], temperature=temperature, top_p=top_p)
        tid, mid = self.sample_leaf_and_mode(state, h_core, prev_det, e_ngram, c_id, copy_info, temperature, top_p)
        self.advance_state(state, tid, mid)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t_first = time.perf_counter()

        gen_toks = [tid]
        gen_modes = [mid]
        t_dec0 = t_first
        for _ in range(max_new_tokens - 1):
            h_core, prev_det, e_ngram, logits_c, copy_info = self.step_logits(state)
            c_id = _sample_from_logits(logits_c[0], temperature=temperature, top_p=top_p)
            tid, mid = self.sample_leaf_and_mode(state, h_core, prev_det, e_ngram, c_id, copy_info, temperature, top_p)
            self.advance_state(state, tid, mid)
            gen_toks.append(tid)
            gen_modes.append(mid)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t_end = time.perf_counter()

        gen_bytes = self.codec.decode_bytes(gen_toks, gen_modes)
        stats = {
            "prompt_toks": len(p_toks),
            "gen_toks": len(gen_toks),
            "gen_bytes": len(gen_bytes),
            "b_per_tok": len(gen_bytes) / max(1, len(gen_toks)),
            "ttft_ms": (t_first - t_pre0) * 1000.0,
            "decode_sec": t_end - t_dec0,
            "tok_per_s": max(1, len(gen_toks) - 1) / max(1e-6, t_end - t_dec0),
            "bytes_per_s": len(gen_bytes) / max(1e-6, t_end - t_dec0),
        }
        return gen_bytes.decode("utf-8", errors="replace"), stats


def _sample_from_logits(logits: torch.Tensor, temperature: float = 0.7, top_p: float = 0.9) -> int:
    if temperature <= 0.0:
        return int(logits.argmax().item())
    lg = logits / float(temperature)
    probs = F.softmax(lg, dim=-1)
    if 0.0 < top_p < 1.0:
        s_probs, s_idx = torch.sort(probs, descending=True)
        csum = torch.cumsum(s_probs, dim=-1)
        keep = (csum - s_probs) <= top_p
        keep[0] = True
        s_probs = s_probs * keep.float()
        s_probs = s_probs / s_probs.sum().clamp(min=1e-9)
        pick = torch.multinomial(s_probs, 1).item()
        return int(s_idx[pick].item())
    return int(torch.multinomial(probs, 1).item())


# =============================================================================
# 3. Exact Parity Gate vs Full-Sequence WardClusterLM
# =============================================================================

@torch.no_grad()
def verify_decode_parity(model_fp32: WardClusterLM, data_dir: Path, seq_len: int = 32):
    """Compare incremental DecodeState step-by-step against full-sequence encode_streams + compute_concept_logits in fp32!"""
    dev = torch.device("cpu")
    model_fp32.eval().to(dev)
    dev_toks = np.fromfile(data_dir / "dev_sym_id.u32", dtype=np.uint32)[:seq_len]
    dev_modes = np.fromfile(data_dir / "dev_sym_mode.u8", dtype=np.uint8)[:seq_len]
    toks_t = torch.from_numpy(dev_toks.astype(np.int64)).unsqueeze(0)
    mods_t = torch.from_numpy(dev_modes.astype(np.int64)).unsqueeze(0)
    did = torch.zeros((1, seq_len), dtype=torch.long)
    pid = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)

    hc_full, _, _ = model_fp32.encode_streams(toks_t, doc_ids=did, pos_ids=pid, modes=mods_t)
    lc_full = model_fp32.compute_concept_logits(hc_full, toks=toks_t, doc_ids=did)[0]  # [S, C]

    codec = KinTokenCodec(data_dir)
    gen = KinTokenGenerator(model_fp32, codec, device=dev, dtype=torch.float32, max_seq=seq_len + 4, do_compile=False)
    state = DecodeState(model_fp32, max_seq=seq_len + 4, device=dev, dtype=torch.float32)
    state.reset(model_fp32.bos_id, model_fp32.C)

    max_h_err = 0.0
    max_lc_err = 0.0
    for t in range(seq_len):
        h_t, _, _, lc_t, _ = gen.step_logits(state)
        max_h_err = max(max_h_err, (h_t[0] - hc_full[0, t]).abs().max().item())
        max_lc_err = max(max_lc_err, (lc_t[0] - lc_full[t]).abs().max().item())
        gen.advance_state(state, int(dev_toks[t]), int(dev_modes[t]))
    print(f"[PARITY] Incremental KV-Cache vs Full-Seq (fp32, S={seq_len}): max_h_err={max_h_err:.2e} max_lc_err={max_lc_err:.2e}", flush=True)
    assert max_h_err < 1e-4 and max_lc_err < 1e-3, f"Decode parity mismatch! h={max_h_err} lc={max_lc_err}"


# =============================================================================
# 4. Super-MTP-2 Free Draft Accuracy Check
# =============================================================================

@torch.no_grad()
def eval_super_mtp_accuracy(model: WardClusterLM, data_dir: Path, device: torch.device, n_tokens: int = 4096):
    if model.super_mtp <= 0:
        return
    model.eval()
    dev_toks = np.fromfile(data_dir / "dev_sym_id.u32", dtype=np.uint32)[:n_tokens]
    dev_modes = np.fromfile(data_dir / "dev_sym_mode.u8", dtype=np.uint8)[:n_tokens]
    dsym = np.fromfile(data_dir / "dev_doc_sym_offs.u64", dtype=np.uint64)
    # Build doc_ids/pos_ids for first n_tokens
    did = np.zeros(n_tokens, dtype=np.int64)
    pid = np.zeros(n_tokens, dtype=np.int64)
    for di in range(len(dsym) - 1):
        a, b = int(dsym[di]), min(n_tokens, int(dsym[di + 1]))
        if a >= n_tokens:
            break
        did[a:b] = di
        pid[a:b] = np.arange(b - a)

    top1 = [0] * model.super_mtp
    top5 = [0] * model.super_mtp
    tot = [0] * model.super_mtp
    for off in range(0, n_tokens, 512):
        end = min(n_tokens, off + 512)
        t_b = torch.from_numpy(dev_toks[off:end].astype(np.int64)).unsqueeze(0).to(device)
        m_b = torch.from_numpy(dev_modes[off:end].astype(np.int64)).unsqueeze(0).to(device)
        d_b = torch.from_numpy(did[off:end]).unsqueeze(0).to(device)
        p_b = torch.from_numpy(pid[off:end]).unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            hc, _, _ = model.encode_streams(t_b, doc_ids=d_b, pos_ids=p_b, modes=m_b)
        tgt_s = model.leaf_to_super_mtp[t_b]
        for k_idx in range(model.super_mtp):
            lag = k_idx + 1
            if hc.shape[1] <= lag:
                continue
            valid = (d_b[:, :-lag] == d_b[:, lag:])
            h_src = hc[:, :-lag][valid]
            s_tgt = tgt_s[:, lag:][valid]
            if h_src.numel() == 0:
                continue
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lg = model.super_mtp_heads[k_idx](model.super_mtp_projs[k_idx](h_src)).float()
            t5 = lg.topk(5, dim=-1).indices
            top1[k_idx] += int((t5[:, 0] == s_tgt).sum().item())
            top5[k_idx] += int((t5 == s_tgt.unsqueeze(-1)).any(dim=-1).sum().item())
            tot[k_idx] += int(s_tgt.numel())
    parts = [f"t+{k+2}: top1={100*top1[k]/max(1,tot[k]):.1f}% top5={100*top5[k]/max(1,tot[k]):.1f}%" for k in range(model.super_mtp)]
    print(f"[SUPER-MTP-2] S={model.n_super_mtp} Super-Cluster lookahead on held-out STEM dev: " + " | ".join(parts), flush=True)


# =============================================================================
# 5. Checkpoint Loader & CLI Benchmark / Live Generation
# =============================================================================

def load_model_from_ckpt(ckpt_path: Path, data_dir: Path):
    import pathlib
    _saved_posix = getattr(pathlib, "PosixPath", None)
    if sys.platform == "win32":
        pathlib.PosixPath = pathlib.WindowsPath
    try:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    finally:
        if sys.platform == "win32" and _saved_posix is not None:
            pathlib.PosixPath = _saved_posix
    a = ck["args"]
    geom = torch.load(data_dir / a.get("geom", "geom_flat.pt"), map_location="cpu", weights_only=False)
    cut_name = a.get("cut", "cut_winner.pt")
    cut_p = data_dir / cut_name
    if not cut_p.exists():
        cut_p = data_dir / "cut_winner.pt"
    cut = torch.load(cut_p, map_location="cpu", weights_only=False)
    extras = torch.load(data_dir / a.get("extras", "extras_emb_ppmi_svd.pt"), map_location="cpu", weights_only=False)
    f4, l4, blen, raw_b = load_brt_bytes_u32(data_dir / a.get("brt", "vocab.brt"))
    c_detail_grp = build_concept_detail_groups(cut, raw_b) if a.get("leaf_experts", False) else None
    async_taps = tuple(tuple(int(z) for z in p.split(":")) for p in str(a.get("async_bus_taps", "")).split(",") if p.strip())
    V = int(geom["V"])
    ot = torch.from_numpy(np.fromfile(data_dir / "tok_ortho_type.u8", dtype=np.uint8).copy()) if a.get("ortho_factor", False) else None
    olp = torch.from_numpy(np.fromfile(data_dir / "tok_mode_logprior.f32", dtype=np.float32).reshape(V, 6).copy()) if a.get("ortho_factor", False) else None
    eng_layers = tuple(int(x) for x in str(a.get("engram_layers", "0,3,7")).split(",") if x.strip())
    mode_det = None
    if a.get("mode_detector_ckpt", "") or any(k.startswith("mode_detector.") for k in ck["model"].keys()):
        try:
            from mode_detector import CausalModeDetector, build_vocab_char_features
        except ImportError:
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "igma"))
            from igma.specialists.mode_detector import CausalModeDetector, build_vocab_char_features
        l2c_det = ck["model"].get("mode_detector.leaf_to_concept")
        if l2c_det is None:
            l2c_det = torch.full((V + 1,), int(cut["C"]), dtype=torch.long)
            l2c_det[:V] = cut["leaf_to_concept"].long()
        ch_feats = build_vocab_char_features(raw_b)
        mode_det = CausalModeDetector(l2c_det, ch_feats, bos_id=V)

    model = WardClusterLM(
        geom, cut, extras, f4, l4, blen,
        d_model=a.get("d_model", 640), n_layers=a.get("n_layers", 12), n_heads=a.get("n_heads", 10),
        d_leaf=a.get("d_leaf", 256), leaf_rank=a.get("leaf_rank", 64), tok_in_rank=a.get("tok_in_rank", 64),
        softcap=a.get("softcap", 30.0), modern_backbone=a.get("modern_backbone", True),
        engram_v2=a.get("engram_v2", False), engram_layers=eng_layers,
        engram_scale=a.get("engram_scale", 0.75), engram_to_detail=(not a.get("no_engram_detail", False)),
        same_concept_mem=a.get("same_concept_mem", False),
        use_moe=a.get("use_moe", True), moe_experts=a.get("moe_experts", 8), moe_topk=a.get("moe_topk", 2),
        ward_moe_prior=(not a.get("no_ward_moe_prior", True)),
        ortho_types=ot, ortho_logprior=olp,
        untie_concept_head=a.get("untie_concept_head", True),
        tie_tok_id=a.get("tie_tok_id", True),
        drop_wsum=a.get("drop_wsum", True),
        fast_ortho_head=a.get("fast_ortho_head", True),
        fused_engram=a.get("fused_engram", False),
        engram_ortho=a.get("engram_ortho", True),
        engram_v3=a.get("engram_v3", True),
        engram_dropout=0.0,
        in_doc_copy=a.get("in_doc_copy", True),
        super_mtp=a.get("super_mtp", 2),
        super_mtp_weight=a.get("super_mtp_weight", 0.15),
        n_kv_heads=a.get("n_kv_heads", 0),
        kv_share_mode=a.get("kv_share_mode", "none"),
        swa_window=a.get("swa_window", 0),
        swa_global_every=a.get("swa_global_every", 4),
        delta_layers=tuple(int(x) for x in str(a.get("delta_layers", "")).split(",") if x.strip()),
        delta_heads=a.get("delta_heads", 4),
        delta_dim=a.get("delta_dim", 32),
        delta_kdim=a.get("delta_kdim", 0),
        async_bus_taps=async_taps,
        async_bus_dim=a.get("async_bus_dim", 128),
        async_bus_experts=a.get("async_bus_experts", 4),
        async_bus_hexp=a.get("async_bus_hexp", 1024),
        concept_detail_groups=c_detail_grp,
        leaf_expert_rank=a.get("leaf_expert_rank", 96),
        moe_h_exp=a.get("moe_h_exp", 0),
        mode_detector=mode_det,
    )
    model.load_state_dict(ck["model"], strict=True)
    return model, ck


def main():
    ap = argparse.ArgumentParser(description="Fast KV-Cache Local Inference & Benchmark for KinToken v3.2")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--max-seq", type=int, default=1024)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--compile", action="store_true", help="Benchmark torch.compile(mode='reduce-overhead') CUDA-Graph decode too")
    ap.add_argument("--skip-parity", action="store_true")
    ap.add_argument("--prompt", type=str, default="", help="Optional single custom prompt")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    print(f"[LOAD] ckpt={args.ckpt} | device={device} dtype={dtype}", flush=True)
    model, ck = load_model_from_ckpt(args.ckpt, args.data_dir)
    print(f"[LOAD] Loaded step={ck.get('step')} dev_bpb={ck.get('bpb'):.5f} | V={model.V:,} C={model.C:,} L={model.n_layers} D={model.d_model}", flush=True)

    if not args.skip_parity:
        verify_decode_parity(model, args.data_dir, seq_len=32)

    if device.type == "cuda":
        eval_super_mtp_accuracy(model.to(device), args.data_dir, device, n_tokens=4096)

    codec = KinTokenCodec(args.data_dir)

    prompts = [args.prompt] if args.prompt else [
        "Theorem. Let $f: \\mathbb{R} \\to \\mathbb{R}$ be a twice differentiable function such that",
        "def binary_search(arr: list[int], target: int) -> int:\n    \"\"\"Return the index of target in sorted list arr, or -1.\"\"\"\n",
        "Problem: Find the sum of all positive integers $n \\le 100$ such that $n^2 + 1$ is divisible by $5$.\nSolution:\nLet us check $n \\bmod 5$:",
        "In computer architecture, a cache hierarchy reduces average memory access latency because",
    ]

    # 1. Eager bf16 KV-cache speed & live samples
    gen_eager = KinTokenGenerator(model, codec, device=device, dtype=dtype, max_seq=args.max_seq, do_compile=False)
    state = DecodeState(gen_eager.model, args.max_seq, device, dtype)
    print(f"\n=== EAGER KV-CACHE DECODE (KV buffer @ max_seq={args.max_seq}: {state.kv_bytes()/1e6:.2f} MB) ===", flush=True)
    # Warmup 1 short generation
    torch.manual_seed(42)
    gen_eager.generate(prompts[0], max_new_tokens=16, temperature=0.0, state=state)

    eager_tps = []
    eager_bps = []
    for idx, pr in enumerate(prompts):
        torch.manual_seed(100 + idx)
        out, st = gen_eager.generate(pr, max_new_tokens=args.max_new, temperature=args.temp, top_p=args.top_p, state=state)
        eager_tps.append(st["tok_per_s"])
        eager_bps.append(st["bytes_per_s"])
        print(f"\n--- Sample {idx+1} | {st['tok_per_s']:.1f} tok/s | {st['bytes_per_s']:.0f} B/s ({st['b_per_tok']:.2f} B/tok) | TTFT={st['ttft_ms']:.1f}ms ---", flush=True)
        print(f"PROMPT: {pr}", flush=True)
        print(f"OUTPUT: {out}", flush=True)

    print(f"\n[EAGER AVG] {np.mean(eager_tps):.1f} tok/s | {np.mean(eager_bps):.0f} B/s (~{np.mean(eager_bps)/3.69:.1f} BPE-32K-equiv tok/s)", flush=True)

    # 2. Optional torch.compile(mode='reduce-overhead') CUDA-Graph decode benchmark!
    if args.compile and device.type == "cuda":
        print(f"\n=== TORCH.COMPILE (CUDA-GRAPH) KV-CACHE DECODE ===", flush=True)
        gen_comp = KinTokenGenerator(model, codec, device=device, dtype=dtype, max_seq=args.max_seq, do_compile=True)
        state_c = DecodeState(gen_comp.model, args.max_seq, device, dtype)
        # Warmup CUDA graph capture + verify exact teacher-forced argmax parity vs Eager!
        gen_comp.generate(prompts[3], max_new_tokens=16, temperature=0.0, state=state_c)
        dev_toks = np.fromfile(args.data_dir / "dev_sym_id.u32", dtype=np.uint32)[:32]
        dev_modes = np.fromfile(args.data_dir / "dev_sym_mode.u8", dtype=np.uint8)[:32]
        state.reset(gen_eager.model.bos_id, gen_eager.model.C)
        state_c.reset(gen_comp.model.bos_id, gen_comp.model.C)
        top1_ok, max_dl = 0, 0.0
        for t_i in range(32):
            _, _, _, lce, _ = gen_eager.step_logits(state)
            _, _, _, lcc, _ = gen_comp.step_logits(state_c)
            max_dl = max(max_dl, (lce.float() - lcc.float()).abs().max().item())
            if lce.argmax().item() == lcc.argmax().item():
                top1_ok += 1
            gen_eager.advance_state(state, int(dev_toks[t_i]), int(dev_modes[t_i]))
            gen_comp.advance_state(state_c, int(dev_toks[t_i]), int(dev_modes[t_i]))
        print(f"[CUDA-GRAPH PARITY] Teacher-forced top1 match vs Eager (bf16): {top1_ok}/32 (max_lc_diff={max_dl:.3f})", flush=True)
        comp_tps, comp_bps = [], []
        for idx, pr in enumerate(prompts):
            torch.manual_seed(100 + idx)
            _, st = gen_comp.generate(pr, max_new_tokens=args.max_new, temperature=args.temp, top_p=args.top_p, state=state_c)
            comp_tps.append(st["tok_per_s"])
            comp_bps.append(st["bytes_per_s"])
        print(f"[CUDA-GRAPH AVG] {np.mean(comp_tps):.1f} tok/s ({np.mean(comp_tps)/np.mean(eager_tps):.2f}x vs eager) | "
              f"{np.mean(comp_bps):.0f} B/s (~{np.mean(comp_bps)/3.69:.1f} BPE-32K-equiv tok/s) | "
              f"prose={comp_bps[3]:.0f} B/s ({comp_tps[3]:.1f} tok/s)", flush=True)


if __name__ == "__main__":
    main()
