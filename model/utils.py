"""Self-contained utility primitives for KinToken (norms, BRTOKN01/WRDT0001 loaders, ortho features)."""
import struct
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LANG_NAMES = ["fw_edu", "ita_Latn", "tur_Latn", "fas_Arab", "cmn_Hani"]


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class CausalRoPEBlockV2(nn.Module):
    """Standard Pre-Norm RoPE + QK-Norm + SwiGLU Transformer block (non-modern fallback)."""

    def __init__(self, d_model: int, n_heads: int, ffn_mult: float = 2.75):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.dh = d_model // n_heads
        self.n1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.qn = RMSNorm(self.dh)
        self.kn = RMSNorm(self.dh)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.n2 = RMSNorm(d_model)
        ffn = int(round(d_model * ffn_mult / 64.0)) * 64
        self.w13 = nn.Linear(d_model, 2 * ffn, bias=False)
        self.w2 = nn.Linear(ffn, d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask=None) -> torch.Tensor:
        B, S, D = x.shape
        qkv = self.qkv(self.n1(x)).view(B, S, 3, self.n_heads, self.dh)
        q = self.qn(qkv[:, :, 0].transpose(1, 2))
        k = self.kn(qkv[:, :, 1].transpose(1, 2))
        v = qkv[:, :, 2].transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if attn_mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        x = x + self.wo(y.transpose(1, 2).contiguous().view(B, S, D))
        u, g = self.w13(self.n2(x)).chunk(2, dim=-1)
        x = x + self.w2(F.silu(u) * g)
        return x


def load_brt_bytes_u32(brt_path: Path):
    """Load BRTOKN01 (uint32 V) -> (f4 [V+1,4], l4 [V+1,4], blen [V+1], tok_bytes_list)."""
    raw = Path(brt_path).read_bytes()
    assert raw[:8] == b"BRTOKN01", f"Bad BRTOKN01 magic: {raw[:8]!r}"
    V = struct.unpack_from("<I", raw, 8)[0]
    off = 12
    f4 = np.full((V + 1, 4), 256, dtype=np.int64)
    l4 = np.full((V + 1, 4), 256, dtype=np.int64)
    blen = np.zeros(V + 1, dtype=np.int64)
    tok_bytes = []
    for i in range(V):
        ln, _ef = struct.unpack_from("<IB", raw, off)
        off += 5
        b = raw[off:off + ln]
        off += ln
        tok_bytes.append(b)
        blen[i] = min(64, ln)
        if ln > 0:
            for k in range(min(4, ln)):
                f4[i, k] = b[k]
            for k in range(min(4, ln)):
                l4[i, 3 - k] = b[ln - 1 - k]
    return torch.from_numpy(f4), torch.from_numpy(l4), torch.from_numpy(blen), tok_bytes


def load_wrdt0001(path: Path):
    """Load WRDT0001 binary Ward tree -> (V, N_INT, max_d, lch, rch)."""
    raw = Path(path).read_bytes()
    assert raw[:8] == b"WRDT0001", f"Bad WRDT0001 magic: {raw[:8]!r}"
    V, N_INT, max_d = struct.unpack_from("<III", raw, 8)
    assert N_INT == V - 1
    lch = np.frombuffer(raw, dtype="<u4", count=N_INT, offset=20).copy()
    rch = np.frombuffer(raw, dtype="<u4", count=N_INT, offset=20 + N_INT * 4).copy()
    return V, N_INT, max_d, lch, rch


def compute_leaf_ortho8(raw_bytes) -> np.ndarray:
    """Compute 8 deterministic UTF-8 surface/orthographic features per token."""
    V = len(raw_bytes)
    feat = np.zeros((V, 8), dtype=np.float64)
    for i, b in enumerate(raw_bytes):
        if len(b) == 0:
            continue
        lead_sp = 1.0 if b[0] == 32 else 0.0
        b_strip = b[1:] if (lead_sp > 0 and len(b) > 1) else b
        c0 = b_strip[0]
        is_upper = 1.0 if (65 <= c0 <= 90) else 0.0
        is_allcaps = 1.0 if (len(b_strip) >= 2 and all(65 <= x <= 90 for x in b_strip)) else 0.0
        is_digit = 1.0 if (48 <= c0 <= 57) else 0.0
        is_ascii_alpha = 1.0 if ((65 <= c0 <= 90) or (97 <= c0 <= 122)) else 0.0
        is_nonascii = 1.0 if (c0 >= 128) else 0.0
        is_punct = 1.0 if (not is_ascii_alpha and not is_digit and not is_nonascii and c0 > 32) else 0.0
        log_len = np.log1p(len(b)) / 3.0
        feat[i] = [lead_sp, is_upper, is_allcaps, is_digit, is_ascii_alpha, is_nonascii, is_punct, log_len]
    return feat
