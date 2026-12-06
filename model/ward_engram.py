"""Ward-Engram: Multi-Resolution Ward-Tree Conditional Memory (DeepSeek Engram + Evolved Ward Hierarchy).

Key ideas:
  1. Language-Universal Tokenizer Compression via our Evolved Ward Tree:
       - Level 0 (Exact Word, V=131,072): exact 2-gram (p1, p2) for idioms, proper nouns, punctuation
       - Level 1 (Ward Concept, C=32,768): semantic 2-gram (c1, c2) & 3-gram (c1, c2, c3)
       - Level 2 (Ward Super-Cluster, S~4K): syntactic/semantic 3-gram (s1, s2, s3) & 4-gram (s1..s4)
  2. Multi-Head Deterministic Prime Hashing (K=2 independent heads per stream, O(1) lookup, 0 FLOPs).
  3. DeepSeek-Engram Context-Gated Injection at Early/Mid Layers (e.g., Layer 1 & Layer 5):
       alpha_t = sigmoid(RMSNorm(h_t) . RMSNorm(W_k e_t) / sqrt(D))
       v_t     = alpha_t * (W_v e_t)
       h_t    += out_gate * SiLU(RMSNorm(CausalDocConv4(v_t)))
     with 100% exact document-boundary isolation (0.00e+00 intra-doc & inter-doc causal leak!).
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from utils import RMSNorm


def build_ward_super_map(geom: dict, cut: dict, climb: int = 3):
    """Derive deterministic train-only Ward Super-Cluster IDs by climbing `climb` levels above Concept roots."""
    if "leaf_to_super" in cut:
        l2s = cut["leaf_to_super"].long()
        return l2s, int(l2s.max().item())
    V = int(geom["V"])
    N_INT = int(geom["N_INT"])
    lch = geom["lch"].numpy() if torch.is_tensor(geom["lch"]) else np.asarray(geom["lch"])
    rch = geom["rch"].numpy() if torch.is_tensor(geom["rch"]) else np.asarray(geom["rch"])
    l2c = cut["leaf_to_concept"].numpy() if torch.is_tensor(cut["leaf_to_concept"]) else np.asarray(cut["leaf_to_concept"])
    c_root = cut["concept_root_node"].numpy() if torch.is_tensor(cut["concept_root_node"]) else np.asarray(cut["concept_root_node"])
    c_sing = cut["concept_is_singleton"].numpy() if torch.is_tensor(cut["concept_is_singleton"]) else np.asarray(cut["concept_is_singleton"])

    parent = np.full(N_INT + V, -1, dtype=np.int64)
    for u in range(N_INT):
        parent[int(lch[u])] = u
        parent[int(rch[u])] = u

    raw_sup = np.zeros(V, dtype=np.int64)
    for v in range(V):
        c = int(l2c[v])
        u = (N_INT + v) if int(c_sing[c]) else int(c_root[c])
        for _ in range(climb):
            p = int(parent[u])
            if p <= 0:
                break
            u = p
        raw_sup[v] = u

    uniq, inv = np.unique(raw_sup, return_inverse=True)
    n_super = int(len(uniq))
    l2s = torch.cat([torch.from_numpy(inv.astype(np.int64)), torch.tensor([n_super], dtype=torch.long)], dim=0)
    return l2s, n_super


def _shift_prev_k(toks: torch.Tensor, k: int, bos_id: int, doc_ids: torch.Tensor = None) -> torch.Tensor:
    B, S = toks.shape
    if k >= S:
        return torch.full_like(toks, bos_id)
    bos = torch.full((B, k), bos_id, device=toks.device, dtype=toks.dtype)
    prev = torch.cat([bos, toks[:, :-k]], dim=1)
    if doc_ids is not None:
        same = torch.zeros((B, S), device=toks.device, dtype=torch.bool)
        same[:, k:] = (doc_ids[:, k:] == doc_ids[:, :-k])
        prev = torch.where(same, prev, torch.full_like(prev, bos_id))
    return prev


def _hash_ngram(ids_list, mults, table_size: int) -> torch.Tensor:
    # Deterministic int64 multiplicative-XOR hash (masked to positive int63 before modulo)
    h = torch.zeros_like(ids_list[0], dtype=torch.int64)
    for x, m in zip(ids_list, mults):
        h = h ^ ((x.to(torch.int64) + 1) * int(m))
    return (h & 0x7FFFFFFFFFFFFFFF) % int(table_size)


class WardEngramMemory(nn.Module):
    """Shared O(1) Multi-Resolution Ward-Tree Hashed N-Gram Lookup Bank (0 extra FLOPs!)."""

    def __init__(self, geom: dict, cut: dict, d_head: int = 32, scale_mult: float = 1.0):
        super().__init__()
        V = int(geom["V"])
        C = int(cut["C"])
        self.bos_tok = V
        self.bos_c = C

        l2c = torch.cat([cut["leaf_to_concept"].long(), torch.tensor([C], dtype=torch.long)], dim=0)
        l2s, n_super = build_ward_super_map(geom, cut, climb=3)
        self.n_super = n_super
        self.bos_s = n_super
        self.register_buffer("leaf_to_concept", l2c)
        self.register_buffer("leaf_to_super", l2s)

        # 5 multi-resolution streams x 2 independent prime hash heads = 10 sparse O(1) tables!
        # Default (scale_mult=1.0, d_head=32): ~50.3M sparse lookup params (~201 MB fp32), e_dim = 320!
        def _sz(base_p: int) -> int:
            return max(4099, int(round(base_p * scale_mult)) | 1)

        self.specs = [
            # (name, order_res, table_size, mults_h0, mults_h1)
            ("ex2", "tok", _sz(262147), (2654435761, 2246822519), (3266489917, 668265263)),
            ("c2",  "c",   _sz(131071), (374761393, 2654435761),  (1597334677, 2246822519)),
            ("c3",  "c",   _sz(262139), (2654435761, 2246822519, 3266489917), (668265263, 374761393, 1597334677)),
            ("s3",  "s",   _sz(65537),  (2246822519, 3266489917, 668265263),  (2654435761, 1597334677, 374761393)),
            ("s4",  "s",   _sz(65521),  (2654435761, 2246822519, 3266489917, 668265263),
                                        (1597334677, 374761393, 2654435761, 2246822519)),
        ]
        self.d_head = d_head
        self.e_dim = len(self.specs) * 2 * d_head

        tables = nn.ModuleDict()
        for name, _, sz, _, _ in self.specs:
            t0 = nn.Embedding(sz, d_head)
            t1 = nn.Embedding(sz, d_head)
            nn.init.normal_(t0.weight, std=0.02)
            nn.init.normal_(t1.weight, std=0.02)
            tables[f"{name}_h0"] = t0
            tables[f"{name}_h1"] = t1
        self.tables = tables

    def forward(self, toks: torch.Tensor, doc_ids: torch.Tensor = None) -> torch.Tensor:
        p1 = _shift_prev_k(toks, 1, self.bos_tok, doc_ids=doc_ids)
        p2 = _shift_prev_k(toks, 2, self.bos_tok, doc_ids=doc_ids)
        p3 = _shift_prev_k(toks, 3, self.bos_tok, doc_ids=doc_ids)
        p4 = _shift_prev_k(toks, 4, self.bos_tok, doc_ids=doc_ids)

        c1 = self.leaf_to_concept[p1]; c2 = self.leaf_to_concept[p2]; c3 = self.leaf_to_concept[p3]
        s1 = self.leaf_to_super[p1]; s2 = self.leaf_to_super[p2]; s3 = self.leaf_to_super[p3]; s4 = self.leaf_to_super[p4]

        lookup_ids = {
            "ex2": [p1, p2],
            "c2":  [c1, c2],
            "c3":  [c1, c2, c3],
            "s3":  [s1, s2, s3],
            "s4":  [s1, s2, s3, s4],
        }
        parts = []
        for name, _, sz, m0, m1 in self.specs:
            ids = lookup_ids[name]
            idx0 = _hash_ngram(ids, m0, sz)
            idx1 = _hash_ngram(ids, m1, sz)
            parts.append(self.tables[f"{name}_h0"](idx0))
            parts.append(self.tables[f"{name}_h1"](idx1))
        return torch.cat(parts, dim=-1)  # [B, S, e_dim]


class WardEngramLayerGate(nn.Module):
    """DeepSeek-Engram Context-Gated Residual Injection with Exact Doc-Isolated Causal Depthwise Conv."""

    def __init__(self, e_dim: int, d_model: int, init_gate: float = 0.05):
        super().__init__()
        self.d_model = d_model
        self.W_k = nn.Linear(e_dim, d_model, bias=False)
        self.W_v = nn.Linear(e_dim, d_model, bias=False)
        self.norm_q = RMSNorm(d_model)
        self.norm_k = RMSNorm(d_model)
        # Strictly causal kernel-4 depthwise conv weights [4, D] (w0=1, w1..w3=0 at init -> pure pass-through!)
        self.dw_w = nn.Parameter(torch.zeros(4, d_model))
        with torch.no_grad():
            self.dw_w[0].fill_(1.0)
        self.conv_norm = RMSNorm(d_model)
        self.out_gate = nn.Parameter(torch.full((d_model,), float(init_gate)))

    def forward(self, h: torch.Tensor, e_ngram: torch.Tensor, doc_ids: torch.Tensor = None, doc_masks=None) -> torch.Tensor:
        dt = h.dtype
        e = e_ngram.to(dt)
        q = self.norm_q(h).float()
        k = self.norm_k(self.W_k(e)).float()
        alpha = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) / math.sqrt(float(self.d_model))).to(dt)
        v = self.W_v(e) * alpha  # [B, S, D]

        # Exact doc-isolated strictly causal depthwise kernel-4 conv (0.00e+00 cross-doc leak!)
        B, S, D = v.shape
        w = self.dw_w.to(dt)
        out = v * w[0]
        for idx_m, k_lag in enumerate((1, 2, 3)):
            if S > k_lag:
                v_lag = F.pad(v[:, :-k_lag], (0, 0, k_lag, 0))
                if doc_masks is not None and doc_masks[idx_m] is not None:
                    v_lag = v_lag * doc_masks[idx_m]
                elif doc_ids is not None:
                    same = (doc_ids[:, k_lag:] == doc_ids[:, :-k_lag]).unsqueeze(-1).to(dt)
                    v_lag = F.pad(v[:, :-k_lag] * same, (0, 0, k_lag, 0))
                out = out + v_lag * w[k_lag]

        return h + self.out_gate.to(dt) * F.silu(self.conv_norm(out))
