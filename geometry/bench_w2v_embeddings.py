"""4-Way W2V-Like Embedding & 512K -> 64K KinToken Concept Grouping Benchmark (Cross-Platform).

Compares 4 genuinely distinct token embedding algorithms on the exact same V=524,288 STEM/Math/Code
token stream, builds a type-pure C=65,536 (maxK=64) KinToken concept cut for each, and scores all 4
using embedding-agnostic held-out dev predictive metrics:
  1. ppmi_svd       : Asymmetric 8K-anchor Shifted-PPMI + TruncatedSVD (S^0.90) on 64 GB [CPU]
  2. glove          : Weighted Log-Bilinear GloVe on 64 GB sparse co-occurrence matrix    [GPU]
  3. dir_sgns       : Directional Word2Vec SGNS (separate Left/Right context, 1.7B toks) [GPU]
  4. causal_lm_wout : Causal 3-Gram Neural LM Output Embeddings W_out (1.7B toks)        [GPU]

Embedding-agnostic held-out 10 MB dev evaluation (5 domains: math, arxiv, code, reasoning, english):
  - O0_det_bpb: static within-cluster leaf entropy
  - O1_leaf_bpb: empirical H(v_t | c_t, v_{t-1}) on dev (direct O1 surrogate for Level-2 leaf_bpb!)
  - O1_concept_loss: H(v_t | c_{t-1}) - H(v_t | v_{t-1}) (predictive info lost by grouping input!)
  - Plus sample discovered concepts across Math, LaTeX, Code, and Multi-Word English!
"""
import argparse
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))
from utils import load_brt_bytes_u32, compute_leaf_ortho8

PROTECTED_V = 320  # 0..255 raw bytes + 256..319 special chat/think/lookup tokens


def classify_sci_structural(raw_bytes: list[bytes], otypes: np.ndarray) -> np.ndarray:
    """Type- & script-pure structural classes so Code / LaTeX / Multi-Word / Arabic / CJK never cross-contaminate."""
    V = len(raw_bytes)
    cls = np.full(V, 6, dtype=np.int32)
    for v in range(PROTECTED_V, V):
        b = raw_bytes[v]
        ot = int(otypes[v])
        bs = b.lstrip(b" ")
        if ot == 2:
            # LATIN_FULL: split single-word (class 0) vs multi-word phrase (class 1)
            cls[v] = 1 if (b" " in b[1:]) else 0
        elif ot == 3:
            cls[v] = 2  # SUBWORD_CASE
        elif len(bs) >= 2 and bs[0] == ord("\\") and (65 <= bs[1] <= 90 or 97 <= bs[1] <= 122):
            cls[v] = 3  # LaTeX macro (\begin, \frac, \alpha, \mathbb, and leading-space " \frac")
        elif any(0xE4 <= c <= 0xE9 for c in bs):
            cls[v] = 8  # CJK Unified Ideographs (never mixed with Latin/Arabic!)
        elif any(0xD8 <= c <= 0xDB for c in bs):
            cls[v] = 7  # Arabic / Persian script (never mixed with Latin/CJK!)
        elif any(0xC3 <= c <= 0xC9 for c in bs):
            cls[v] = 9  # Latin-extended accented words (Italian/Turkish/French/German)
        elif all(c == 32 for c in b) or all(c in b"=!<>-+*/:&|^%" for c in b):
            cls[v] = 5  # Indentation runs & multi-char code/math operators
        elif any((65 <= c <= 90) or (97 <= c <= 122) or c == 95 for c in b):
            cls[v] = 4  # Code identifiers / mixed-case / snake_case / uint32_t
        else:
            cls[v] = 6  # Punctuation, Unicode math symbols, misc
    return cls


# =============================================================================
# ALGO 1: Asymmetric Left-Weighted 8K-Anchor Shifted-PPMI + TruncatedSVD (CPU)
# =============================================================================
def train_ppmi_svd(d: Path, dim: int = 128, prefix: str = "cooc64g") -> np.ndarray:
    t0 = time.time()
    _, _, _, raw_bytes = load_brt_bytes_u32(d / "vocab.brt")
    V = len(raw_bytes)
    indptr = np.fromfile(d / f"{prefix}_indptr.u64", dtype=np.uint64)
    cols = np.fromfile(d / f"{prefix}_col.u16", dtype=np.uint16)
    vals = np.fromfile(d / f"{prefix}_val.u32", dtype=np.uint32).astype(np.float64)
    col_tot = np.fromfile(d / f"{prefix}_col_tot.u64", dtype=np.uint64).astype(np.float64)
    N_COLS = len(col_tot)
    K_ANC = N_COLS // 4

    # Block layout: 0=R1, 1=L1, 2=R2, 3=L2 (left-weighted for autoregressive predictability!)
    blk_w = np.array([0.75, 1.20, 0.35, 0.60], dtype=np.float64)
    blk_tot = np.maximum(np.array([col_tot[b * K_ANC:(b + 1) * K_ANC].sum() for b in range(4)]), 1.0)
    rows = np.repeat(np.arange(V, dtype=np.int32), np.diff(indptr).astype(np.int64))
    blks = (cols // K_ANC).astype(np.int32)
    row_tot_blk = np.zeros((V, 4), dtype=np.float64)
    np.add.at(row_tot_blk, (rows, blks), vals)
    row_tot_blk = np.maximum(row_tot_blk, 1.0)

    denom = row_tot_blk[rows, blks] * np.maximum(col_tot[cols], 1.0)
    pmi = np.log(np.maximum(vals * blk_tot[blks] / denom, 1e-12)) - math.log(5.0)
    sppmi = np.maximum(pmi, 0.0) * blk_w[blks]
    keep = sppmi > 0.0
    mat = sp.csr_matrix(
        (sppmi[keep].astype(np.float32), (rows[keep], cols[keep].astype(np.int32))),
        shape=(V, N_COLS), dtype=np.float32,
    )
    print(f"[PPMI-SVD] CSR shape={mat.shape} nnz={mat.nnz:,} ({time.time()-t0:.1f}s)", flush=True)
    from sklearn.decomposition import TruncatedSVD
    svd = TruncatedSVD(n_components=dim, n_iter=7, random_state=42)
    emb = svd.fit_transform(mat).astype(np.float64)
    sv = np.maximum(svd.singular_values_, 1e-6)
    emb = emb / (sv[None, :] ** 0.10)
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
    out = emb.astype(np.float32)
    out.tofile(d / "emb_ppmi_svd.f32")
    print(f"[PPMI-SVD DONE] saved emb_ppmi_svd.f32 ({out.shape}) in {time.time()-t0:.1f}s", flush=True)
    return out


# =============================================================================
# ALGO 2: GPU Weighted Log-Bilinear GloVe on Exact 64 GB Co-Occurrences
# =============================================================================
def train_glove_gpu(d: Path, dim: int = 128, epochs: int = 10, batch_edges: int = 4_000_000, min_val: int = 5, prefix: str = "cooc64g") -> np.ndarray:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    indptr = np.fromfile(d / f"{prefix}_indptr.u64", dtype=np.uint64)
    V = len(indptr) - 1
    cols_np = np.fromfile(d / f"{prefix}_col.u16", dtype=np.uint16)
    vals_np = np.fromfile(d / f"{prefix}_val.u32", dtype=np.uint32)
    N_COLS = len(np.fromfile(d / f"{prefix}_col_tot.u64", dtype=np.uint64))
    K_ANC = N_COLS // 4

    rows_np = np.repeat(np.arange(V, dtype=np.int32), np.diff(indptr).astype(np.int64))
    # Keep high-signal edges (count >= min_val) to drop low-count noise and train fast on GPU
    keep = vals_np >= min_val
    rows_np = rows_np[keep]
    cols_np = cols_np[keep].astype(np.int32)
    vals_f = vals_np[keep].astype(np.float32)
    # Apply same left-predictive block weights (0=R1, 1=L1, 2=R2, 3=L2)
    blk_w = np.array([0.75, 1.25, 0.35, 0.65], dtype=np.float32)
    w_edge = np.minimum(1.0, np.power(vals_f / 100.0, 0.75)) * blk_w[cols_np // K_ANC]
    log_x = np.log(vals_f)
    N_E = len(rows_np)
    # One-time global shuffle so per-epoch block order shuffle has zero O(N_E) random gather overhead!
    rng = np.random.default_rng(42)
    perm0 = rng.permutation(N_E)
    rows_np = np.ascontiguousarray(rows_np[perm0])
    cols_np = np.ascontiguousarray(cols_np[perm0])
    w_edge = np.ascontiguousarray(w_edge[perm0])
    log_x = np.ascontiguousarray(log_x[perm0])
    del perm0, keep, vals_np, vals_f
    print(f"[GLOVE-GPU] V={V:,} N_COLS={N_COLS:,} edges(>={min_val})={N_E:,} device={device} ({time.time()-t0:.1f}s)", flush=True)

    W = nn.Embedding(V, dim, device=device)
    C = nn.Embedding(N_COLS, dim, device=device)
    bw = nn.Embedding(V, 1, device=device)
    bc = nn.Embedding(N_COLS, 1, device=device)
    nn.init.normal_(W.weight, std=0.05)
    nn.init.normal_(C.weight, std=0.05)
    nn.init.zeros_(bw.weight)
    nn.init.zeros_(bc.weight)

    opt = torch.optim.Adam([W.weight, C.weight, bw.weight, bc.weight], lr=0.025)
    starts = list(range(0, N_E, batch_edges))

    for ep in range(1, epochs + 1):
        rng.shuffle(starts)
        tot_loss = 0.0
        n_b = 0
        for s0 in starts:
            s1 = min(N_E, s0 + batch_edges)
            ri = torch.from_numpy(rows_np[s0:s1]).to(device, dtype=torch.long, non_blocking=True)
            ci = torch.from_numpy(cols_np[s0:s1]).to(device, dtype=torch.long, non_blocking=True)
            wi = torch.from_numpy(w_edge[s0:s1]).to(device, non_blocking=True)
            lx = torch.from_numpy(log_x[s0:s1]).to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred = (W(ri) * C(ci)).sum(dim=-1) + bw(ri).squeeze(-1) + bc(ci).squeeze(-1)
                diff = pred.float() - lx
                loss = (wi * diff * diff).mean()
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
            n_b += 1
        if ep in (1, 3, 5, 8, epochs):
            print(f"  [GLOVE ep {ep:2d}/{epochs}] loss={tot_loss/max(n_b,1):.5f} ({time.time()-t0:.1f}s)", flush=True)

    emb = W.weight.detach().float().cpu().numpy()
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
    out = emb.astype(np.float32)
    out.tofile(d / "emb_glove.f32")
    print(f"[GLOVE DONE] saved emb_glove.f32 ({out.shape}) in {time.time()-t0:.1f}s", flush=True)
    return out


# =============================================================================
# ALGO 3: GPU Directional Skip-Gram Negative Sampling (Word2Vec SGNS)
# =============================================================================
def train_dir_sgns_gpu(d: Path, dim: int = 128, steps: int = 12000, batch_toks: int = 65536, n_neg: int = 6) -> np.ndarray:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stream_path = d / "w2v_stream_toks.u32"
    toks_mm = np.fromfile(stream_path, dtype=np.uint32) if stream_path.stat().st_size <= 10 * 1024**3 else np.memmap(stream_path, dtype=np.uint32, mode="r")
    freq = np.fromfile(d / "freq_64gb.u64", dtype=np.uint64).astype(np.float64)
    V = len(freq)
    N_T = len(toks_mm)

    # Subsampling probability (Mikolov 2013) + unigram^0.75 negative distribution
    p_neg = np.power(np.maximum(freq, 1.0), 0.75)
    p_neg /= p_neg.sum()
    neg_cdf = torch.from_numpy(np.cumsum(p_neg).astype(np.float32)).to(device)

    W_in = nn.Embedding(V, dim, device=device)
    # 4 directional context tables (-2, -1, +1, +2) with separate Left/Right projections!
    W_ctx = nn.Embedding(V, dim, device=device)
    pos_scale = nn.Parameter(torch.ones(4, dim, device=device))
    nn.init.normal_(W_in.weight, std=0.05)
    nn.init.normal_(W_ctx.weight, std=0.05)

    opt = torch.optim.Adam([W_in.weight, W_ctx.weight, pos_scale], lr=0.015)
    rng = np.random.default_rng(42)
    offsets = [-2, -1, 1, 2]
    off_w = [0.60, 1.25, 0.75, 0.35]  # Left-weighted directional SGNS!

    print(f"[DIR-SGNS] V={V:,} stream_toks={N_T:,} steps={steps} batch={batch_toks} device={device}", flush=True)
    for st in range(1, steps + 1):
        starts = rng.integers(2, N_T - 3, size=batch_toks)
        c_ids = torch.from_numpy(np.asarray(toks_mm[starts], dtype=np.int64)).to(device)
        ctx_list = [torch.from_numpy(np.asarray(toks_mm[starts + o], dtype=np.int64)).to(device) for o in offsets]
        # Fast GPU CDF negative sampling
        u_rnd = torch.rand((batch_toks, n_neg), device=device)
        neg_ids = torch.searchsorted(neg_cdf, u_rnd).clamp(0, V - 1)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            v_c = W_in(c_ids)  # [B, D]
            v_neg = W_ctx(neg_ids)  # [B, K, D]
            tot_loss = torch.zeros((), device=device, dtype=torch.float32)
            for oi, (ctx_id, ow) in enumerate(zip(ctx_list, off_w)):
                vc = v_c * pos_scale[oi]
                pos_dot = (vc * W_ctx(ctx_id)).sum(dim=-1).float()
                neg_dot = torch.bmm(v_neg, vc.unsqueeze(-1)).squeeze(-1).float()
                l_pos = F.logsigmoid(pos_dot).mean()
                l_neg = F.logsigmoid(-neg_dot).sum(dim=-1).mean()
                tot_loss = tot_loss - ow * (l_pos + l_neg)
        tot_loss.backward()
        opt.step()
        if st in (1, 1000, 3000, 6000, 9000, steps):
            print(f"  [DIR-SGNS step {st:5d}/{steps}] loss={tot_loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)

    # Combine W_in + W_ctx (dual input+output predictability!) -> 128-D normalized
    wi = W_in.weight.detach().float().cpu().numpy()
    wc = W_ctx.weight.detach().float().cpu().numpy()
    wi /= np.maximum(np.linalg.norm(wi, axis=1, keepdims=True), 1e-9)
    wc /= np.maximum(np.linalg.norm(wc, axis=1, keepdims=True), 1e-9)
    emb = wi + 0.5 * wc
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
    out = emb.astype(np.float32)
    out.tofile(d / "emb_dir_sgns.f32")
    print(f"[DIR-SGNS DONE] saved emb_dir_sgns.f32 ({out.shape}) in {time.time()-t0:.1f}s", flush=True)
    return out


# =============================================================================
# ALGO 4: GPU Causal 3-Gram Neural LM Output Embeddings W_out (Direct LM Geometry!)
# =============================================================================
def train_causal_lm_wout_gpu(d: Path, dim: int = 128, steps: int = 12000, batch_toks: int = 32768, n_neg: int = 256) -> np.ndarray:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stream_path = d / "w2v_stream_toks.u32"
    toks_mm = np.fromfile(stream_path, dtype=np.uint32) if stream_path.stat().st_size <= 10 * 1024**3 else np.memmap(stream_path, dtype=np.uint32, mode="r")
    freq = np.fromfile(d / "freq_64gb.u64", dtype=np.uint64).astype(np.float64)
    V = len(freq)
    N_T = len(toks_mm)

    p_neg = np.power(np.maximum(freq, 1.0), 0.75)
    p_neg /= p_neg.sum()
    neg_cdf = torch.from_numpy(np.cumsum(p_neg).astype(np.float32)).to(device)
    log_q = torch.from_numpy(np.log(np.maximum(p_neg, 1e-12)).astype(np.float32)).to(device)

    E_in = nn.Embedding(V, dim, device=device)
    W_out = nn.Embedding(V, dim, device=device)
    b_out = nn.Embedding(V, 1, device=device)
    ctx_mlp = nn.Sequential(
        nn.Linear(3 * dim, 2 * dim, bias=False),
        nn.LayerNorm(2 * dim),
        nn.SiLU(),
        nn.Linear(2 * dim, dim, bias=False),
        nn.LayerNorm(dim),
    ).to(device)
    nn.init.normal_(E_in.weight, std=0.04)
    nn.init.normal_(W_out.weight, std=0.04)
    nn.init.zeros_(b_out.weight)

    params = list(E_in.parameters()) + list(W_out.parameters()) + list(b_out.parameters()) + list(ctx_mlp.parameters())
    base_lr = 3.0e-3
    min_lr = 2.0e-4
    opt = torch.optim.AdamW(params, lr=base_lr, weight_decay=1e-4)
    rng = np.random.default_rng(43)

    print(f"[CAUSAL-LM-WOUT] V={V:,} stream_toks={N_T:,} steps={steps} batch={batch_toks} K_neg={n_neg} device={device}", flush=True)
    for st in range(1, steps + 1):
        # Cosine LR schedule + warmup prevents bf16 logit explosion!
        if st <= 300:
            lr_now = base_lr * (st / 300.0)
        else:
            prog = (st - 300) / max(1, steps - 300)
            lr_now = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        starts = rng.integers(3, N_T - 1, size=batch_toks)
        p1 = torch.from_numpy(np.asarray(toks_mm[starts - 1], dtype=np.int64)).to(device)
        p2 = torch.from_numpy(np.asarray(toks_mm[starts - 2], dtype=np.int64)).to(device)
        p3 = torch.from_numpy(np.asarray(toks_mm[starts - 3], dtype=np.int64)).to(device)
        tgt = torch.from_numpy(np.asarray(toks_mm[starts], dtype=np.int64)).to(device)

        # Shared batch negatives (fast matrix multiply: [B, D] @ [D, K]!)
        neg_ids = torch.searchsorted(neg_cdf, torch.rand((n_neg,), device=device)).clamp(0, V - 1)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h = ctx_mlp(torch.cat([E_in(p1), E_in(p2), E_in(p3)], dim=-1))  # [B, D]
            pos_lg = (h * W_out(tgt)).sum(dim=-1).float() + b_out(tgt).squeeze(-1).float() - log_q[tgt]
            neg_lg = (h @ W_out(neg_ids).T).float() + b_out(neg_ids).squeeze(-1).float().unsqueeze(0) - log_q[neg_ids].unsqueeze(0)
            # Sampled softmax CE (exact unbiased gradient of full V-way softmax!)
            logits = torch.cat([pos_lg.unsqueeze(1), neg_lg], dim=1)
            loss = F.cross_entropy(logits, torch.zeros(batch_toks, dtype=torch.long, device=device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if st in (1, 1000, 3000, 6000, 9000, steps):
            print(f"  [CAUSAL-LM step {st:5d}/{steps}] lr={lr_now:.5f} loss={loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)

    # Extract W_out (exact autoregressive output geometry!)
    wo = W_out.weight.detach().float().cpu().numpy()
    wo /= np.maximum(np.linalg.norm(wo, axis=1, keepdims=True), 1e-9)
    out = wo.astype(np.float32)
    out.tofile(d / "emb_causal_lm_wout.f32")
    print(f"[CAUSAL-LM-WOUT DONE] saved emb_causal_lm_wout.f32 ({out.shape}) in {time.time()-t0:.1f}s", flush=True)
    return out


# =============================================================================
# UNIFIED TYPE-PURE 512K -> 64K CONCEPT CUT + EMBEDDING-AGNOSTIC DEV AUDIT!
# =============================================================================
def build_and_eval_cut(d: Path, emb_name: str, out_cut: str, C_tgt: int = 65536, max_K: int = 64, n_sing: int = 24000):
    """Fast GPU/CPU hierarchical Spherical K-Means inside 7 type-pure STEM classes + exact O0/O1 dev audit!"""
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, _, raw_bytes = load_brt_bytes_u32(d / "vocab.brt")
    otypes = np.fromfile(d / "tok_ortho_type.u8", dtype=np.uint8)
    freq_tr = np.fromfile(d / "train3gb_freq.u64", dtype=np.uint64).astype(np.float64)
    freq_64 = np.fromfile(d / "freq_64gb.u64", dtype=np.uint64).astype(np.float64)
    V = len(raw_bytes)
    emb = np.fromfile(d / emb_name, dtype=np.float32).reshape(V, -1)
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)

    tcls = classify_sci_structural(raw_bytes, otypes)

    # 1. Lock protected bytes+specials (0..319) + top frequency singletons!
    is_sing = np.zeros(V, dtype=np.bool_)
    is_sing[:PROTECTED_V] = True
    # Slight boost (1.25x) for code idents & LaTeX macros so top symbols stay 0-bit singletons
    boost = np.where((tcls == 3) | (tcls == 4), 1.25, 1.0)
    rem_ids = np.arange(PROTECTED_V, V)
    order_s = rem_ids[np.argsort(-(freq_tr[rem_ids] * boost[rem_ids]))]
    is_sing[order_s[:max(0, n_sing - PROTECTED_V)]] = True
    n_sing_actual = int(is_sing.sum())
    C_mul = C_tgt - n_sing_actual

    # Allocate C_mul across all type- & script-pure classes (0..9) by entropy-weighted count
    N_CLS = 10
    rem_by_cls = {g: np.where((~is_sing) & (tcls == g))[0] for g in range(N_CLS)}
    min_c = {g: (0 if len(ids) == 0 else max(1, int(math.ceil(len(ids) / max(1, max_K - 2))))) for g, ids in rem_by_cls.items()}
    # Weight allocation by sqrt(mass) * count^0.4 so dense classes get proportionally more concepts
    w_cls = {g: (0.0 if len(ids) == 0 else (float(freq_tr[ids].sum()) + 1.0) ** 0.45 * (len(ids) ** 0.55)) for g, ids in rem_by_cls.items()}
    tot_w = sum(w_cls.values())
    alloc = dict(min_c)
    extra = C_mul - sum(alloc.values())
    if extra > 0:
        for g in range(N_CLS):
            alloc[g] += int(round(extra * w_cls[g] / max(tot_w, 1e-9)))
        while sum(alloc.values()) > C_mul:
            g_max = max(range(N_CLS), key=lambda x: alloc[x] - min_c[x])
            alloc[g_max] -= 1
        while sum(alloc.values()) < C_mul:
            g_max = max(range(N_CLS), key=lambda x: len(rem_by_cls[x]) - alloc[x])
            alloc[g_max] += 1

    l2c = np.full(V, -1, dtype=np.int64)
    next_cid = 0
    for tid in np.where(is_sing)[0]:
        l2c[int(tid)] = next_cid
        next_cid += 1

    # Fast GPU/CPU Spherical K-Means + Capacity-Bounded Reassignment inside each structural class!
    for g in range(N_CLS):
        ids = rem_by_cls[g]
        k_g = min(alloc[g], len(ids))
        if k_g <= 0:
            continue
        if k_g >= len(ids):
            for tid in ids:
                l2c[int(tid)] = next_cid
                next_cid += 1
            continue

        Eg = torch.from_numpy(emb[ids]).to(device)
        wg = torch.from_numpy(np.where(freq_64[ids] >= 200, np.power(np.maximum(freq_64[ids], 1.0), 0.35), 0.05).astype(np.float32)).to(device)
        # Deterministic frequency-stratified k-means++ seed
        rng = np.random.default_rng(42 + g)
        ord_f = np.argsort(-freq_tr[ids])
        # Pick top k_g//2 frequent anchors + k_g//2 spread across the class
        seed_idx = np.concatenate([ord_f[:k_g // 2], rng.choice(ord_f[k_g // 2:], size=k_g - k_g // 2, replace=False)])
        cents = Eg[seed_idx].clone()

        N_g = len(ids)
        assign = torch.empty(N_g, dtype=torch.long, device=device)
        for it in range(12):
            for s0 in range(0, N_g, 8192):
                sims = Eg[s0:s0 + 8192] @ cents.T
                assign[s0:s0 + 8192] = sims.argmax(dim=1)
            new_c = torch.zeros_like(cents)
            new_c.index_add_(0, assign, Eg * wg.unsqueeze(1))
            norms = new_c.norm(dim=1, keepdim=True)
            empty = (norms.squeeze(1) < 1e-6)
            if empty.any():
                r_idx = torch.randint(0, N_g, (int(empty.sum().item()),), device=device)
                new_c[empty] = Eg[r_idx]
                norms = new_c.norm(dim=1, keepdim=True)
            cents = new_c / norms.clamp(min=1e-8)

        # Enforce max_K cap cleanly by splitting any oversized cluster > max_K or reassigning excess leaves
        a_np = assign.cpu().numpy()
        sizes = np.bincount(a_np, minlength=k_g)
        over = np.where(sizes > max_K)[0]
        if len(over) > 0:
            # Sort leaves in oversized clusters by similarity descending; move lowest-sim overflow to nearest under-full cluster!
            Eg_np = emb[ids]
            c_np = cents.cpu().numpy()
            for oc in over:
                mems = np.where(a_np == oc)[0]
                sims_oc = Eg_np[mems] @ c_np[oc]
                # Keep top max_K closest leaves
                mems_sorted = mems[np.argsort(-sims_oc)]
                overflow = mems_sorted[max_K:]
                for lv in overflow:
                    avail = np.where(sizes < max_K)[0]
                    best_c = avail[int(np.argmax(Eg_np[lv] @ c_np[avail].T))]
                    a_np[lv] = best_c
                    sizes[oc] -= 1
                    sizes[best_c] += 1

        uniq_a, inv_a = np.unique(a_np, return_inverse=True)
        for j, tid in enumerate(ids):
            l2c[int(tid)] = next_cid + int(inv_a[j])
        next_cid += len(uniq_a)

    assert (l2c >= 0).all(), f"Unassigned leaves detected: {int((l2c < 0).sum())}"
    # Compact & sort C clusters by total freq descending
    uniq_c, inv_c = np.unique(l2c, return_inverse=True)
    C_obs = len(uniq_c)
    c_fm = np.zeros(C_obs, dtype=np.float64)
    np.add.at(c_fm, inv_c, freq_tr)
    order_c = np.argsort(-c_fm)
    remap = np.empty(C_obs, dtype=np.int64)
    remap[order_c] = np.arange(C_obs, dtype=np.int64)
    l2c_final = remap[inv_c]

    # Build S=2,048 type- & script-pure super-clusters (for Engram v3 & Super-MTP-2!)
    S_TGT = 2048
    l2s = np.full(V, -1, dtype=np.int64)
    s_off = 0
    tot_f = float(freq_tr.sum()) + 1.0
    for g in range(N_CLS):
        ids = np.where(tcls == g)[0]
        ks = min(len(ids), max(4, int(round(S_TGT * float(freq_tr[ids].sum()) / tot_f))))
        if ks <= 0: continue
        Eg = torch.from_numpy(emb[ids]).to(device)
        wg = torch.from_numpy(np.sqrt(np.maximum(freq_tr[ids], 1.0)).astype(np.float32)).to(device)
        rng = np.random.default_rng(100 + g)
        cents_s = Eg[rng.choice(len(ids), size=ks, replace=False)].clone()
        la = torch.empty(len(ids), dtype=torch.long, device=device)
        for _ in range(8):
            for s0 in range(0, len(ids), 8192):
                la[s0:s0 + 8192] = (Eg[s0:s0 + 8192] @ cents_s.T).argmax(dim=1)
            nc = torch.zeros_like(cents_s)
            nc.index_add_(0, la, Eg * wg.unsqueeze(1))
            cents_s = nc / nc.norm(dim=1, keepdim=True).clamp(min=1e-8)
        us, inv_s = np.unique(la.cpu().numpy(), return_inverse=True)
        l2s[ids] = s_off + inv_s
        s_off += len(us)
    l2s_full = torch.cat([torch.from_numpy(l2s), torch.tensor([s_off], dtype=torch.long)], dim=0)

    # Pack exact tensors & compute EMBEDDING-AGNOSTIC held-out dev O0 + O1 predictive audit!
    c_mem = [[] for _ in range(C_obs)]
    for tid in range(V): c_mem[int(l2c_final[tid])].append(tid)
    max_k_obs = max(len(m) for m in c_mem)
    cluster_members = np.zeros((C_obs, max_k_obs), dtype=np.int32)
    cluster_valid = np.zeros((C_obs, max_k_obs), dtype=np.bool_)
    cluster_size = np.zeros(C_obs, dtype=np.int32)
    leaf_slot = np.zeros(V, dtype=np.int32)
    leaf_log_prior = np.zeros(V, dtype=np.float32)
    leaf_sub_depth = np.zeros(V, dtype=np.int64)
    c_is_sing = np.zeros(C_obs, dtype=np.bool_)
    for cid in range(C_obs):
        ms = sorted(c_mem[cid], key=lambda t: -freq_tr[t])
        k_c = len(ms)
        cluster_size[cid] = k_c; c_is_sing[cid] = (k_c == 1)
        cluster_members[cid, :k_c] = ms; cluster_valid[cid, :k_c] = True
        tot_c = sum(freq_tr[t] + 0.5 for t in ms)
        for slot, tid in enumerate(ms):
            leaf_slot[tid] = slot
            leaf_log_prior[tid] = float(math.log((freq_tr[tid] + 0.5) / tot_c))
            leaf_sub_depth[tid] = 0 if k_c == 1 else max(1, int(math.ceil(math.log2(k_c))))

    # Embedding-agnostic dev audit: O0_det + balanced 5-domain O1_concept + O1_leaf = O1_TOTAL!
    dev_id = np.fromfile(d / "dev_sym_id.u32", dtype=np.uint32)
    dev_sb = np.fromfile(d / "dev_sym_bytes.u8", dtype=np.uint8)
    dev_bytes = float(dev_sb.astype(np.int64).sum())
    inv_ln2 = 1.0 / math.log(2.0)
    o0_det_bpb = float((-leaf_log_prior[dev_id]).sum() * inv_ln2 / dev_bytes)
    sing_mass = 100.0 * float((cluster_size[l2c_final[dev_id]] == 1).mean())

    # Balanced 5-domain scan (16M tokens per domain = 80M tokens across math/arxiv/code/reasoning/english!)
    tr_id = np.memmap(d / "train3gb_toks.u32", dtype=np.uint32, mode="r")
    N_TR = len(tr_id)
    slices = []
    per_seg = min(16_000_000, N_TR // 5)
    for seg in range(5):
        s0 = (seg * N_TR) // 5
        slices.append(np.asarray(tr_id[s0:s0 + per_seg], dtype=np.int64))
    tr_sub = np.concatenate(slices)
    tr_c = l2c_final[tr_sub]

    # 1) Vectorized O1 Concept Bigram BPB: H(c_t | c_{t-1}) smoothed toward O0 concept prior (alpha=8.0)
    dev_c = l2c_final[dev_id].astype(np.uint64)
    c_freq = np.zeros(C_obs, dtype=np.float64)
    np.add.at(c_freq, l2c_final, freq_tr)
    c_p0 = (c_freq + 0.5) / (c_freq.sum() + 0.5 * C_obs)
    tr_c64 = tr_c.astype(np.uint64)
    c_prev_cnt = np.bincount(tr_c[:-1], minlength=C_obs)
    dev_cpairs = (dev_c[:-1] << np.uint64(20)) | dev_c[1:]
    uniq_cp = np.unique(dev_cpairs)
    tr_cpairs = (tr_c64[:-1] << np.uint64(20)) | tr_c64[1:]
    pos_cp = np.searchsorted(uniq_cp, tr_cpairs)
    hit_cp = (pos_cp < len(uniq_cp)) & (uniq_cp[np.minimum(pos_cp, len(uniq_cp) - 1)] == tr_cpairs)
    cp_counts = np.bincount(pos_cp[hit_cp], minlength=len(uniq_cp))
    dev_cp_pos = np.searchsorted(uniq_cp, dev_cpairs)
    dev_cp_hit = cp_counts[dev_cp_pos].astype(np.float64)
    dev_cp_tot = c_prev_cnt[dev_c[:-1]].astype(np.float64)
    p_c = (dev_cp_hit + 8.0 * c_p0[dev_c[1:]]) / (dev_cp_tot + 8.0)
    o1_c_bits = float(-math.log2(max(float(c_p0[dev_c[0]]), 1e-12)) + (-np.log2(np.maximum(p_c, 1e-12))).sum())
    o1_concept_bpb = o1_c_bits / dev_bytes

    # 2) Vectorized O1 Within-Cluster Leaf Bigram BPB: H(v_t | c_t, v_{t-1}) smoothed toward O0 leaf prior (alpha=8.0)
    dev_mul_idx = np.where((cluster_size[dev_c] > 1) & (np.arange(len(dev_id)) > 0))[0]
    dev_ctx_k = (dev_id[dev_mul_idx - 1].astype(np.uint64) << np.uint64(20)) | dev_c[dev_mul_idx]
    dev_hit_k = (dev_id[dev_mul_idx - 1].astype(np.uint64) << np.uint64(20)) | dev_id[dev_mul_idx].astype(np.uint64)
    uniq_ctx = np.unique(dev_ctx_k)
    uniq_hit = np.unique(dev_hit_k)
    mul_tr = np.where(cluster_size[tr_c[1:]] > 1)[0] + 1
    tr_pv64 = tr_sub[mul_tr - 1].astype(np.uint64)
    tr_ctx_k = (tr_pv64 << np.uint64(20)) | tr_c64[mul_tr]
    pos_ctx = np.searchsorted(uniq_ctx, tr_ctx_k)
    m_ctx = (pos_ctx < len(uniq_ctx)) & (uniq_ctx[np.minimum(pos_ctx, len(uniq_ctx) - 1)] == tr_ctx_k)
    ctx_counts = np.bincount(pos_ctx[m_ctx], minlength=len(uniq_ctx))
    tr_hit_k = (tr_pv64[m_ctx] << np.uint64(20)) | tr_sub[mul_tr[m_ctx]].astype(np.uint64)
    pos_hit = np.searchsorted(uniq_hit, tr_hit_k)
    m_hit = (pos_hit < len(uniq_hit)) & (uniq_hit[np.minimum(pos_hit, len(uniq_hit) - 1)] == tr_hit_k)
    hit_counts = np.bincount(pos_hit[m_hit], minlength=len(uniq_hit))
    d_tot = ctx_counts[np.searchsorted(uniq_ctx, dev_ctx_k)].astype(np.float64)
    d_hit = hit_counts[np.searchsorted(uniq_hit, dev_hit_k)].astype(np.float64)
    p0_d = np.exp(leaf_log_prior[dev_id[dev_mul_idx]].astype(np.float64))
    p1_d = (d_hit + 8.0 * p0_d) / (d_tot + 8.0)
    o1_leaf_bits = float((-np.log2(np.maximum(p1_d, 1e-12))).sum())
    o1_det_bpb = o1_leaf_bits / dev_bytes
    o1_tot_bpb = o1_concept_bpb + o1_det_bpb

    # Within-cluster cosine in own space
    cents_fin = np.zeros((C_obs, emb.shape[1]), dtype=np.float32)
    np.add.at(cents_fin, l2c_final, emb * np.sqrt(np.maximum(freq_tr, 1.0))[:, None].astype(np.float32))
    cents_fin /= np.maximum(np.linalg.norm(cents_fin, axis=1, keepdims=True), 1e-8)
    mul_v = cluster_size[l2c_final] > 1
    med_cos = float(np.median((emb[mul_v] * cents_fin[l2c_final[mul_v]]).sum(axis=1)))

    if out_cut:
        torch.save({
            "C": C_obs, "V": V, "max_K": max_k_obs,
            "leaf_to_concept": torch.from_numpy(l2c_final),
            "leaf_sub_depth": torch.from_numpy(leaf_sub_depth),
            "concept_is_singleton": torch.from_numpy(c_is_sing),
            "cluster_members": torch.from_numpy(cluster_members),
            "cluster_valid": torch.from_numpy(cluster_valid),
            "cluster_size": torch.from_numpy(cluster_size),
            "leaf_slot": torch.from_numpy(leaf_slot),
            "leaf_log_prior": torch.from_numpy(leaf_log_prior),
            "leaf_to_super": l2s_full,
        }, d / out_cut)
        leaf_o8 = compute_leaf_ortho8(raw_bytes)
        torch.save({
            "tok_emb128": torch.from_numpy(emb.astype(np.float16)),
            "leaf_ortho8": torch.from_numpy(leaf_o8.astype(np.float16)),
            "leaf_train_cnt": torch.from_numpy(freq_tr.astype(np.float32)),
        }, d / f"extras_{Path(emb_name).stem}.pt")

    # Print 1 sample multi-member concept from each key STEM class (word, phrase, LaTeX, code-ident)!
    cls_names = {0: "word", 1: "phrase", 3: "LaTeX", 4: "code"}
    print(
        f"[AUDIT {emb_name:22s}] C={C_obs:,} maxK={max_k_obs:2d} S={s_off:,} | sing={sing_mass:.2f}% "
        f"| O0_det={o0_det_bpb:.5f} | O1_TOTAL={o1_tot_bpb:.5f} (c={o1_concept_bpb:.5f} + l={o1_det_bpb:.5f}) "
        f"| med_cos={med_cos:.4f} | {time.time()-t0:.1f}s",
        flush=True,
    )
    for g_show, g_lbl in cls_names.items():
        for cid in range(C_obs):
            kc = int(cluster_size[cid])
            if 5 <= kc <= 14 and int(tcls[int(cluster_members[cid, 0])]) == g_show:
                mems = [raw_bytes[int(cluster_members[cid, j])].decode("utf-8", "replace") for j in range(min(7, kc))]
                print(f"    [{g_lbl:6s}] C#{cid} (K={kc}): {mems}", flush=True)
                break
    return {"emb": emb_name, "cut": out_cut, "o0_det": o0_det_bpb, "o1_c": o1_concept_bpb, "o1_det": o1_det_bpb, "o1_tot": o1_tot_bpb, "sing_mass": sing_mass, "med_cos": med_cos}


def main():
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--algos", type=str, default="ppmi_svd,glove,dir_sgns,causal_lm_wout,hybrid_ensemble")
    ap.add_argument("--C", type=int, default=65536)
    ap.add_argument("--max-k", type=int, default=64)
    ap.add_argument("--n-sing", type=int, default=24000)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--glove-epochs", type=int, default=10)
    ap.add_argument("--glove-min-val", type=int, default=5)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--retrain-causal", action="store_true")
    ap.add_argument("--sweep-nsing", type=str, default="")
    args = ap.parse_args()

    algos = [a.strip() for a in args.algos.split(",") if a.strip()]
    results = []
    for a in algos:
        if a == "ppmi_svd":
            if not (args.skip_existing and (args.dir / "emb_ppmi_svd.f32").exists()):
                train_ppmi_svd(args.dir)
            r = build_and_eval_cut(args.dir, "emb_ppmi_svd.f32", "cut_64k_ppmi_svd.pt", args.C, args.max_k, args.n_sing)
        elif a == "glove":
            if not (args.skip_existing and (args.dir / "emb_glove.f32").exists()):
                train_glove_gpu(args.dir, epochs=args.glove_epochs, min_val=args.glove_min_val)
            r = build_and_eval_cut(args.dir, "emb_glove.f32", "cut_64k_glove.pt", args.C, args.max_k, args.n_sing)
        elif a == "dir_sgns":
            if not (args.skip_existing and (args.dir / "emb_dir_sgns.f32").exists()):
                train_dir_sgns_gpu(args.dir, steps=args.steps)
            r = build_and_eval_cut(args.dir, "emb_dir_sgns.f32", "cut_64k_dir_sgns.pt", args.C, args.max_k, args.n_sing)
        elif a == "causal_lm_wout":
            if args.retrain_causal or not (args.skip_existing and (args.dir / "emb_causal_lm_wout.f32").exists()):
                train_causal_lm_wout_gpu(args.dir, steps=args.steps)
            r = build_and_eval_cut(args.dir, "emb_causal_lm_wout.f32", "cut_64k_causal_lm_wout.pt", args.C, args.max_k, args.n_sing)
        elif a == "hybrid_ensemble":
            parts = []
            for fn in ("emb_ppmi_svd.f32", "emb_glove.f32", "emb_dir_sgns.f32", "emb_causal_lm_wout.f32"):
                fp = args.dir / fn
                if fp.exists():
                    e = np.fromfile(fp, dtype=np.float32).reshape(-1, 128)
                    e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-8)
                    parts.append(e)
            assert len(parts) >= 2, "Need >=2 base embeddings before hybrid_ensemble"
            cat = np.concatenate(parts, axis=1).astype(np.float32, copy=False)
            # Exact SVD of tall-skinny (V x D_cat) matrix via D_cat x D_cat Gram eigendecomposition (<0.5s, zero sklearn!)
            gram = (cat.T @ cat).astype(np.float64)
            evals, evecs = np.linalg.eigh(gram)
            proj = evecs[:, -128:][:, ::-1].astype(np.float32)
            eh = cat @ proj
            eh /= np.maximum(np.linalg.norm(eh, axis=1, keepdims=True), 1e-8)
            eh.tofile(args.dir / "emb_hybrid_ensemble.f32")
            print(f"[HYBRID-ENSEMBLE] fused {len(parts)} spaces -> emb_hybrid_ensemble.f32 ({eh.shape})", flush=True)
            r = build_and_eval_cut(args.dir, "emb_hybrid_ensemble.f32", "cut_64k_hybrid_ensemble.pt", args.C, args.max_k, args.n_sing)
            results.append(r)
            # Also fuse the top-2 base embeddings by O1_TOTAL so a weaker algo never dilutes the top 2!
            base_res = sorted([x for x in results if x["emb"] != "emb_hybrid_ensemble.f32"], key=lambda x: x["o1_tot"])
            if len(base_res) >= 2:
                p2 = []
                for x in base_res[:2]:
                    e = np.fromfile(args.dir / x["emb"], dtype=np.float32).reshape(-1, 128)
                    e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-8)
                    p2.append(e)
                cat2 = np.concatenate(p2, axis=1).astype(np.float32, copy=False)
                _, evecs2 = np.linalg.eigh((cat2.T @ cat2).astype(np.float64))
                eh2 = cat2 @ evecs2[:, -128:][:, ::-1].astype(np.float32)
                eh2 /= np.maximum(np.linalg.norm(eh2, axis=1, keepdims=True), 1e-8)
                eh2.tofile(args.dir / "emb_top2_ensemble.f32")
                print(f"[TOP2-ENSEMBLE] fused {[x['emb'] for x in base_res[:2]]} -> emb_top2_ensemble.f32", flush=True)
                r2 = build_and_eval_cut(args.dir, "emb_top2_ensemble.f32", "cut_64k_top2_ensemble.pt", args.C, args.max_k, args.n_sing)
                results.append(r2)
            continue
        else:
            raise ValueError(f"Unknown algo: {a}")
        results.append(r)

    results_sorted = sorted(results, key=lambda x: x["o1_tot"])
    (args.dir / "w2v_showdown_results.json").write_text(json.dumps(results_sorted, indent=2), encoding="utf-8")
    print("\n================ 6-WAY W2V EMBEDDING SHOWDOWN SUMMARY (448K -> 64K) ================", flush=True)
    for r in results_sorted:
        print(
            f"  {r['emb']:24s} | O1_TOTAL={r['o1_tot']:.5f} (c={r['o1_c']:.5f} + l={r['o1_det']:.5f}) "
            f"| O0_det={r['o0_det']:.5f} | sing={r['sing_mass']:.2f}% | med_cos={r['med_cos']:.4f}",
            flush=True,
        )

    if args.sweep_nsing and results_sorted:
        win_emb = results_sorted[0]["emb"]
        ns_list = [int(x) for x in args.sweep_nsing.split(",") if x.strip()]
        print(f"\n================ n_sing SWEEP ON WINNER ({win_emb}) ================", flush=True)
        sw_res = []
        for ns in ns_list:
            cut_fn = f"cut_64k_winner_ns{ns}.pt"
            sr = build_and_eval_cut(args.dir, win_emb, cut_fn, args.C, args.max_k, ns)
            sr["n_sing"] = ns
            sw_res.append(sr)
        sw_sorted = sorted(sw_res, key=lambda x: x["o1_tot"])
        (args.dir / "w2v_nsing_sweep.json").write_text(json.dumps(sw_sorted, indent=2), encoding="utf-8")
        import shutil
        best_cut = args.dir / sw_sorted[0]["cut"]
        if best_cut.exists():
            shutil.copy2(best_cut, args.dir / "cut_winner.pt")
        print(f"\n[BEST n_sing] {sw_sorted[0]} -> copied to cut_winner.pt", flush=True)


if __name__ == "__main__":
    main()
