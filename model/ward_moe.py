"""Ward-MoE: Iso-FLOP Ward-Tree-Guided Mixture of Experts (Shared Expert + DeepSeek-V3 Bias Load Balancing).

Key architecture (exact iso-FLOP match to dense 2.75x FFN at d_model=640, h_ff=1792):
  - 1 always-active Shared SwiGLU Expert (h_shared = 768) for universal grammar/syntax
  - E = 8 Fine-Grained Routed SwiGLU Experts (h_exp = 512 each, top-2 active -> 768 + 2*512 = 1792 active!)
  - Mass-balanced top-E Ward Tree partition (leaf_to_branch[v] in [0..E-1]):
      * Strictly causal, doc-isolated EMA of the current passage's Ward-branch histogram: doc_ward_ema [B, S, E]
      * Immediate prev1 Ward-branch embedding: branch_emb(prev_branch)
      * Router logits: r_l(h) = W_r h + gamma_l * log(doc_ward_ema + 0.02) + beta_l * branch_emb(prev_branch)
      * DeepSeek-V3 auxiliary-loss-free bias balancing: dispatch uses (r_l + expert_bias), gate weights use unbiased r_l!
  - Setting `use_ward_prior=False` yields an exact blind-router MoE control (gamma=0, beta=0) for clean A/B!
"""
import heapq
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def build_ward_branch_map(geom: dict, extras: dict, n_experts: int = 8):
    """Split the root of the evolved Ward Tree into `n_experts` mass-balanced contiguous semantic branches."""
    V = int(geom["V"])
    N_INT = int(geom["N_INT"])
    lch = geom["lch"].numpy() if torch.is_tensor(geom["lch"]) else np.asarray(geom["lch"])
    rch = geom["rch"].numpy() if torch.is_tensor(geom["rch"]) else np.asarray(geom["rch"])

    # Compute exact subtree train counts
    order = [0]
    for u in order:
        lc, rc = int(lch[u]), int(rch[u])
        if lc < N_INT: order.append(lc)
        if rc < N_INT: order.append(rc)

    mass = np.zeros(N_INT + V, dtype=np.float64)
    if "leaf_train_cnt" in extras:
        mass[N_INT:] = extras["leaf_train_cnt"].float().numpy() + 0.5
    elif "node_train_cnt" in extras:
        # Derive leaf mass cleanly from node_train_cnt (or uniform fallback for leaves)
        nc = extras["node_train_cnt"].float().numpy()
        mass[:N_INT] = nc + 1.0
        for u in order:
            lc, rc = int(lch[u]), int(rch[u])
            if lc >= N_INT:
                mass[lc] = max(1.0, mass[u] - (mass[rc] if rc < N_INT else mass[u] * 0.5))
            if rc >= N_INT:
                mass[rc] = max(1.0, mass[u] - (mass[lc] if lc < N_INT else mass[u] * 0.5))
    else:
        mass[N_INT:] = 1.0

    for u in reversed(order):
        mass[u] = mass[int(lch[u])] + mass[int(rch[u])]

    # Greedily split highest-mass frontier node until we have exactly `n_experts` contiguous Ward subtrees!
    heap = [(-mass[0], 0)]
    frontier = {0}
    while len(frontier) < n_experts and heap:
        _, u = heapq.heappop(heap)
        if u >= N_INT:
            break
        frontier.remove(u)
        lc, rc = int(lch[u]), int(rch[u])
        frontier.add(lc); frontier.add(rc)
        if lc < N_INT: heapq.heappush(heap, (-mass[lc], lc))
        if rc < N_INT: heapq.heappush(heap, (-mass[rc], rc))

    b_nodes = sorted(frontier, key=lambda u: -mass[u])
    assert len(b_nodes) == n_experts
    l2b = np.full(V, -1, dtype=np.int64)
    shares = []
    tot_m = max(mass[0], 1e-9)
    for bi, u_root in enumerate(b_nodes):
        shares.append(round(100.0 * mass[u_root] / tot_m, 1))
        stk = [u_root]
        while stk:
            u = stk.pop()
            if u >= N_INT:
                l2b[u - N_INT] = bi
            else:
                stk.append(int(lch[u]))
                stk.append(int(rch[u]))
    assert (l2b >= 0).all()
    # BOS token maps to index n_experts (special uniform / zero-embedding slot)
    l2b_t = torch.cat([torch.from_numpy(l2b), torch.tensor([n_experts], dtype=torch.long)], dim=0)
    return l2b_t, shares


def compute_causal_ward_ema(
    prev1: torch.Tensor,
    leaf_to_branch: torch.Tensor,
    n_experts: int,
    doc_ids: torch.Tensor = None,
    decay: float = 0.90,
    soft_Q: torch.Tensor = None,
) -> tuple:
    """Strictly causal, doc-isolated EMA of the current document's Ward-branch / soft-prototype histogram [B, S, E].

    Returns:
      - ward_ema: [B, S, E] probability distribution over E experts (uniform 1/E at doc start / BOS)
      - prev_b:   [B, S] integer branch/prototype of prev1 in [0..E] (E = BOS)
    Zero cross-doc or future-token leakage (0.00e+00)!
    """
    B, S = prev1.shape
    dev = prev1.device
    prev_b = leaf_to_branch[prev1]  # [B, S] in [0..E], where E == BOS
    is_valid = (prev_b < n_experts)  # False at doc start (BOS)
    if soft_Q is not None:
        tok_dist = soft_Q[prev1].float() * is_valid.unsqueeze(-1).float()
    else:
        tok_dist = F.one_hot(prev_b.clamp(max=n_experts - 1), num_classes=n_experts).float() * is_valid.unsqueeze(-1).float()

    idx = torch.arange(S, device=dev)
    dist = idx[:, None] - idx[None, :]  # [S, S], >= 0 on lower triangle
    causal = (dist >= 0)
    w_mat = torch.where(causal, decay ** dist.clamp(min=0).float(), torch.zeros((), device=dev))  # [S, S]
    if doc_ids is None:
        W = w_mat.unsqueeze(0).expand(B, S, S)
    else:
        same_doc = (doc_ids[:, :, None] == doc_ids[:, None, :])
        W = torch.where(same_doc, w_mat.unsqueeze(0), torch.zeros((), device=dev))

    # Weighted sum of past token distributions + small uniform prior (0.5 / E) so t=0 (BOS) is cleanly uniform!
    hist = torch.bmm(W, tok_dist) + (0.5 / float(n_experts))  # [B, S, E]
    ward_ema = hist / hist.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    return ward_ema, prev_b


class WardMoEFFN(nn.Module):
    """Iso-FLOP Shared + E-Expert Top-K SwiGLU MoE with Ward-Tree Prior & DeepSeek-V3 Bias Load Balancing."""

    def __init__(
        self,
        d_model: int,
        n_experts: int = 8,
        top_k: int = 2,
        h_shared: int = 768,
        h_exp: int = 512,
        use_ward_prior: bool = True,
        bias_lr: float = 0.002,
        use_grouped_mm: bool = False,
        mode_dim: int = 0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_experts = n_experts
        self.top_k = top_k
        self.h_shared = h_shared
        self.h_exp = h_exp
        self.use_ward_prior = use_ward_prior
        self.bias_lr = bias_lr
        self.use_grouped_mm = bool(use_grouped_mm)
        self.mode_dim = int(mode_dim)

        # 1. Always-active Shared Expert (universal syntax/grammar)
        self.sh_w13 = nn.Linear(d_model, 2 * h_shared, bias=False)
        self.sh_w2 = nn.Linear(h_shared, d_model, bias=False)

        # 2. Stacked E Routed SwiGLU Experts (3D params -> Muon orthogonalizes every 2D expert slice!)
        self.exp_w13 = nn.Parameter(torch.empty(n_experts, 2 * h_exp, d_model))
        self.exp_w2 = nn.Parameter(torch.empty(n_experts, d_model, h_exp))
        nn.init.normal_(self.exp_w13, std=0.02)
        nn.init.normal_(self.exp_w2, std=0.02 / math.sqrt(2.0 * 12.0))

        # 3. Router + Optional Ward-Tree Causal EMA & Branch Prior + Optional CausalModeDetector Prior!
        self.router = nn.Linear(d_model, n_experts, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)
        if self.mode_dim > 0:
            self.mode_router = nn.Linear(self.mode_dim, n_experts, bias=False)
            nn.init.normal_(self.mode_router.weight, std=0.05)
        else:
            self.mode_router = None
        if use_ward_prior:
            self.ward_ema_gamma = nn.Parameter(torch.tensor(0.50))
            self.ward_prev_beta = nn.Parameter(torch.tensor(0.25))
            self.ward_branch_emb = nn.Embedding(n_experts + 1, n_experts)
            with torch.no_grad():
                self.ward_branch_emb.weight.zero_()
                # Initialize diagonal identity for branches 0..E-1 (BOS row E stays 0!)
                for bi in range(n_experts):
                    self.ward_branch_emb.weight[bi, bi] = 1.0
        else:
            self.ward_ema_gamma = None
            self.ward_prev_beta = None
            self.ward_branch_emb = None

        # DeepSeek-V3 auxiliary-loss-free load balancing bias + load stats
        self.register_buffer("expert_bias", torch.zeros(n_experts, dtype=torch.float32))
        self.register_buffer("last_load", torch.full((n_experts,), 1.0 / n_experts, dtype=torch.float32))

    def forward(self, h: torch.Tensor, ward_ema: torch.Tensor = None, prev_b: torch.Tensor = None,
                mode_probs: torch.Tensor = None) -> torch.Tensor:
        # h: [B, S, D] (already RMSNorm'd + Canon'd!)
        dt = h.dtype
        B, S, D = h.shape

        # Shared expert output
        u_sh, g_sh = self.sh_w13(h).chunk(2, dim=-1)
        out_sh = self.sh_w2(F.silu(u_sh) * g_sh)

        # Router logits (in fp32 for crisp top-k & softmax)
        r_logits = self.router(h).float()  # [B, S, E]
        if self.mode_router is not None and mode_probs is not None:
            r_logits = r_logits + self.mode_router(mode_probs.to(self.mode_router.weight.dtype)).float()
        if self.use_ward_prior and ward_ema is not None:
            r_logits = r_logits + self.ward_ema_gamma.float() * torch.log(ward_ema.float() + 0.02)
            if prev_b is not None:
                r_logits = r_logits + self.ward_prev_beta.float() * self.ward_branch_emb(prev_b).float()

        # DeepSeek-V3 bias-balanced top-K selection (unbiased weights!)
        disp_logits = r_logits + self.expert_bias.view(1, 1, -1)
        top_idx = disp_logits.topk(self.top_k, dim=-1).indices  # [B, S, K]
        top_raw = r_logits.gather(-1, top_idx)                 # [B, S, K] unbiased!
        top_w = F.softmax(top_raw, dim=-1).to(dt)              # [B, S, K]

        flat_idx = top_idx.reshape(-1)               # [N*K]
        counts = torch.bincount(flat_idx, minlength=self.n_experts)

        # Update DeepSeek-V3 load-balancing bias (skip during checkpointed recomputation when _freeze_bias=True!)
        if self.training and not getattr(self, "_freeze_bias", False):
            with torch.no_grad():
                c_f = counts.float()
                load = c_f / c_f.sum().clamp(min=1.0)
                self.last_load.copy_(load)
                target = 1.0 / float(self.n_experts)
                self.expert_bias.add_(self.bias_lr * torch.sign(target - load))
                self.expert_bias.sub_(self.expert_bias.mean())
                self.expert_bias.clamp_(-3.0, 3.0)

        # Fast sort-based per-expert GEMM dispatch:
        h_flat = h.reshape(-1, D)                    # [N, D]
        flat_w = top_w.reshape(-1)                   # [N*K]
        perm = torch.argsort(flat_idx)               # [N*K]
        tok_order = torch.div(perm, self.top_k, rounding_mode="floor")
        x_sorted = h_flat[tok_order]                 # [N*K, D]
        w_sorted = flat_w[perm].unsqueeze(-1)        # [N*K, 1]

        w13 = self.exp_w13.to(dt)
        w2 = self.exp_w2.to(dt)
        if self.use_grouped_mm and x_sorted.is_cuda and dt == torch.bfloat16 and hasattr(torch, "_grouped_mm"):
            # Zero GPU-CPU sync, torch.compile-friendly single grouped GEMM across all E experts!
            offs = counts.cumsum(0, dtype=torch.int32)
            ug = torch._grouped_mm(x_sorted, w13.transpose(-2, -1), offs=offs)
            u_e, g_e = ug.chunk(2, dim=-1)
            y_e = torch._grouped_mm(F.silu(u_e) * g_e, w2.transpose(-2, -1), offs=offs)
            y_sorted = y_e * w_sorted
        else:
            y_sorted = torch.empty_like(x_sorted)
            off = 0
            for ei, c_i in enumerate(counts.tolist()):
                if c_i == 0:
                    continue
                x_e = x_sorted[off:off + c_i]
                u_e, g_e = F.linear(x_e, w13[ei]).chunk(2, dim=-1)
                y_e = F.linear(F.silu(u_e) * g_e, w2[ei])
                y_sorted[off:off + c_i] = y_e * w_sorted[off:off + c_i]
                off += c_i

        out_moe = torch.zeros_like(h_flat)
        out_moe.index_add_(0, tok_order, y_sorted.to(out_moe.dtype))

        return out_sh + out_moe.view(B, S, D)
