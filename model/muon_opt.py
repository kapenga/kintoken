"""Moonshot-style Muon Optimizer (Newton-Schulz Orthogonalized Momentum + Aspect-Ratio RMS Scaling).

Reference: Keller Jordan (2024) & Moonshot AI "Muon is Scalable for LLM Training" (Moonlight, 2025).
Applies 5-step quintic Newton-Schulz orthogonalization in bfloat16 to 2D hidden weight matrices with
Moonshot's aspect-ratio RMS scaling `0.2 * sqrt(max(A, B))` so the same LR scale as AdamW works
out-of-the-box, while handling embeddings / 1D norms / biases / sparse hash tables via fused AdamW!
"""
import math
import torch


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step quintic Newton-Schulz iteration computing the nearest semi-orthogonal matrix to G (2D or batched 3D)."""
    assert G.ndim in (2, 3)
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    if X.ndim == 2:
        transposed = False
        if X.shape[0] > X.shape[1]:
            X = X.T
            transposed = True
        X = X / (X.norm() + 1e-7)
        for _ in range(steps):
            A = X @ X.T
            B = b * A + c * (A @ A)
            X = a * X + B @ X
        if transposed:
            X = X.T
        return X

    # Batched 3D [E, M, N]: collapses E sequential expert loops into 1 batched Tensor-Core bmm sequence!
    transposed = False
    if X.shape[1] > X.shape[2]:
        X = X.transpose(1, 2).contiguous()
        transposed = True
    norms = X.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-7
    X = X / norms
    for _ in range(steps):
        A = torch.bmm(X, X.transpose(1, 2))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    if transposed:
        X = X.transpose(1, 2).contiguous()
    return X


class MuonWithAuxAdamW:
    """Drop-in hybrid optimizer:
      - Muon on 2D hidden matrices (Transformer qkv/wo/w13/w2, MLP projections, Engram W_k/W_v)
      - Fused AdamW on embeddings, LM head, 1D norms/biases, Conv1d weights, and sparse Engram tables.
    Exposes `.param_groups`, `.zero_grad()`, `.step()` cleanly like a standard PyTorch optimizer!
    """

    def __init__(
        self,
        muon_params: list,
        adam_param_groups: list,
        muon_lr: float = 2.0e-3,
        muon_momentum: float = 0.95,
        muon_wd: float = 0.10,
        muon_ns_steps: int = 5,
        muon_nesterov: bool = True,
        adam_lr: float = 2.0e-3,
        adam_betas: tuple = (0.9, 0.99),
        fused: bool = True,
    ):
        self.muon_params = list(muon_params)
        self.muon_momentum = muon_momentum
        self.muon_ns_steps = muon_ns_steps
        self.muon_nesterov = muon_nesterov
        self.muon_state = {}

        # Unified param_groups list so external cosine LR scheduler updates BOTH Muon & AdamW!
        self.muon_group = {
            "params": self.muon_params,
            "lr": muon_lr,
            "weight_decay": muon_wd,
            "lr_mult": 1.0,
            "is_muon": True,
        }
        self.adam_opt = torch.optim.AdamW(
            adam_param_groups, lr=adam_lr, betas=adam_betas, eps=1e-8, fused=fused
        )
        self.param_groups = [self.muon_group] + list(self.adam_opt.param_groups)

    def zero_grad(self, set_to_none: bool = True):
        for p in self.muon_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()
        self.adam_opt.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self):
        lr = float(self.muon_group["lr"])
        wd = float(self.muon_group["weight_decay"])
        beta = self.muon_momentum
        for p in self.muon_params:
            g = p.grad
            if g is None:
                continue
            st = self.muon_state.get(p)
            if st is None:
                buf = torch.zeros_like(g)
                self.muon_state[p] = buf
            else:
                buf = st
            buf.mul_(beta).add_(g)
            u = g.add(buf, alpha=beta) if self.muon_nesterov else buf
            if p.ndim == 2:
                orth = zeropower_via_newtonschulz5(u, steps=self.muon_ns_steps)
                rms_scale = 0.2 * math.sqrt(float(max(p.shape[0], p.shape[1])))
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth.to(p.dtype), alpha=-lr * rms_scale)
            elif p.ndim == 3:
                # Stacked MoE expert weights [E, Out, In]: batched 3D Tensor-Core Newton-Schulz!
                rms_scale = 0.2 * math.sqrt(float(max(p.shape[1], p.shape[2])))
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                orth = zeropower_via_newtonschulz5(u, steps=self.muon_ns_steps)
                p.add_(orth.to(p.dtype), alpha=-lr * rms_scale)

        self.adam_opt.step()
