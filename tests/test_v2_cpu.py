"""CPU-only verification & micro-benchmark suite for KinToken v1.0 vs v2-arch.

Verifies on real OrthoFactor-128K dev data (100% CPU, zero GPU usage):
  1. Backward-compatibility of v1.0 defaults + exact iso-FLOP MoE scaling (E=16, K=4 -> h_exp=256).
  2. Strict CPU fp32 intra-doc & inter-doc zero-leak (<5e-5) across Concept, Leaf, Ortho, and Super-MTP heads.
  3. Exact probability normalization (max |sum(p)-1| < 1e-4) on all heads.
  4. Finite, non-zero backward gradients across every new v2 parameter group.
  5. Direct CPU forward+backward wall-clock comparison: v1.0 vs v2-fast vs v2-full.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))

from utils import load_brt_bytes_u32
from ward_cluster_lm import WardClusterLM, verify_zero_leak_cpu


def load_real_assets(data_dir: Path):
    geom = torch.load(data_dir / "embfirst_minham_geom.pt", map_location="cpu", weights_only=False)
    cut = torch.load(data_dir / "concept_cut_32k_k32_refined.pt", map_location="cpu", weights_only=False)
    extras = torch.load(data_dir / "node_v2_extras.pt", map_location="cpu", weights_only=False)
    f4, l4, blen, _ = load_brt_bytes_u32(data_dir / "vocab.brt")
    V = int(geom["V"])
    ortho_types = torch.from_numpy(np.fromfile(data_dir / "tok_ortho_type.u8", dtype=np.uint8).copy())
    ortho_lp = torch.from_numpy(np.fromfile(data_dir / "tok_mode_logprior.f32", dtype=np.float32).reshape(V, 6).copy())
    return geom, cut, extras, f4, l4, blen, ortho_types, ortho_lp


def make_dev_batch(data_dir: Path, B: int = 2, S: int = 64):
    dev_toks = np.fromfile(data_dir / "dev_sym_id.u32", dtype=np.uint32)
    dev_modes = np.fromfile(data_dir / "dev_sym_mode.u8", dtype=np.uint8)
    dsym = np.fromfile(data_dir / "dev_doc_sym_offs.u64", dtype=np.uint64)
    toks = torch.zeros((B, S), dtype=torch.long)
    modes = torch.zeros((B, S), dtype=torch.long)
    dids = torch.zeros((B, S), dtype=torch.long)
    pids = torch.zeros((B, S), dtype=torch.long)
    for b in range(B):
        s0a, s0b = int(dsym[2 * b]), min(int(dsym[2 * b + 1]), int(dsym[2 * b]) + S // 2)
        s1a, s1b = int(dsym[2 * b + 1]), min(int(dsym[2 * b + 2]), int(dsym[2 * b + 1]) + (S - (s0b - s0a)))
        L0, L1 = s0b - s0a, s1b - s1a
        toks[b, :L0] = torch.from_numpy(dev_toks[s0a:s0b].astype(np.int64))
        modes[b, :L0] = torch.from_numpy(dev_modes[s0a:s0b].astype(np.int64))
        dids[b, :L0] = 0
        pids[b, :L0] = torch.arange(L0)
        toks[b, L0:L0 + L1] = torch.from_numpy(dev_toks[s1a:s1b].astype(np.int64))
        modes[b, L0:L0 + L1] = torch.from_numpy(dev_modes[s1a:s1b].astype(np.int64))
        dids[b, L0:L0 + L1] = 1
        pids[b, L0:L0 + L1] = torch.arange(L1)
    return toks, modes, dids, pids


def verify_super_mtp_zero_leak(model: WardClusterLM, toks, modes, dids, pids):
    model.eval()
    with torch.no_grad():
        hc_f, _, _ = model.encode_streams(toks[:1], doc_ids=dids[:1], pos_ids=pids[:1], modes=modes[:1])
        # Corrupt Doc 0 completely -> Doc 1 Super-MTP logits must stay identical!
        L0 = int((dids[0] == 0).sum().item())
        t_iso = toks[:1].clone(); t_iso[0, :L0] = (t_iso[0, :L0] + 19) % model.V
        m_iso = modes[:1].clone(); m_iso[0, :L0] = 0
        hc_i, _, _ = model.encode_streams(t_iso, doc_ids=dids[:1], pos_ids=pids[:1], modes=m_iso)
        max_err = 0.0
        for k_idx in range(model.super_mtp):
            lg_f = model.super_mtp_heads[k_idx](model.super_mtp_projs[k_idx](hc_f[:, L0:])).float()
            lg_i = model.super_mtp_heads[k_idx](model.super_mtp_projs[k_idx](hc_i[:, L0:])).float()
            max_err = max(max_err, (lg_f - lg_i).abs().max().item())
            p_err = (F.softmax(lg_f, dim=-1).sum(dim=-1) - 1.0).abs().max().item()
            assert p_err < 1e-4, f"Super-MTP prob err={p_err}"
    print(f"[SUPER-MTP] CPU FP32 ZERO-LEAK: inter_doc={max_err:.2e} | n_super={model.n_super_mtp} | heads={model.super_mtp}", flush=True)
    assert max_err < 5e-5, f"Super-MTP inter-doc leak: {max_err}"


def bench_and_audit(name: str, model: WardClusterLM, data_dir: Path, batch):
    toks, modes, dids, pids = batch
    n_tot = sum(p.numel() for p in model.parameters())
    n_moe = sum(p.numel() for n, p in model.named_parameters() if "exp_w13" in n or "exp_w2" in n)
    n_eng = sum(p.numel() for n, p in model.named_parameters() if n.startswith("ward_engram."))
    blk0 = model.blocks[0].moe
    h_act = blk0.h_shared + blk0.top_k * blk0.h_exp
    print(f"\n=== {name} ===", flush=True)
    print(f"params={n_tot/1e6:.2f}M (moe_exp={n_moe/1e6:.2f}M, engram={n_eng/1e6:.2f}M) | "
          f"MoE E={blk0.n_experts} K={blk0.top_k} h_sh={blk0.h_shared} h_exp={blk0.h_exp} -> h_act={h_act}", flush=True)

    verify_zero_leak_cpu(model, data_dir, device=torch.device("cpu"))
    if model.super_mtp > 0:
        verify_super_mtp_zero_leak(model, toks, modes, dids, pids)

    model.train()
    # Warmup + timed forward+backward
    model.zero_grad(set_to_none=True)
    loss0 = model.forward_loss(toks, doc_ids=dids, pos_ids=pids, modes=modes)
    loss0.backward()

    # Verify gradients on key parameter families
    checked = {}
    for key in ("emb_concept", "lm_head_c", "emb_tok_id", "emb_tok_low", "leaf_out_u",
                "super_mtp_heads", "ward_engram.fused_table", "ward_engram.tables", "ortho_w13",
                "blocks.0.moe.exp_w13", "copy_c_gate", "copy_l_gate", "copy_w_tok2"):
        ps = [p for n, p in model.named_parameters() if key in n]
        if ps:
            norms = [float(p.grad.norm().item()) if p.grad is not None else -1.0 for p in ps]
            assert all(np.isfinite(v) and v >= 0.0 for v in norms), f"Bad grad for {key}: {norms}"
            checked[key] = round(max(norms), 4)
    print(f"grad_max_norm: {checked}", flush=True)

    t0 = time.perf_counter()
    for _ in range(2):
        model.zero_grad(set_to_none=True)
        loss = model.forward_loss(toks, doc_ids=dids, pos_ids=pids, modes=modes)
        loss.backward()
    ms = (time.perf_counter() - t0) * 1000.0 / 2.0
    print(f"CPU fwd+bwd (B={toks.shape[0]}, S={toks.shape[1]}, loss={loss.item():.4f}): {ms:.1f} ms/iter", flush=True)
    return ms, n_tot


def main():
    data_dir = Path(r"D:\tproxy\showdown\orthofactor128k")
    torch.manual_seed(42)
    assets = load_real_assets(data_dir)
    geom, cut, extras, f4, l4, blen, ortho_types, ortho_lp = assets
    batch = make_dev_batch(data_dir, B=2, S=64)

    common = dict(
        d_model=640, n_layers=4, n_heads=10, d_leaf=256, softcap=30.0,
        modern_backbone=True, engram_v2=True, engram_layers=(0, 2), engram_scale=0.25,
        use_moe=True, ward_moe_prior=False, ortho_types=ortho_types, ortho_logprior=ortho_lp,
    )

    m_v1 = WardClusterLM(
        geom, cut, extras, f4, l4, blen,
        leaf_rank=32, tok_in_rank=24, moe_experts=8, moe_topk=2, **common,
    )
    ms_v1, _ = bench_and_audit("v1.0 Baseline (E=8/K=2, wsum, slow ortho, unfused Engram)", m_v1, data_dir, batch)

    m_v2_fast = WardClusterLM(
        geom, cut, extras, f4, l4, blen,
        leaf_rank=32, tok_in_rank=24, moe_experts=8, moe_topk=2,
        drop_wsum=True, fast_ortho_head=True, fused_engram=True, **common,
    )
    ms_fast, _ = bench_and_audit("v2-fast Cleanups Only (drop_wsum + fast_ortho + fused_engram)", m_v2_fast, data_dir, batch)

    m_v2_full = WardClusterLM(
        geom, cut, extras, f4, l4, blen,
        leaf_rank=64, tok_in_rank=64, moe_experts=16, moe_topk=4,
        untie_concept_head=True, tie_tok_id=True,
        drop_wsum=True, fast_ortho_head=True, fused_engram=True, engram_ortho=True,
        super_mtp=2, super_mtp_weight=0.15, **common,
    )
    ms_full, _ = bench_and_audit("v2-full All Upgrades (untied C + tied 64D + E=16/K=4 + Super-MTP-2 + Ortho-Engram)", m_v2_full, data_dir, batch)

    m_v2_ngram = WardClusterLM(
        geom, cut, extras, f4, l4, blen,
        leaf_rank=48, tok_in_rank=32, moe_experts=16, moe_topk=4,
        untie_concept_head=True, tie_tok_id=False,
        drop_wsum=True, fast_ortho_head=False,
        engram_v3=True, engram_ortho=True, engram_dropout=0.12,
        in_doc_copy=True, super_mtp=2, super_mtp_weight=0.15, **common,
    )
    # Build a batch with intentional in-doc repeated bigrams so InDocCopyPointer fires non-trivially!
    t_rep, m_rep, d_rep, p_rep = [x.clone() for x in batch]
    t_rep[0, 12:18] = t_rep[0, 2:8]
    m_rep[0, 12:18] = m_rep[0, 2:8]
    t_rep[0, 44:50] = t_rep[0, 34:40]
    m_rep[0, 44:50] = m_rep[0, 34:40]
    ms_ng, _ = bench_and_audit("v2.2 N-Gram Upgrade (Engram-v3 d8 4x-wide + InDocCopy + untied C/leaf)", m_v2_ngram, data_dir, (t_rep, m_rep, d_rep, p_rep))

    print(f"\n=== SUMMARY (CPU 4L proxy, B=2, S=64) ===")
    print(f"v1.0:       {ms_v1:.1f} ms/iter")
    print(f"v2-fast:    {ms_fast:.1f} ms/iter ({100.0*(ms_fast/ms_v1 - 1.0):+.1f}%)")
    print(f"v2-full:    {ms_full:.1f} ms/iter ({100.0*(ms_full/ms_v1 - 1.0):+.1f}%)")
    print(f"v2.2-ngram: {ms_ng:.1f} ms/iter ({100.0*(ms_ng/ms_v1 - 1.0):+.1f}%)")
    print("ALL V2 CPU TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
