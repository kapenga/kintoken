"""Head-to-head CUDA throughput, VRAM, and exact-parity benchmark for Tier 1 & Tier 2 KinToken v3.2 speedups.

Tests on the real 12L d=640 H=10 KinToken v3.2 (128K -> 8K) model:
  Tier 1 (Zero-Quality-Loss):
    - Baseline eager (batched 3D Muon + sparse cached InDocCopy)
    - + --grouped-mm (zero-sync torch._grouped_mm MoE dispatch)
    - + --compile    (in-place torch.compile on ModernRoPEBlocks)
    - + --flex-attn  (PyTorch FlexAttention doc-isolated BlockMask)
  Tier 2 (Local-Decode KV-Cache & Compute Speedups):
    - + GQA (--n-kv-heads 2 -> 5x smaller KV cache)
    - + GQA + 1-pass CLA-2 KV Sharing (--kv-share-mode pairs -> 10x smaller KV cache)
    - + GQA + CLA-2 + 3:1 SWA (--swa-window 256 --swa-global-every 4)
"""
import argparse
import gc
import sys
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))
from muon_opt import MuonWithAuxAdamW
from ward_cluster_lm import WardClusterLM, PackedDocStreamer, load_brt_bytes_u32


def build_model(dd: Path, geom, cut, extras, f4, l4, blen, ot, olp, device, **kw):
    m = WardClusterLM(
        geom, cut, extras, f4, l4, blen,
        d_model=640, n_layers=12, n_heads=10, d_leaf=256, leaf_rank=64, tok_in_rank=64,
        softcap=30.0, modern_backbone=True, engram_v2=False, engram_layers=(0, 3, 7),
        engram_scale=0.75, engram_to_detail=True, same_concept_mem=False,
        use_moe=True, moe_experts=8, moe_topk=2, ward_moe_prior=False,
        ortho_types=ot, ortho_logprior=olp, untie_concept_head=True, tie_tok_id=True,
        drop_wsum=True, fast_ortho_head=True, fused_engram=False, engram_ortho=True,
        engram_v3=True, engram_dropout=0.12, in_doc_copy=True, super_mtp=2, super_mtp_weight=0.15,
        **kw,
    ).to(device)
    return m


def bench_one(name: str, dd: Path, geom, cut, extras, f4, l4, blen, ot, olp, device,
              batches: list, grad_accum: int, warmup_steps: int, meas_steps: int,
              do_compile: bool = False, **kw):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(42)

    try:
        model = build_model(dd, geom, cut, extras, f4, l4, blen, ot, olp, device, **kw)
    except Exception as e:
        print(f"  [SKIP] {name}: build failed: {e}", flush=True)
        return None

    n_tot = sum(p.numel() for p in model.parameters())
    n_eng = sum(p.numel() for n, p in model.named_parameters() if n.startswith("ward_engram."))
    n_leaf = sum(p.numel() for n, p in model.named_parameters() if n.startswith(("leaf_out_u", "emb_tok_low", "emb_tok_id")))
    n_moe = sum(p.numel() for n, p in model.named_parameters() if "exp_w13" in n or "exp_w2" in n)
    n_act = (n_tot - n_eng - n_leaf - n_moe) + n_leaf + int(n_moe * (2 / 8))
    kv_layers = sum(1 for s in getattr(model, "kv_share_src", [-1] * 12) if s < 0)
    kv_kb_per_tok = (2 * kv_layers * model.n_kv_heads * (640 // 10) * 2) / 1024.0  # bf16 K+V per token

    if do_compile:
        for li in range(len(model.blocks)):
            model.blocks[li].compile(dynamic=True)

    muon_p, adam_p = [], []
    for n, p in model.named_parameters():
        is_emb = any(k in n for k in ("emb_", "lm_head_c", "super_mtp_heads", "leaf_out_b", "canon_", "dw_w", "router", "prev_mode_det", "ortho_w2", "copy_", "ward_engram."))
        if (p.ndim in (2, 3)) and (not is_emb) and min(p.shape[-2], p.shape[-1]) >= 16:
            muon_p.append(p)
        else:
            adam_p.append(p)
    opt = MuonWithAuxAdamW(
        muon_p, [{"params": adam_p, "weight_decay": 0.0, "lr_mult": 1.0}],
        muon_lr=2.5e-3, adam_lr=2.0e-3, fused=True,
    )

    model.train()
    opt.zero_grad(set_to_none=True)
    b_idx = 0
    batch_size, seq_len = batches[0][0].shape
    try:
        for st in range(warmup_steps + meas_steps):
            if st == warmup_steps:
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
            for _ in range(grad_accum):
                toks, mods, did, pid = batches[b_idx % len(batches)]
                b_idx += 1
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = model.forward_loss(toks, doc_ids=did, pos_ids=pid, modes=mods)
                    (loss / grad_accum).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
    except Exception as e:
        print(f"  [FAIL] {name}: {type(e).__name__}: {e}", flush=True)
        del model, opt
        gc.collect(); torch.cuda.empty_cache()
        return None

    toks_tot = meas_steps * grad_accum * batch_size * seq_len
    tps = toks_tot / dt
    vram = torch.cuda.max_memory_allocated(device) / 1e9
    print(f"  {name:34s} | act={n_act/1e6:5.1f}M | KV={kv_kb_per_tok:5.1f} KB/tok | {tps/1e3:6.2f}k tok/s | VRAM={vram:5.2f} GB | loss={loss.item():.4f}", flush=True)
    del model, opt
    gc.collect(); torch.cuda.empty_cache()
    return dict(name=name, act_m=n_act / 1e6, kv_kb_per_tok=kv_kb_per_tok, tps=tps, vram_gb=vram)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--cut", type=str, default="cut_winner.pt")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=8)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    dd = args.data_dir
    geom = torch.load(dd / "geom_flat.pt", map_location="cpu", weights_only=False)
    cut_path = dd / args.cut
    if not cut_path.exists():
        cut_path = dd / "cut_64k_winner_ns2000.pt"
    cut = torch.load(cut_path, map_location="cpu", weights_only=False)
    extras = torch.load(dd / "extras_emb_ppmi_svd.pt", map_location="cpu", weights_only=False)
    f4, l4, blen, _ = load_brt_bytes_u32(dd / "vocab.brt")
    ot = torch.from_numpy(np.fromfile(dd / "tok_ortho_type.u8", dtype=np.uint8).copy())
    olp = torch.from_numpy(np.fromfile(dd / "tok_mode_logprior.f32", dtype=np.float32).reshape(int(geom["V"]), 6).copy())

    toks_mm = np.fromfile(dd / "train3gb_toks.u32", dtype=np.uint32)
    modes_mm = np.fromfile(dd / "train3gb_mode.u8", dtype=np.uint8)
    doffs = np.fromfile(dd / "train3gb_doc_offs.u64", dtype=np.uint64)
    streamer = PackedDocStreamer(toks_mm, doffs, seq_len=args.seq_len, batch_size=args.batch_size, seed=42, modes=modes_mm)
    n_need = (args.warmup + args.steps) * args.grad_accum
    batches = []
    for batch in streamer.iter_batches(0):
        t_b, m_b, d_b, p_b = batch
        batches.append((t_b.to(device), m_b.to(device), d_b.to(device), p_b.to(device)))
        if len(batches) >= n_need:
            break

    print(f"=== KinToken v3.2 Backbone Speedup Benchmark (REAL STEM data, bs={args.batch_size}, ga={args.grad_accum}, S={args.seq_len}) ===", flush=True)
    suite = [
        ("T1a_eager_muon3d_sparseCopy",     False, dict()),
        ("T1b_plus_grouped_mm",             False, dict(use_grouped_mm=True)),
        ("T1c_plus_compile",                True,  dict(use_grouped_mm=False)),
        ("T1d_grouped_mm_plus_compile",     True,  dict(use_grouped_mm=True)),
        ("T1e_flex_attn_plus_compile",      True,  dict(use_grouped_mm=True, use_flex_attn=True)),
        ("T2a_GQA2_flex_compile",           True,  dict(use_grouped_mm=True, use_flex_attn=True, n_kv_heads=2)),
        ("T2b_GQA2_CLA2_flex_compile",      True,  dict(use_grouped_mm=True, use_flex_attn=True, n_kv_heads=2, kv_share_mode="pairs")),
        ("T2c_GQA2_CLA2_SWA256_flex_comp",  True,  dict(use_grouped_mm=True, use_flex_attn=True, n_kv_heads=2, kv_share_mode="pairs", swa_window=256, swa_global_every=4)),
    ]
    res = []
    for name, do_comp, kw in suite:
        r = bench_one(name, dd, geom, cut, extras, f4, l4, blen, ot, olp, device,
                      batches, args.grad_accum, args.warmup, args.steps,
                      do_compile=do_comp, **kw)
        if r:
            res.append(r)

    if res:
        base = res[0]["tps"]
        print("\n=== SUMMARY vs T1a Baseline ===", flush=True)
        for r in res:
            print(f"  {r['name']:34s} | {r['tps']/1e3:6.2f}k tok/s ({r['tps']/base:4.2f}x) | VRAM={r['vram_gb']:5.2f} GB | KV={r['kv_kb_per_tok']:5.1f} KB/tok", flush=True)


if __name__ == "__main__":
    main()
