"""Exact Per-Document & Per-Token-Class BPB Residual Autopsy:
Compares KinToken v3.1 (128K->8K) best.pt vs In-Domain 32K BPE best.pt on code, reasoning & english!
"""
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/wybren/tproxy/kintoken_v2")
from ward_cluster_lm import WardClusterLM
from utils import load_brt_bytes_u32

DOMS = ["math", "arxiv", "code", "reasoning", "english"]


def load_ckpt_model(ckpt_path: Path, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = ck["args"]
    data_dir = Path(a["data_dir"])
    geom = torch.load(data_dir / a["geom"], map_location="cpu", weights_only=False)
    cut = torch.load(data_dir / a["cut"], map_location="cpu", weights_only=False)
    extras = torch.load(data_dir / a["extras"], map_location="cpu", weights_only=False)
    f4, l4, blen, raw_b = load_brt_bytes_u32(data_dir / a["brt"])
    soft_proto = torch.load(data_dir / a["moe_soft_proto"], map_location="cpu", weights_only=False) if a.get("moe_soft_proto") else None
    e_layers = tuple(int(x) for x in str(a.get("engram_layers", "0,3,7")).split(",") if x.strip())
    if a.get("ortho_factor"):
        V_tmp = int(geom["V"])
        ortho_t = torch.from_numpy(np.fromfile(data_dir / "tok_ortho_type.u8", dtype=np.uint8).copy())
        ortho_lp = torch.from_numpy(np.fromfile(data_dir / "tok_mode_logprior.f32", dtype=np.float32).reshape(V_tmp, 6).copy())
    else:
        ortho_t = None; ortho_lp = None

    model = WardClusterLM(
        geom, cut, extras, f4, l4, blen,
        d_model=a["d_model"], n_layers=a["n_layers"], n_heads=a["n_heads"],
        d_leaf=a["d_leaf"], leaf_rank=a["leaf_rank"], tok_in_rank=a["tok_in_rank"],
        softcap=a.get("softcap", 30.0),
        modern_backbone=a.get("modern_backbone", False),
        engram_v2=a.get("engram_v2", False),
        engram_layers=e_layers,
        engram_scale=a.get("engram_scale", 1.0),
        engram_to_detail=(not a.get("no_engram_detail", False)),
        same_concept_mem=a.get("same_concept_mem", False),
        use_moe=a.get("use_moe", False),
        moe_experts=a.get("moe_experts", 8),
        moe_topk=a.get("moe_topk", 2),
        ward_moe_prior=(not a.get("no_ward_moe_prior", False)),
        moe_soft_proto=soft_proto,
        ortho_types=ortho_t, ortho_logprior=ortho_lp,
        untie_concept_head=a.get("untie_concept_head", False),
        tie_tok_id=a.get("tie_tok_id", False),
        drop_wsum=a.get("drop_wsum", False),
        fast_ortho_head=a.get("fast_ortho_head", False),
        fused_engram=a.get("fused_engram", False),
        engram_ortho=a.get("engram_ortho", False),
        engram_v3=a.get("engram_v3", False),
        engram_dropout=0.0,
        in_doc_copy=a.get("in_doc_copy", False),
        super_mtp=a.get("super_mtp", 0),
        super_mtp_weight=a.get("super_mtp_weight", 0.15),
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, data_dir, raw_b


@torch.no_grad()
def eval_per_doc_and_tokens(model: WardClusterLM, data_dir: Path, device, target_doms=(2, 3, 4)):
    sym_id = np.fromfile(data_dir / "dev_sym_id.u32", dtype=np.uint32)
    sym_mode = np.fromfile(data_dir / "dev_sym_mode.u8", dtype=np.uint8) if model.use_ortho else None
    sb = np.fromfile(data_dir / "dev_sym_bytes.u8", dtype=np.uint8)
    dsym = np.fromfile(data_dir / "dev_doc_sym_offs.u64", dtype=np.uint64)
    dlang = np.fromfile(data_dir / "dev_doc_lang.u8", dtype=np.uint8)

    inv_ln2 = 1.0 / math.log(2.0)
    W_leaf_all = model.materialize_all_leaf_keys(chunk=131072)

    n_docs = len(dsym) - 1
    doc_bits = np.zeros(n_docs, dtype=np.float64)
    doc_cbits = np.zeros(n_docs, dtype=np.float64)
    doc_dbits = np.zeros(n_docs, dtype=np.float64)
    doc_mbits = np.zeros(n_docs, dtype=np.float64)
    doc_bytes = np.zeros(n_docs, dtype=np.int64)

    # Also accumulate per-token bits on code (2) and reasoning (3)
    tok_bits_dom = {k: defaultdict(float) for k in target_doms}
    tok_cnt_dom = {k: Counter() for k in target_doms}

    chunks = []
    for di in range(n_docs):
        lg = int(dlang[di])
        if lg not in target_doms:
            continue
        s0, s1 = int(dsym[di]), int(dsym[di + 1])
        doc_bytes[di] = int(sb[s0:s1].astype(np.int64).sum())
        p = s0
        while p < s1:
            e = min(s1, p + 1024)
            chunks.append((di, p, e, lg))
            p = e

    BATCH = 16
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i:i + BATCH]
        B = len(batch); S = max(e - s for _, s, e, _ in batch)
        toks_t = torch.full((B, S), model.bos_id, device=device, dtype=torch.long)
        modes_t = torch.full((B, S), 6, device=device, dtype=torch.long) if sym_mode is not None else None
        for bi, (_, s0, s1, _) in enumerate(batch):
            toks_t[bi, :s1 - s0] = torch.from_numpy(sym_id[s0:s1].astype(np.int64))
            if modes_t is not None:
                modes_t[bi, :s1 - s0] = torch.from_numpy(sym_mode[s0:s1].astype(np.int64))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            h_core, prev_det, e_ngram = model.encode_streams(toks_t, modes=modes_t)

        for bi, (di, s0, s1, lg) in enumerate(batch):
            L = s1 - s0
            t_seq = toks_t[bi:bi + 1, :L]
            m_seq = modes_t[bi:bi + 1, :L] if modes_t is not None else None
            c_seq = model.leaf_to_concept[t_seq[0]]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                lc = model.compute_concept_logits(h_core[bi:bi + 1, :L], toks=t_seq)[0]
                en_sub = e_ngram[bi:bi + 1, :L] if e_ngram is not None else None
                loss_d, ld_logits = model.compute_cluster_leaf_loss(
                    h_core[bi:bi + 1, :L], prev_det[bi:bi + 1, :L], en_sub, t_seq, W_leaf_all=W_leaf_all
                )
                loss_m, lm_logits = model.compute_ortho_loss(
                    h_core[bi:bi + 1, :L], prev_det[bi:bi + 1, :L], t_seq, m_seq, W_leaf_all=W_leaf_all
                )
            ce_c = (F.cross_entropy(lc, c_seq, reduction="none") * inv_ln2).float().cpu().numpy()
            bc = float(ce_c.sum())
            bd = float(loss_d.item()) * inv_ln2
            bm = float(loss_m.item()) * inv_ln2
            doc_cbits[di] += bc; doc_dbits[di] += bd; doc_mbits[di] += bm
            doc_bits[di] += (bc + bd + bm)

            # Attribute per-token concept + leaf + ortho bits (exact 100% decomposition!)
            t_np = sym_id[s0:s1]
            leaf_b = np.zeros(L, dtype=np.float64)
            if ld_logits is not None and ld_logits.numel() > 0:
                is_mul = (model.cluster_size[c_seq] > 1).cpu().numpy()
                slots = model.leaf_slot[t_seq[0]][torch.from_numpy(is_mul).to(device)]
                ce_d = (F.cross_entropy(ld_logits.float(), slots, reduction="none") * inv_ln2).cpu().numpy()
                leaf_b[is_mul] = ce_d
            ortho_b = np.zeros(L, dtype=np.float64)
            if lm_logits is not None and lm_logits.numel() > 0:
                is_act = (model.ortho_types[t_seq[0]] > 0).cpu().numpy()
                msel = m_seq[0][torch.from_numpy(is_act).to(device)]
                ce_m = (F.cross_entropy(lm_logits.float(), msel, reduction="none") * inv_ln2).cpu().numpy()
                ortho_b[is_act] = ce_m
            tot_tb = ce_c + leaf_b + ortho_b
            tb_d = tok_bits_dom[lg]; tc_d = tok_cnt_dom[lg]
            for tid, bval in zip(t_np.tolist(), tot_tb.tolist()):
                tb_d[tid] += bval
                tc_d[tid] += 1

    return doc_bits, doc_cbits, doc_dbits, doc_mbits, doc_bytes, dlang, dsym, sym_id, tok_bits_dom, tok_cnt_dom


def main():
    t0 = time.time()
    device = torch.device("cuda")
    m_kt, d_kt, raw_kt = load_ckpt_model(Path("/home/wybren/tproxy/runs/kintoken_sci_v31_128k_8k_1gb/best.pt"), device)
    kt_b, kt_c, kt_d, kt_m, kt_by, dlang, kt_do, kt_id, kt_tb, kt_tc = eval_per_doc_and_tokens(m_kt, d_kt, device)
    del m_kt; torch.cuda.empty_cache()

    m_bp, d_bp, raw_bp = load_ckpt_model(Path("/home/wybren/tproxy/runs/sci_bpe32k_v22_1gb/best.pt"), device)
    bp_b, _, _, _, bp_by, _, bp_do, bp_id, bp_tb, bp_tc = eval_per_doc_and_tokens(m_bp, d_bp, device)
    del m_bp; torch.cuda.empty_cache()

    print(f"[AUTOPSY DONE in {time.time()-t0:.1f}s]\n")
    for k in (2, 3, 4):
        idx = np.where(dlang == k)[0]
        tot_by = kt_by[idx].sum()
        kt_bpb = kt_b[idx].sum() / tot_by
        bp_bpb = bp_b[idx].sum() / tot_by
        print(f"================ {DOMS[k].upper()} (docs={len(idx)}, bytes={tot_by:,}) ================")
        print(f"  KinToken v3.1 (8K)={kt_bpb:.5f} [c={kt_c[idx].sum()/tot_by:.5f} + l={kt_d[idx].sum()/tot_by:.5f} + o={kt_m[idx].sum()/tot_by:.5f}] vs BPE-32K={bp_bpb:.5f} | DELTA={kt_bpb-bp_bpb:+.5f}")

        # Per-doc delta distribution!
        deltas = (kt_b[idx] - bp_b[idx]) / np.maximum(kt_by[idx], 1)
        bit_deltas = kt_b[idx] - bp_b[idx]  # raw extra bits per doc!
        print(f"  Doc delta quantiles (KT-BPE): p10={np.percentile(deltas,10):+.4f} p25={np.percentile(deltas,25):+.4f} med={np.median(deltas):+.4f} p75={np.percentile(deltas,75):+.4f} p90={np.percentile(deltas,90):+.4f} | KT wins {100*(deltas<0).mean():.1f}% of docs")

        # Top 6 worst-extra-bits documents in this domain!
        worst = np.argsort(-bit_deltas)[:6]
        print(f"  TOP-6 WORST DOCS (extra bits KT - BPE):")
        for wi in worst:
            di = int(idx[wi])
            s0, s1 = int(kt_do[di]), int(kt_do[di + 1])
            b0, b1 = int(bp_do[di]), int(bp_do[di + 1])
            sample_kt = [raw_kt[int(t)].decode("utf-8", "replace") for t in kt_id[s0:min(s1, s0 + 28)]]
            print(f"    doc#{di:4d} ({kt_by[di]:4d}B): KT={kt_b[di]/kt_by[di]:.4f} ({s1-s0}tok) vs BPE={bp_b[di]/bp_by[di]:.4f} ({b1-b0}tok) | extra={bit_deltas[wi]:+7.0f} bits ({deltas[wi]:+.4f} bpb)")
            print(f"      KT sample: {sample_kt[:22]}")

        # Breakdown by token byte length (1B vs 2B vs 3-4B vs 5+B) for KT vs BPE!
        print(f"  TOKEN-LENGTH BIT BUDGET (% of total domain bits):")
        for nm, tb, tc, rb in [("KT-v3.1", kt_tb[k], kt_tc[k], raw_kt), ("BPE-32K", bp_tb[k], bp_tc[k], raw_bp)]:
            bins = {"1B": 0.0, "2B": 0.0, "3-4B": 0.0, "5-8B": 0.0, "9+B": 0.0}
            cnts = {"1B": 0, "2B": 0, "3-4B": 0, "5-8B": 0, "9+B": 0}
            for tid, bv in tb.items():
                L = len(rb[tid])
                bk = "1B" if L <= 1 else ("2B" if L == 2 else ("3-4B" if L <= 4 else ("5-8B" if L <= 8 else "9+B")))
                bins[bk] += bv; cnts[bk] += tc[tid]
            tot_bv = sum(bins.values())
            s = " | ".join(f"{bk}: {bins[bk]/tot_by:.4f} bpb ({100*bins[bk]/tot_bv:4.1f}%, {cnts[bk]//1000:3d}k)" for bk in bins)
            print(f"    {nm:7s}: {s}")

        # Top 15 single-byte / short tokens costing the MOST total bits in KT vs BPE!
        kt_1b = sorted([(bv, tid, kt_tc[k][tid]) for tid, bv in kt_tb[k].items() if len(raw_kt[tid]) <= 2], reverse=True)[:15]
        print("  KT TOP-15 COSTLIEST <=2B TOKENS:", [(raw_kt[t].decode("utf-8", "replace"), f"{bv/tot_by:.4f}bpb", c) for bv, t, c in kt_1b])
        print()


if __name__ == "__main__":
    main()
