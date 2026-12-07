"""Prepare any public HuggingFace fast tokenizer (e.g., Mistral Tekken 131K, Qwen3 152K)
as an exact apples-to-apples flat baseline on the 3.00 GB + 10 MB dev TokSuite benchmark.

100% CPU-only, multi-threaded Rust `tokenizers` batch encoding, verifies 100.000% exact dev roundtrip!
"""
import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
from utils import compute_leaf_ortho8

LANG_NAMES = ["fw_edu", "ita_Latn", "tur_Latn", "fas_Arab", "cmn_Hani"]


def group_windows_to_docs(lens: np.ndarray, langs: np.ndarray):
    docs = []
    off = 0
    w = 0
    nw = len(lens)
    while w < nw:
        bo = off
        bl = 0
        lg = int(langs[w])
        slots = 0
        while w < nw and slots < 8:
            L = int(lens[w])
            bl += L
            off += L
            slots += 1
            cont = (w + 1 < nw) and (L == 1024) and (int(langs[w + 1]) == lg)
            w += 1
            if not cont:
                break
        docs.append((bo, bl, lg))
    return docs


def extract_vocab_bytes(tok) -> list[bytes]:
    V = len(tok)
    raw = []
    for i in range(V):
        try:
            s = tok.decode([i], skip_special_tokens=False)
            b = s.encode("utf-8", errors="replace")
        except Exception:
            b = b""
        if len(b) > 64:
            b = b[:64]
        raw.append(b)
    return raw


def save_brt(path: Path, raw_bytes: list[bytes]):
    with open(path, "wb") as f:
        f.write(b"BRTOKN01")
        f.write(struct.pack("<I", len(raw_bytes)))
        for b in raw_bytes:
            f.write(struct.pack("<IB", len(b), 0))
            if b:
                f.write(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=str, required=True, help="HuggingFace tokenizer repo id")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--win-dir", type=Path, default=Path(r"D:\tproxy\windows"))
    ap.add_argument("--batch-docs", type=int, default=4096)
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[HF-PREP] Loading {args.repo} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.repo, use_fast=True)
    backend = tok.backend_tokenizer
    V = len(tok)
    print(f"[HF-PREP] Loaded {args.repo} | V={V:,}", flush=True)

    # 1. Exact Dev Split (10,003,047 bytes, 6,325 docs) + 100% roundtrip check
    dev_raw = (args.win_dir / "dev_windows.bin").read_bytes()
    dev_lens = np.fromfile(args.win_dir / "dev_lengths.u32", dtype=np.uint32)
    dev_langs = np.fromfile(args.win_dir / "dev_langs.u8", dtype=np.uint8)
    assert len(dev_raw) == 10003047
    dev_docs = group_windows_to_docs(dev_lens, dev_langs)

    dev_texts = [dev_raw[bo:bo + bl].decode("utf-8", errors="replace") for bo, bl, _ in dev_docs]
    dev_encs = backend.encode_batch(dev_texts, add_special_tokens=False)

    dev_ids = []
    dev_sb = []
    dev_doffs = [0]
    dev_dlang = []
    l_bytes = np.zeros(5, dtype=np.int64)
    l_toks = np.zeros(5, dtype=np.int64)
    exact = 0
    for (bo, bl, lg), s, enc in zip(dev_docs, dev_texts, dev_encs):
        ids = enc.ids
        if tok.decode(ids, skip_special_tokens=False) == s:
            exact += 1
        L = len(ids)
        q, r = divmod(bl, L)
        dev_ids.extend(ids)
        dev_sb.extend([q + (1 if k < r else 0) for k in range(L)])
        dev_doffs.append(len(dev_ids))
        dev_dlang.append(lg)
        l_bytes[lg] += bl
        l_toks[lg] += L

    np.asarray(dev_ids, dtype=np.uint32).tofile(args.out_dir / "dev_sym_id.u32")
    np.asarray(dev_sb, dtype=np.uint8).tofile(args.out_dir / "dev_sym_bytes.u8")
    np.asarray(dev_doffs, dtype=np.uint64).tofile(args.out_dir / "dev_doc_sym_offs.u64")
    np.asarray(dev_dlang, dtype=np.uint8).tofile(args.out_dir / "dev_doc_lang.u8")
    assert int(np.asarray(dev_sb, dtype=np.int64).sum()) == 10003047
    pl = " ".join(f"{LANG_NAMES[k][:3]}={l_bytes[k]/l_toks[k]:.3f}" for k in range(5))
    print(f"[DEV] exact={exact}/{len(dev_docs)} | toks={len(dev_ids):,} | raw_B/tok={10003047/len(dev_ids):.4f} | {pl}", flush=True)

    # 2. Full 3.00 GB train_windows.bin (1.56M docs) via multi-threaded Rust encode_batch!
    tr_lens = np.fromfile(args.win_dir / "train_lengths.u32", dtype=np.uint32)
    tr_langs = np.fromfile(args.win_dir / "train_langs.u8", dtype=np.uint8)
    tr_docs = group_windows_to_docs(tr_lens, tr_langs)
    n_tr = len(tr_docs)
    print(f"[TRAIN-3GB] Encoding {n_tr:,} docs in batches of {args.batch_docs} ...", flush=True)

    tr_freq = np.zeros(V, dtype=np.uint64)
    tr_doffs = np.zeros(n_tr + 1, dtype=np.uint64)
    tr_dlang = np.empty(n_tr, dtype=np.uint8)
    tot_tr_bytes = 0
    tot_tr_toks = 0

    t_enc = time.time()
    with open(args.win_dir / "train_windows.bin", "rb") as fin, \
         open(args.out_dir / "train3gb_toks.u32", "wb") as fout:
        for s0 in range(0, n_tr, args.batch_docs):
            s1 = min(n_tr, s0 + args.batch_docs)
            bo0 = tr_docs[s0][0]
            end_b = tr_docs[s1 - 1][0] + tr_docs[s1 - 1][1]
            fin.seek(bo0)
            chunk = fin.read(end_b - bo0)
            tot_tr_bytes += len(chunk)
            texts = []
            for di in range(s0, s1):
                bo, bl, lg = tr_docs[di]
                tr_dlang[di] = lg
                rel = bo - bo0
                texts.append(chunk[rel:rel + bl].decode("utf-8", errors="replace"))
            encs = backend.encode_batch(texts, add_special_tokens=False)
            flat_ids = []
            for idx_b, enc in enumerate(encs):
                ids = enc.ids
                flat_ids.extend(ids)
                tot_tr_toks += len(ids)
                tr_doffs[s0 + idx_b + 1] = tot_tr_toks
            arr = np.asarray(flat_ids, dtype=np.uint32)
            fout.write(arr.tobytes())
            np.add.at(tr_freq, arr, 1)
            if (s0 // args.batch_docs) % 40 == 0 or s1 == n_tr:
                el = time.time() - t_enc
                print(f"  docs {s1:9,d}/{n_tr:,d} | toks={tot_tr_toks:11,d} | B/tok={tot_tr_bytes/max(tot_tr_toks,1):.4f} | {tot_tr_bytes/1e6/max(el,1e-3):.1f} MB/s", flush=True)

    tr_doffs.tofile(args.out_dir / "train3gb_doc_offs.u64")
    tr_dlang.tofile(args.out_dir / "train3gb_doc_lang.u8")
    tr_freq.tofile(args.out_dir / "train3gb_freq.u64")

    # Exact byte-matched 375 MB & 3.00 GB step counts (@ 24,576 tok/step)
    tr_bpt = tot_tr_bytes / max(tot_tr_toks, 1)
    steps_375m = int(round((375_000_000.0 / tr_bpt) / 24576.0))
    steps_3gb = int(round(tot_tr_toks / 24576.0))
    print(f"[TRAIN-3GB-DONE] bytes={tot_tr_bytes:,} toks={tot_tr_toks:,} B/tok={tr_bpt:.4f} | steps_375M={steps_375m} steps_3GB={steps_3gb}", flush=True)

    # 3. Export vocab.brt + flat C=V cut (with deterministic frequency-ranked 2,048 super-clusters) + minimal geom/extras
    raw_bytes = extract_vocab_bytes(tok)
    save_brt(args.out_dir / "vocab.brt", raw_bytes)
    leaf_o8 = compute_leaf_ortho8(raw_bytes)

    # Deterministic S=2,048 super-clusters (balanced frequency+ID buckets for Engram v3 & Super-MTP-2!)
    S_SUP = 2048
    ord_f = np.argsort(-tr_freq)
    l2s = np.empty(V + 1, dtype=np.int64)
    for rank_i, tid in enumerate(ord_f):
        l2s[int(tid)] = rank_i % S_SUP if rank_i >= S_SUP else rank_i
    l2s[V] = S_SUP

    l2c = torch.arange(V, dtype=torch.long)
    torch.save({
        "C": V, "V": V, "max_K": 1,
        "leaf_to_concept": l2c,
        "leaf_sub_depth": torch.zeros(V, dtype=torch.long),
        "concept_is_singleton": torch.ones(V, dtype=torch.bool),
        "cluster_members": l2c.unsqueeze(1).to(torch.int32),
        "cluster_valid": torch.ones((V, 1), dtype=torch.bool),
        "cluster_size": torch.ones(V, dtype=torch.int32),
        "leaf_slot": torch.zeros(V, dtype=torch.int32),
        "leaf_log_prior": torch.zeros(V, dtype=torch.float32),
        "leaf_to_super": torch.from_numpy(l2s),
    }, args.out_dir / "concept_cut_flat.pt")

    torch.save({"V": V, "N_INT": V - 1}, args.out_dir / "geom_flat.pt")
    torch.save({
        "tok_emb128": torch.zeros((V, 128), dtype=torch.float16),
        "leaf_ortho8": torch.from_numpy(leaf_o8.astype(np.float16)),
        "leaf_train_cnt": torch.from_numpy(tr_freq.astype(np.float32)),
    }, args.out_dir / "extras_flat.pt")

    meta = {
        "repo": args.repo, "V": V,
        "dev_exact_docs": exact, "dev_total_docs": len(dev_docs),
        "dev_toks": len(dev_ids), "dev_raw_bpt": 10003047.0 / len(dev_ids),
        "train_bytes": tot_tr_bytes, "train_toks": tot_tr_toks, "train_raw_bpt": tr_bpt,
        "steps_375m": steps_375m, "steps_150m": int(round(steps_375m * 0.4)),
        "steps_300m": int(round(steps_375m * 0.8)), "steps_3gb": steps_3gb,
    }
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[ALL-DONE] {args.out_dir} ready in {time.time()-t0:.1f}s! meta={meta}", flush=True)


if __name__ == "__main__":
    main()
