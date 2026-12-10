"""Exact Suffix-Array Token Parsing Stability Benchmark across all 5 STEM domains.

For every byte position p in the held-out 10 MB STEM dev set (math, arxiv, code, reasoning, english),
records exact (tok_id[p], tok_offset[p]) — the token ID covering byte p and byte p's offset inside that token.
Then sorts suffixes (exact byte-level suffix array per domain) and compares adjacent suffixes (i, j) with
identical right context (LCP >= 12 bytes):
  - Full Stability (same tok_id AND same offset)
  - Boundary Stability (same offset inside token, e.g., both start a token at offset 0)
  - Both overall (LCP >= 12) and Cross-Left-Context (LCP >= 12 AND previous byte differs — hardest test!).
"""
import sys
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
from utils import load_brt_bytes_u32

DOMAINS = ["math", "arxiv", "code", "reasoning", "english"]


def decode_sci_mode_bytes(b: bytes, ot: int, m: int) -> bytes:
    if ot == 0 or m == 0:
        return b
    if ot == 2:
        if m == 1:
            return b" " + b[1:2].upper() + b[2:]
        if m == 2:
            return b[1:]
        if m == 3:
            return b[1:2].upper() + b[2:]
        if m == 4:
            return b" " + b[1:].upper()
        if m == 5:
            return b[1:].upper()
    elif ot == 3:
        if m == 1:
            return b[0:1].upper() + b[1:]
        if m == 2:
            return b.upper()
    return b


def build_byte_map_kintoken(d: Path, dev_raw: bytes):
    _, _, _, raw_b = load_brt_bytes_u32(d / "vocab.brt")
    dev_id = np.fromfile(d / "dev_sym_id.u32", dtype=np.uint32)
    ot = np.fromfile(d / "tok_ortho_type.u8", dtype=np.uint8) if (d / "tok_ortho_type.u8").exists() else np.zeros(len(raw_b), dtype=np.uint8)
    dev_m = np.fromfile(d / "dev_sym_mode.u8", dtype=np.uint8) if (d / "dev_sym_mode.u8").exists() else np.zeros(len(dev_id), dtype=np.uint8)
    N = len(dev_raw)
    byte_tid = np.empty(N, dtype=np.uint32)
    byte_off = np.empty(N, dtype=np.uint8)
    byte_tlen = np.empty(N, dtype=np.uint8)
    pos = 0
    for tid, md in zip(dev_id.tolist(), dev_m.tolist()):
        bs = decode_sci_mode_bytes(raw_b[tid], int(ot[tid]), md)
        L = len(bs)
        byte_tid[pos:pos + L] = tid
        byte_off[pos:pos + L] = np.arange(L, dtype=np.uint8)
        byte_tlen[pos:pos + L] = min(L, 255)
        pos += L
    assert pos == N, f"Length mismatch {pos} != {N}"
    return byte_tid, byte_off, byte_tlen


def build_byte_map_bpe(d: Path, win_dir: Path, dev_raw: bytes):
    tok = Tokenizer.from_file(str(d / "tokenizer.json"))
    dev_lens = np.fromfile(win_dir / "dev_lengths.u32", dtype=np.uint32)
    dev_langs = np.fromfile(win_dir / "dev_langs.u8", dtype=np.uint8)
    # Group into exact docs matching build_sci_bpe32k_baseline.py
    docs = []
    off = 0; w = 0; nw = len(dev_lens)
    while w < nw:
        bo = off; bl = 0; lg = int(dev_langs[w]); sl = 0
        while w < nw and sl < 8:
            L = int(dev_lens[w]); bl += L; off += L; sl += 1
            cont = (w + 1 < nw) and (L == 1024) and (int(dev_langs[w + 1]) == lg)
            w += 1
            if not cont: break
        docs.append((bo, bl, lg))

    V = tok.get_vocab_size()
    # Exact byte length of every BPE token via ByteLevel unicode -> raw byte mapping
    byte_dec = {v: k for k, v in _bytes_to_unicode().items()}
    id_to_piece = [tok.id_to_token(i) for i in range(V)]
    id_to_blen = [len(bytes([byte_dec[ch] for ch in p])) for p in id_to_piece]

    N = len(dev_raw)
    byte_tid = np.empty(N, dtype=np.uint32)
    byte_off = np.empty(N, dtype=np.uint8)
    byte_tlen = np.empty(N, dtype=np.uint8)
    dev_id = np.fromfile(d / "dev_sym_id.u32", dtype=np.uint32)
    dev_do = np.fromfile(d / "dev_doc_sym_offs.u64", dtype=np.uint64)

    for di, (bo, bl, _lg) in enumerate(docs):
        ids = dev_id[dev_do[di]:dev_do[di + 1]]
        pos = bo
        end = bo + bl
        for tid in ids.tolist():
            L = id_to_blen[tid]
            take = min(L, end - pos)
            if take > 0:
                byte_tid[pos:pos + take] = tid
                byte_off[pos:pos + take] = np.arange(take, dtype=np.uint8)
                byte_tlen[pos:pos + take] = min(L, 255)
                pos += take
        if pos < end:
            # Handle any trailing replacement-char byte mismatch cleanly
            byte_tid[pos:end] = ids[-1]
            byte_off[pos:end] = 0
            byte_tlen[pos:end] = 1
    return byte_tid, byte_off, byte_tlen


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def eval_stability(raw_bytes: bytes, byte_tid: np.ndarray, byte_off: np.ndarray, dom_ranges: list[tuple[int, int]], domains: list[str], max_per_dom: int = 500_000):
    res = {}
    for k, (b0, b1) in enumerate(dom_ranges):
        seg_end = min(b1, b0 + max_per_dom)
        chunk = raw_bytes[b0:seg_end]
        M = len(chunk) - 24
        # Sort suffixes by 24-byte right context!
        keys = [chunk[i:i + 24] for i in range(M)]
        sa = sorted(range(M), key=keys.__getitem__)

        tot_lcp12 = 0; same_both_12 = 0; same_off_12 = 0
        tot_xl = 0; same_both_xl = 0; same_off_xl = 0
        for idx in range(M - 1):
            p1, p2 = sa[idx], sa[idx + 1]
            if chunk[p1:p1 + 12] != chunk[p2:p2 + 12]:
                continue
            gp1, gp2 = b0 + p1, b0 + p2
            eq_off = (byte_off[gp1] == byte_off[gp2])
            eq_both = eq_off and (byte_tid[gp1] == byte_tid[gp2])
            tot_lcp12 += 1
            if eq_off: same_off_12 += 1
            if eq_both: same_both_12 += 1
            # Hard test: identical 12-byte right context, DIFFERENT left byte (boundary immunity!)
            if p1 > 0 and p2 > 0 and chunk[p1 - 1] != chunk[p2 - 1]:
                tot_xl += 1
                if eq_off: same_off_xl += 1
                if eq_both: same_both_xl += 1
        res[domains[k]] = {
            "n12": tot_lcp12,
            "both_12": 100.0 * same_both_12 / max(tot_lcp12, 1),
            "off_12": 100.0 * same_off_12 / max(tot_lcp12, 1),
            "n_xl": tot_xl,
            "both_xl": 100.0 * same_both_xl / max(tot_xl, 1),
            "off_xl": 100.0 * same_off_xl / max(tot_xl, 1),
        }
    return res


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Pillar-1 Suffix-Array Parsing Stability Gate (works on any corpus)")
    ap.add_argument("target", nargs="?", default="", help="Optional tokenizer name/filter or path")
    ap.add_argument("--dir", type=Path, default=None, help="Explicit tokenizer output directory")
    ap.add_argument("--win-dir", type=Path, default=Path(r"D:\corpus\sci_64gb_v1\windows"), help="Directory containing dev_windows.bin, dev_lengths.u32, dev_langs.u8")
    ap.add_argument("--domains", type=str, default=",".join(DOMAINS), help="Comma-separated domain/language names")
    ap.add_argument("--kind", choices=["kt", "bpe"], default="kt", help="Tokenizer format when --dir is passed")
    ap.add_argument("--max-per-dom", type=int, default=400_000)
    args = ap.parse_args()

    domains = [x.strip() for x in args.domains.split(",") if x.strip()]
    win_dir = args.win_dir
    dev_raw = (win_dir / "dev_windows.bin").read_bytes()
    dev_lens = np.fromfile(win_dir / "dev_lengths.u32", dtype=np.uint32)
    dev_langs = np.fromfile(win_dir / "dev_langs.u8", dtype=np.uint8)
    # Find contiguous domain byte ranges in dev_windows.bin
    dom_ranges = []
    for k in range(len(domains)):
        idx = np.where(dev_langs == k)[0]
        if len(idx) == 0:
            continue
        b0 = int(dev_lens[:idx[0]].sum())
        b1 = b0 + int(dev_lens[idx].sum())
        dom_ranges.append((b0, b1))

    if args.dir is not None:
        models = [(args.dir.name, args.dir, args.kind)]
    else:
        models = [
            ("BPE-32K (In-Domain)", Path(r"D:\tproxy\showdown\sci_bpe32k"), "bpe"),
            ("KinToken v1 (448K)", Path(r"D:\tproxy\showdown\sci512k"), "kt"),
            ("KinToken v2.1 (256K pure 2w)", Path(r"D:\tproxy\showdown\sci_v2_256k"), "kt"),
            ("KinToken v2.2 (256K pure 1w)", Path(r"D:\tproxy\showdown\sci_v2_1word"), "kt"),
            ("KinToken v2.3 (256K sync 2w)", Path(r"D:\tproxy\showdown\sci_v2_sync"), "kt"),
            ("KinToken v2.4 (192K PMI-comp)", Path(r"D:\tproxy\showdown\sci_v2_pmi"), "kt"),
            ("KinToken v3-c1 (192K 15GB-PMI)", Path(r"D:\tproxy\showdown\sci_v3_c1"), "kt"),
            ("KinToken v3-c2 (256K 15GB-PMI)", Path(r"D:\tproxy\showdown\sci_v3_c2"), "kt"),
            ("KinToken v3-c3 (256K 3P-clean)", Path(r"D:\tproxy\showdown\sci_v3_c3"), "kt"),
            ("KinToken v3-c4 (256K 3P+term)", Path(r"D:\tproxy\showdown\sci_v3_c4"), "kt"),
            ("KinToken v3.1 (128K->16K)", Path(r"D:\tproxy\showdown\sci_v31_128k"), "kt"),
            ("KinToken v3.2 (128K->8K)", Path(r"D:\tproxy\showdown\sci_v32_128k"), "kt"),
        ]
        if args.target:
            flt = args.target
            matched = [m for m in models if flt in m[0] or flt in str(m[1])]
            if not matched and Path(flt).exists():
                matched = [(Path(flt).name, Path(flt), args.kind)]
            models = matched

    for name, d, kind in models:
        tm = time.time()
        if kind == "bpe":
            bt, bo, _ = build_byte_map_bpe(d, win_dir, dev_raw)
        else:
            bt, bo, _ = build_byte_map_kintoken(d, win_dir, dev_raw) if False else build_byte_map_kintoken(d, dev_raw)
        res = eval_stability(dev_raw, bt, bo, dom_ranges, domains, max_per_dom=args.max_per_dom)
        active_doms = list(res.keys())
        avg_b12 = np.mean([res[k]["both_12"] for k in active_doms])
        avg_o12 = np.mean([res[k]["off_12"] for k in active_doms])
        avg_bxl = np.mean([res[k]["both_xl"] for k in active_doms])
        avg_oxl = np.mean([res[k]["off_xl"] for k in active_doms])
        print(f"\n=== {name} ({time.time()-tm:.1f}s) ===", flush=True)
        print(f"  OVERALL (LCP>=12): Same(ID+Off)={avg_b12:6.2f}% | SameOff={avg_o12:6.2f}% || Hard(DiffLeft): Same(ID+Off)={avg_bxl:6.2f}% | SameOff={avg_oxl:6.2f}%", flush=True)
        for dm in active_doms:
            r = res[dm]
            print(f"    {dm:9s}: LCP>=12({r['n12']:6,d}) ID+Off={r['both_12']:6.2f}% Off={r['off_12']:6.2f}% | DiffLeft({r['n_xl']:6,d}) ID+Off={r['both_xl']:6.2f}% Off={r['off_xl']:6.2f}%", flush=True)


if __name__ == "__main__":
    main()
