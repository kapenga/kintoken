"""Build a 100% boundary-pure STEM + Math + LaTeX + Code candidate vocabulary (BRTOKN01)
for KinToken-Reason v2 — ZERO cross-boundary Franken-merges!

Allowed structural atom classes (strictly non-crossing):
  1. Single-word leading-space lowercase prose:  r" [a-z]{1,28}"
  2. Selective 2-word lowercase prose phrases:   r" [a-z]{1,14} [a-z]{1,14}"  (optional --max-words 2)
  3. Clean lowercase subword pieces:             r"[a-z]{2,20}"
  4. Intact LaTeX macros (NEVER split/glued):    r"\\[A-Za-z]{1,28}"
  5. Intact code identifiers (mixed/snake/num):  r"[A-Za-z_][A-Za-z0-9_]{1,32}" (not pure lower alpha)
  6. Single digits 0..9 only (strict arithmetic)
  7. Pure operator/punctuation runs (len 2..6):  e.g. ==, !=, <=, >=, ->, =>, ::, ^{, _{, $$, ...
     (NEVER trailing spaces! NEVER mixed with letters/digits!)
  8. Pure whitespace / indentation runs (len 2..16): e.g. "  ", "    ", "\n\n", "\r\n", "\t\t"
"""
import argparse
import re
import struct
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
from utils import load_brt_bytes_u32

SPECIAL_TOKENS = [
    b"<|endoftext|>", b"<|bos|>", b"<|eos|>", b"<|pad|>",
    b"<|im_start|>", b"<|im_end|>",
    b"<|think|>", b"</|think|>",
    b"<|lookup|>", b"</|lookup|>",
    b"<|evidence|>", b"</|evidence|>",
    b"<|code|>", b"</|code|>",
    b"<|output|>", b"</|output|>",
]

# Atom regex matching our exact C++ structural pre-tokenizer!
ATOM_RE = re.compile(
    rb" ?\\[A-Za-z]{1,28}"                     # intact LaTeX macro (with optional leading space)
    rb"| ?[A-Za-z_][A-Za-z0-9_]{1,32}"         # intact word or code identifier (with optional leading space)
    rb"| ?[0-9]"                               # single digit (with optional leading space!)
    rb"|[ \t]{2,16}|(?:\r?\n){1,4}"            # pure indent or newline run
    rb"| ?[\x80-\xff]{2,12}"                   # UTF-8 multi-byte math symbols
    rb"| ?[^A-Za-z0-9_ \t\r\n\\\x80-\xff]{1,6}" # pure ASCII operator/punct runs (with optional leading space!)
)

RE_PROSE1 = re.compile(rb"^ [a-z]{1,28}$")
RE_PROSE2 = re.compile(rb"^ [a-z]{1,14} [a-z]{1,14}$")
RE_SUBLO  = re.compile(rb"^[a-z]{2,20}$")
RE_LATEX  = re.compile(rb"^ ?\\[A-Za-z]{1,28}$")
RE_IDENT  = re.compile(rb"^ ?[A-Za-z_][A-Za-z0-9_]{1,32}$")
RE_DIGSP  = re.compile(rb"^ [0-9]$")
RE_WS     = re.compile(rb"^(?: {2,16}|\t{2,8}|(?:\r?\n){2,4}|\r\n)$")
RE_OP     = re.compile(rb"^ ?[^A-Za-z0-9_ \t\r\n\\]{1,6}$")


def is_clean_candidate(b: bytes, max_words: int = 2) -> bool:
    if len(b) < 2 or len(b) > 36:
        return False
    if RE_PROSE1.match(b):
        return True
    if max_words >= 2 and RE_PROSE2.match(b):
        return True
    if RE_SUBLO.match(b):
        return True
    if RE_LATEX.match(b):
        return True
    if RE_DIGSP.match(b):
        return True
    if RE_IDENT.match(b):
        return True
    if RE_WS.match(b):
        return True
    if RE_OP.match(b):
        body = b[1:] if b[0] == 32 else b
        if len(body) == 0:
            return False
        is_asc = all(c < 128 for c in body)
        is_utf = all(c >= 128 for c in body)
        if not (is_asc or is_utf):
            return False
        if len(body) > 1 and any(c in b",.;:\"'`" for c in body) and len(set(body)) > 1:
            return False
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-cand", type=Path, default=Path(r"D:\tproxy\showdown\sci512k\merged_candidates.brt"))
    ap.add_argument("--win-dir", type=Path, default=Path(r"D:\corpus\sci_64gb_v1\windows"))
    ap.add_argument("--out-brt", type=Path, default=Path(r"D:\tproxy\showdown\sci_v2_clean\clean_candidates.brt"))
    ap.add_argument("--max-words", type=int, default=2)
    ap.add_argument("--scan-mb", type=int, default=500)
    ap.add_argument("--top-biwords", type=int, default=220000)
    ap.add_argument("--min-biword", type=int, default=12)
    args = ap.parse_args()

    t0 = time.time()
    args.out_brt.parent.mkdir(parents=True, exist_ok=True)
    cands = set()

    # 1. Harvest every clean candidate from existing 1.24M Bre-Pair candidates (+ clean atom sub-extractions!)
    if args.old_cand.exists():
        _, _, _, old_b = load_brt_bytes_u32(args.old_cand)
        kept_direct = 0
        for b in old_b[320:]:
            if is_clean_candidate(b, args.max_words):
                cands.add(b)
                kept_direct += 1
            else:
                # Extract clean sub-atoms from old Franken-tokens (e.g. "\section{" -> "\section", "foo_bar(" -> "foo_bar")
                for m in ATOM_RE.finditer(b):
                    sub = m.group(0)
                    if is_clean_candidate(sub, args.max_words):
                        cands.add(sub)
        print(f"[OLD-CAND] direct_clean={kept_direct:,} | after sub-atom harvest={len(cands):,} ({time.time()-t0:.1f}s)", flush=True)

    # 2. Scan 200 MB balanced 5-domain train_windows.bin to guarantee ZERO missing LaTeX macros, code idents, ops, or 2-word phrases!
    tr_lens = np.fromfile(args.win_dir / "train_lengths.u32", dtype=np.uint32)
    tr_langs = np.fromfile(args.win_dir / "train_langs.u8", dtype=np.uint8)
    cap_per_dom = (args.scan_mb * 1_000_000) // 5
    offs = np.zeros(len(tr_lens) + 1, dtype=np.int64)
    np.cumsum(tr_lens, out=offs[1:])

    atom_cnt = Counter()
    biword_cnt = Counter()
    got = [0] * 5
    rng = np.random.default_rng(42)
    order = rng.permutation(len(tr_lens))
    RE_LO_WORD = re.compile(rb"^[a-z]{1,14}$")

    with open(args.win_dir / "train_windows.bin", "rb") as fin:
        for wi in order:
            lg = int(tr_langs[wi])
            if got[lg] >= cap_per_dom:
                if all(g >= cap_per_dom for g in got):
                    break
                continue
            L = int(tr_lens[wi])
            fin.seek(int(offs[wi]))
            buf = fin.read(L)
            got[lg] += L
            for m in ATOM_RE.finditer(buf):
                s = m.group(0)
                if len(s) >= 2:
                    atom_cnt[s] += 1
            # Also harvest clean leading-space single words & 2-word lowercase phrases
            words = re.findall(rb"[A-Za-z]+", buf)
            prev_lo = None
            for w in words:
                wl = w.lower()
                if len(wl) <= 24:
                    atom_cnt[b" " + wl] += 1
                    if args.max_words >= 2 and prev_lo is not None and len(prev_lo) <= 14 and len(wl) <= 14:
                        biword_cnt[b" " + prev_lo + b" " + wl] += 1
                    prev_lo = wl
                else:
                    prev_lo = None

    added_atom = 0
    for s, c in atom_cnt.items():
        if c >= 5 and is_clean_candidate(s, args.max_words):
            if s not in cands:
                cands.add(s); added_atom += 1
    added_bi = 0
    if args.max_words >= 2:
        for s, c in biword_cnt.most_common(args.top_biwords):
            if c >= args.min_biword and is_clean_candidate(s, args.max_words):
                if s not in cands:
                    cands.add(s); added_bi += 1
    print(f"[SCAN-200M] added_atom={added_atom:,} added_2word={added_bi:,} | total_clean={len(cands):,} ({time.time()-t0:.1f}s)", flush=True)

    # 3. Write BRTOKN01: 0..255 bytes + 256..319 protected specials + all clean candidates
    toks = [bytes([i]) for i in range(256)]
    for i in range(64):
        toks.append(SPECIAL_TOKENS[i] if i < len(SPECIAL_TOKENS) else f"<|reserved_{i}|>".encode("ascii"))
    cands_sorted = sorted(cands, key=lambda x: (len(x), x))
    toks.extend(cands_sorted)

    # Class breakdown stats
    cls_c = Counter()
    for b in cands_sorted:
        if RE_PROSE1.match(b): cls_c["prose_1w"] += 1
        elif RE_PROSE2.match(b): cls_c["prose_2w"] += 1
        elif RE_SUBLO.match(b): cls_c["subword_lo"] += 1
        elif RE_LATEX.match(b): cls_c["latex_macro"] += 1
        elif RE_IDENT.match(b): cls_c["code_ident"] += 1
        elif RE_WS.match(b): cls_c["ws_indent"] += 1
        else: cls_c["ops_punct"] += 1
    print(f"[CLASSES] {dict(cls_c)}", flush=True)

    with open(args.out_brt, "wb") as f:
        f.write(b"BRTOKN01")
        f.write(struct.pack("<I", len(toks)))
        for b in toks:
            f.write(struct.pack("<IB", len(b), 0))
            if b: f.write(b)
    print(f"[SAVED] {args.out_brt} ({len(toks):,} total tokens) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
