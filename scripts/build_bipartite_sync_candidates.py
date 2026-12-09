"""Build a Bipartite Disjoint-Set Synchronizing Multi-Word STEM candidate pool (KinToken v2.3).

Mathematical Synchronization Theorem:
  Every 2-word phrase (" w1 w2") MUST satisfy: w1 in LEFT_SET and w2 not in LEFT_SET.
  Since LeftSet ∩ RightSet = ∅, NO two 2-word phrases can ever overlap (A B vs B C is impossible!).
  Therefore multi-word compression has ZERO Viterbi domino-shift instability!
"""
import argparse
import re
import struct
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

# Strictly closed Left-Only word set (function words + determiners + prepositions + STEM modifiers).
# NO word in LEFT_SET is ever allowed as w2 of a 2-word token -> mathematically 100% overlap-free!
LEFT_SET = {
    b"the", b"a", b"an", b"of", b"in", b"to", b"for", b"with", b"on", b"at", b"by", b"from",
    b"as", b"into", b"onto", b"upon", b"over", b"under", b"through", b"between", b"among",
    b"within", b"without", b"during", b"before", b"after", b"above", b"below", b"about",
    b"across", b"against", b"around", b"toward", b"towards", b"via", b"per", b"near",
    b"is", b"are", b"was", b"were", b"be", b"been", b"being", b"am",
    b"have", b"has", b"had", b"having", b"do", b"does", b"did",
    b"can", b"could", b"will", b"would", b"shall", b"should", b"may", b"might", b"must",
    b"and", b"or", b"but", b"nor", b"not", b"no", b"if", b"then", b"else", b"when", b"where",
    b"while", b"since", b"because", b"although", b"though", b"unless", b"until", b"than",
    b"that", b"this", b"these", b"those", b"which", b"who", b"whom", b"whose", b"what",
    b"we", b"you", b"they", b"it", b"he", b"she", b"i", b"me", b"us", b"them", b"him",
    b"my", b"our", b"your", b"their", b"its", b"his", b"her",
    b"all", b"any", b"each", b"every", b"some", b"both", b"either", b"neither", b"other",
    b"another", b"such", b"only", b"also", b"very", b"more", b"most", b"less", b"least",
    b"much", b"many", b"few", b"several", b"same", b"different", b"certain", b"various",
    b"one", b"two", b"three", b"four", b"five", b"six", b"seven", b"eight", b"nine", b"ten",
    b"first", b"second", b"third", b"next", b"last", b"previous", b"following", b"given",
    b"let", b"suppose", b"assume", b"consider", b"find", b"show", b"prove", b"compute",
    b"calculate", b"determine", b"solve", b"evaluate", b"using", b"define", b"denote",
    b"hence", b"thus", b"therefore", b"however", b"moreover", b"furthermore", b"otherwise",
    b"new", b"old", b"large", b"small", b"high", b"low", b"long", b"short", b"great",
    b"real", b"complex", b"positive", b"negative", b"non", b"linear", b"nonlinear",
    b"finite", b"infinite", b"total", b"general", b"special", b"local", b"global",
    b"exact", b"initial", b"final", b"upper", b"lower", b"left", b"right", b"maximum",
    b"minimum", b"average", b"mean", b"random", b"binary", b"prime", b"even", b"odd",
    b"open", b"closed", b"continuous", b"discrete", b"smooth", b"bounded", b"direct",
    b"inverse", b"partial", b"differential", b"integral", b"quantum", b"electric",
    b"magnetic", b"thermal", b"kinetic", b"potential", b"standard", b"optimal", b"single",
    b"double", b"multiple", b"common", b"specific", b"particular", b"original", b"corresponding",
}

SPECIAL_TOKENS = [
    b"<|endoftext|>", b"<|bos|>", b"<|eos|>", b"<|pad|>",
    b"<|im_start|>", b"<|im_end|>",
    b"<|think|>", b"</|think|>",
    b"<|lookup|>", b"</|lookup|>",
    b"<|evidence|>", b"</|evidence|>",
    b"<|code|>", b"</|code|>",
    b"<|output|>", b"</|output|>",
]

ATOM_RE = re.compile(
    rb" ?\\[A-Za-z]{1,28}"
    rb"| ?[A-Za-z_][A-Za-z0-9_]{1,32}"
    rb"| ?[0-9]"
    rb"|[ \t]{2,16}|(?:\r?\n){1,4}"
    rb"| ?[\x80-\xff]{2,12}"
    rb"| ?[^A-Za-z0-9_ \t\r\n\\\x80-\xff]{1,6}"
)
RE_PROSE1 = re.compile(rb"^ [a-z]{1,28}$")
RE_SUBLO  = re.compile(rb"^[a-z]{2,20}$")
RE_LATEX  = re.compile(rb"^ ?\\[A-Za-z]{1,28}$")
RE_IDENT  = re.compile(rb"^ ?[A-Za-z_][A-Za-z0-9_]{1,32}$")
RE_DIGSP  = re.compile(rb"^ [0-9]$")
RE_WS     = re.compile(rb"^(?: {2,16}|\t{2,8}|(?:\r?\n){2,4}|\r\n)$")
RE_OP     = re.compile(rb"^ ?[^A-Za-z0-9_ \t\r\n\\]{1,6}$")


def is_clean_atom(b: bytes) -> bool:
    if len(b) < 2 or len(b) > 36:
        return False
    if RE_PROSE1.match(b) or RE_SUBLO.match(b) or RE_LATEX.match(b) or RE_DIGSP.match(b) or RE_IDENT.match(b) or RE_WS.match(b):
        return True
    if RE_OP.match(b):
        body = b[1:] if b[0] == 32 else b
        if not body:
            return False
        if not (all(c < 128 for c in body) or all(c >= 128 for c in body)):
            return False
        if len(body) > 1 and any(c in b",.;:\"'`" for c in body) and len(set(body)) > 1:
            return False
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--win-dir", type=Path, default=Path(r"D:\corpus\sci_64gb_v1\windows"))
    ap.add_argument("--out-brt", type=Path, required=True)
    ap.add_argument("--scan-mb", type=int, default=400)
    ap.add_argument("--top-biwords", type=int, default=160000)
    ap.add_argument("--min-biword", type=int, default=10)
    args = ap.parse_args()

    t0 = time.time()
    args.out_brt.parent.mkdir(parents=True, exist_ok=True)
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
            words = re.findall(rb"[A-Za-z]+", buf)
            prev_lo = None
            for w in words:
                wl = w.lower()
                if len(wl) <= 24:
                    atom_cnt[b" " + wl] += 1
                    # STRICT BIPARTITE SYNCHRONIZING RULE: w1 in LEFT_SET AND w2 NOT in LEFT_SET!
                    if prev_lo is not None and (prev_lo in LEFT_SET) and (wl not in LEFT_SET) and len(wl) <= 18:
                        biword_cnt[b" " + prev_lo + b" " + wl] += 1
                    prev_lo = wl
                else:
                    prev_lo = None

    cands = set()
    for s, c in atom_cnt.items():
        if c >= 5 and is_clean_atom(s):
            cands.add(s)
    added_bi = 0
    for s, c in biword_cnt.most_common(args.top_biwords):
        if c >= args.min_biword and len(s) <= 32:
            if s not in cands:
                cands.add(s); added_bi += 1

    toks = [bytes([i]) for i in range(256)]
    for i in range(64):
        toks.append(SPECIAL_TOKENS[i] if i < len(SPECIAL_TOKENS) else f"<|reserved_{i}|>".encode("ascii"))
    toks.extend(sorted(cands, key=lambda x: (len(x), x)))
    with open(args.out_brt, "wb") as f:
        f.write(b"BRTOKN01")
        f.write(struct.pack("<I", len(toks)))
        for b in toks:
            f.write(struct.pack("<IB", len(b), 0))
            if b: f.write(b)
    print(f"[BIPARTITE-SYNC] atoms={len(cands)-added_bi:,} sync_2w={added_bi:,} total={len(toks):,} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
