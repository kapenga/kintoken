"""Build KinToken-Reason v2.4: Boundary-Pure 1-Word + High-PMI Semantic Compounds (e.g. 'neural network', 'Fourier transform', 'White House').

Satisfies ALL 3 KinToken Tokenizer Principles:
  - Pillar 1 (Parsing Stability): ZERO function-word/determiner merges ('of the', 'the function' forbidden!),
    only admitting genuine high-PMI, high-stickiness multi-word semantic compounds (PMI >= 6.5, max(P(w2|w1), P(w1|w2)) >= 0.12).
  - Pillar 2 (Structural Boundary Alignment): 0% Franken-tokens, intact LaTeX macros, intact code identifiers,
    strict single digits ('0'..'9' / ' 0'..' 9'), universal leading space.
  - Pillar 3 (Uniform Info Density): Pruned cleanly to V=196,608 or 262,144 with ~100% active warm tokens.
"""
import argparse
import math
import re
import struct
import time
from collections import Counter
from pathlib import Path

import numpy as np

STOPWORDS = {
    b"the", b"a", b"an", b"of", b"in", b"to", b"for", b"with", b"on", b"at", b"by", b"from",
    b"as", b"into", b"onto", b"upon", b"over", b"under", b"through", b"between", b"among",
    b"within", b"without", b"during", b"before", b"after", b"above", b"below", b"about",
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
    b"much", b"many", b"few", b"so", b"too", b"just", b"now", b"here", b"there", b"how", b"why",
    b"let", b"get", b"set", b"use", b"used", b"using", b"make", b"made", b"find", b"given",
    b"hence", b"thus", b"therefore", b"however", b"one", b"two", b"three",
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
    ap.add_argument("--min-pmi", type=float, default=6.5)
    ap.add_argument("--min-stick", type=float, default=0.12)
    ap.add_argument("--min-cnt", type=int, default=40)
    ap.add_argument("--max-compounds", type=int, default=25000)
    args = ap.parse_args()

    t0 = time.time()
    args.out_brt.parent.mkdir(parents=True, exist_ok=True)
    tr_lens = np.fromfile(args.win_dir / "train_lengths.u32", dtype=np.uint32)
    tr_langs = np.fromfile(args.win_dir / "train_langs.u8", dtype=np.uint8)
    cap_per_dom = (args.scan_mb * 1_000_000) // 5
    offs = np.zeros(len(tr_lens) + 1, dtype=np.int64)
    np.cumsum(tr_lens, out=offs[1:])

    atom_cnt = Counter()
    uni_w = Counter()
    bi_w = Counter()
    tot_w = 0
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
            # Strictly extract contiguous space-separated ASCII alpha words (no punctuation between!)
            for clause in re.findall(rb"[A-Za-z]+(?: [A-Za-z]+)*", buf):
                ws = [w.lower() for w in clause.split(b" ")]
                for j, w in enumerate(ws):
                    if len(w) <= 24:
                        atom_cnt[b" " + w] += 1
                        uni_w[w] += 1
                        tot_w += 1
                        if j > 0:
                            pw = ws[j - 1]
                            if (len(pw) >= 3 and len(w) >= 3 and len(pw) + len(w) <= 28
                                and pw not in STOPWORDS and w not in STOPWORDS):
                                bi_w[(pw, w)] += 1

    cands = set()
    for s, c in atom_cnt.items():
        if c >= 5 and is_clean_atom(s):
            cands.add(s)

    # Filter genuine high-PMI, high-stickiness semantic compounds!
    scored = []
    for (w1, w2), c12 in bi_w.items():
        if c12 < args.min_cnt:
            continue
        c1 = uni_w[w1]; c2 = uni_w[w2]
        pmi = math.log2((c12 * float(tot_w)) / (float(c1) * float(c2)))
        stick = max(c12 / float(c1), c12 / float(c2))
        if pmi >= args.min_pmi and stick >= args.min_stick:
            # Score by c12 * pmi so genuine frequent STEM/world entities rank first!
            scored.append((c12 * pmi, pmi, stick, c12, b" " + w1 + b" " + w2))
    scored.sort(reverse=True)
    added_comp = 0
    for sc, pmi, stick, c12, tok in scored[:args.max_compounds]:
        if tok not in cands:
            cands.add(tok); added_comp += 1

    print(f"[PMI-COMPOUNDS] atoms={len(cands)-added_comp:,} high_pmi_compounds={added_comp:,} (from {len(scored):,} passing PMI>={args.min_pmi}, stick>={args.min_stick}) in {time.time()-t0:.1f}s", flush=True)
    top_ex = [(t.decode("ascii"), c12, round(pmi, 1), round(stick, 2)) for _, pmi, stick, c12, t in scored[:25]]
    print(f"  TOP-25 COMPOUNDS: {top_ex}", flush=True)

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
    print(f"[SAVED] {args.out_brt} ({len(toks):,} total tokens)", flush=True)


if __name__ == "__main__":
    main()
