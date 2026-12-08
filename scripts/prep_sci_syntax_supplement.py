"""Cross-platform Code + LaTeX + Math Syntax Supplement extractor & BRTOKN01 merger.

Extracts raw syntax-preserving lines from {arxiv, code, math, reasoning} WITHOUT stripping
brackets, braces, backslashes, or operators so Bre-Pair natively learns:
  - LaTeX idioms: \\begin{equation}, \\end{align}, \\frac{, \\mathbb{R}, \\left(, \\right), \\sum_{
  - Code idioms:  def __init__(self, self., for i in range(, return None, std::vector<, ):,  =
  - Math syntax:  f(x), = 0, **Solution:**, etc.
while strictly splitting standalone numbers onto newlines to preserve the single-digit (0..9) rule!
"""
import argparse
import re
import struct
import time
from pathlib import Path

DIGIT_RUN_RE = re.compile(rb"(?<![A-Za-z_])[0-9]+")


def extract_syntax_lines(sci_64gb_root: Path, out_file: Path, gb_map: dict[str, float]):
    t0 = time.time()
    tot_in = 0
    tot_out = 0
    with open(out_file, "wb", buffering=8 << 20) as fout:
        for dom, gb in gb_map.items():
            p = sci_64gb_root / "languages" / dom / "train" / "text.txt"
            if not p.exists():
                print(f"  [WARN] missing {p}", flush=True)
                continue
            cap = int(round(gb * 1_000_000_000))
            got_dom = 0
            with open(p, "rb") as fin:
                while got_dom < cap:
                    chunk = fin.read(min(16 << 20, cap - got_dom))
                    if not chunk:
                        break
                    got_dom += len(chunk)
                    tot_in += len(chunk)
                    # Preserve all LaTeX/code/math syntax; only break standalone digit runs + strip \r
                    cleaned = DIGIT_RUN_RE.sub(b"\n", chunk.replace(b"\r", b""))
                    # Collapse huge runs of empty lines
                    cleaned = cleaned.replace(b"\n\n\n", b"\n")
                    fout.write(cleaned)
                    tot_out += len(cleaned)
            print(f"  [{dom:9s}] read={got_dom/1e9:.2f} GB | cum_out={tot_out/1e9:.2f} GB ({time.time()-t0:.1f}s)", flush=True)
    print(f"[SYNTAX-PREP-DONE] in={tot_in/1e9:.2f} GB -> out={tot_out/1e9:.2f} GB in {time.time()-t0:.1f}s", flush=True)


def merge_brts(brt_paths: list[Path], out_brt: Path, max_len: int = 32):
    t0 = time.time()
    merged = [bytes([b]) for b in range(256)]
    seen = set(merged)
    for bp in brt_paths:
        with open(bp, "rb") as f:
            assert f.read(8) == b"BRTOKN01", f"Bad {bp}"
            n = struct.unpack("<I", f.read(4))[0]
            added = 0
            for _ in range(n):
                L, _ = struct.unpack("<IB", f.read(5))
                b = f.read(L)
                if 2 <= len(b) <= max_len and b not in seen:
                    seen.add(b)
                    merged.append(b)
                    added += 1
        print(f"  [MERGE] {bp.name}: +{added:,} unique -> total={len(merged):,}", flush=True)
    with open(out_brt, "wb") as fout:
        fout.write(b"BRTOKN01")
        fout.write(struct.pack("<I", len(merged)))
        for b in merged:
            fout.write(struct.pack("<IB", len(b), 0))
            fout.write(b)
    print(f"[MERGE-DONE] {out_brt}: {len(merged):,} total candidates in {time.time()-t0:.2f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sci-root", type=Path, default=Path(r"D:\corpus\sci_64gb_v1"))
    ap.add_argument("--out-txt", type=Path)
    ap.add_argument("--merge", nargs="+", type=Path)
    ap.add_argument("--out-brt", type=Path)
    args = ap.parse_args()

    if args.out_txt:
        extract_syntax_lines(
            args.sci_root, args.out_txt,
            {"code": 1.6, "arxiv": 1.6, "math": 1.2, "reasoning": 0.6},
        )
    if args.merge and args.out_brt:
        merge_brts(args.merge, args.out_brt, max_len=32)


if __name__ == "__main__":
    main()
