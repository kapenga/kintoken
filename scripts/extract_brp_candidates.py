"""Fast 2-second extractor: reads all learned grammar rules directly from a BRPAIR01 (.brp) archive
and writes clean deduplicated UTF-8 candidates (stripping EOF/newlines) to a BRTOKN01 (.brt) file
ready for exact Option-B Multi-Word Viterbi EM pruning (build_sci_orthofactor).
"""
import argparse
import struct
import time
from pathlib import Path

BASE_SYMBOLS = 257
EOF_SYM = 256


def symbol_width(n_syms: int) -> int:
    return max(1, (n_syms - 1).bit_length())


def extract_brp_to_brt(brp_path: Path, out_brt: Path, max_len: int = 32):
    t0 = time.time()
    with open(brp_path, "rb") as f:
        magic = f.read(8)
        assert magic == b"BRPAIR01", f"Not BRPAIR01: {magic!r}"
        input_bytes, field_count, rule_count, block_count, rule_bits = struct.unpack("<QQIIQ", f.read(32))
        rule_bytes = f.read((rule_bits + 7) // 8)

    print(f"[BRP] {brp_path.name}: input={input_bytes/1e9:.2f}GB fields={field_count:,} rules={rule_count:,} dict={len(rule_bytes)/1e6:.2f}MB", flush=True)

    # Decode bit-packed (left, right) rules using fast int-slice bit reader!
    # Python big-int bit slicing is slow; read 8 bytes at a time via int.from_bytes!
    buf = rule_bytes + b"\x00" * 8
    bit_at = 0
    expansions = [bytes([b]) for b in range(256)] + [b""]  # 256 = EOF -> empty!
    expansions_extend = expansions.append
    n_over = 0

    for i in range(rule_count):
        w = symbol_width(BASE_SYMBOLS + i)
        mask = (1 << w) - 1
        byte_pos = bit_at >> 3
        bit_off = bit_at & 7
        val = int.from_bytes(buf[byte_pos:byte_pos + 8], "little") >> bit_off
        left = val & mask
        bit_at += w

        byte_pos = bit_at >> 3
        bit_off = bit_at & 7
        val = int.from_bytes(buf[byte_pos:byte_pos + 8], "little") >> bit_off
        right = val & mask
        bit_at += w

        lb = expansions[left]
        rb = expansions[right]
        if lb is None or rb is None or len(lb) + len(rb) > max_len + 2:
            expansions_extend(None)
            n_over += 1
        else:
            expansions_extend(lb + rb)

    assert bit_at == rule_bits, f"bit mismatch: {bit_at} != {rule_bits}"

    # Clean, deduplicate, strip \n/\r, keep bytes 0..255 + all valid UTF-8 candidates!
    clean = [bytes([b]) for b in range(256)]
    seen = set(clean)
    n_multiword = 0
    n_latex = 0
    samples_mw = []
    samples_lx = []
    for raw in expansions[BASE_SYMBOLS:]:
        if raw is None:
            continue
        if b"\n" in raw or b"\r" in raw:
            raw = raw.replace(b"\n", b"").replace(b"\r", b"")
        if len(raw) < 2 or len(raw) > max_len or raw in seen:
            continue
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        seen.add(raw)
        clean.append(raw)
        if raw.startswith(b" ") and b" " in raw[1:] and any(97 <= c <= 122 for c in raw):
            n_multiword += 1
            if len(samples_mw) < 16:
                samples_mw.append(raw.decode("utf-8"))
        elif raw.startswith(b"\\") and len(raw) >= 3:
            n_latex += 1
            if len(samples_lx) < 12:
                samples_lx.append(raw.decode("utf-8"))

    with open(out_brt, "wb") as fout:
        fout.write(b"BRTOKN01")
        fout.write(struct.pack("<I", len(clean)))
        for b in clean:
            fout.write(struct.pack("<IB", len(b), 0))
            fout.write(b)

    print(
        f"[BRT-READY] {out_brt}: {len(clean):,} unique valid UTF-8 candidates (skipped >{max_len}B: {n_over:,}) "
        f"| multi-word={n_multiword:,} latex={n_latex:,} in {time.time()-t0:.2f}s!",
        flush=True,
    )
    print(f"  Sample multi-word tokens: {samples_mw}", flush=True)
    print(f"  Sample LaTeX tokens     : {samples_lx}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("brp", type=Path)
    ap.add_argument("out_brt", type=Path)
    ap.add_argument("--max-len", type=int, default=32)
    args = ap.parse_args()
    extract_brp_to_brt(args.brp, args.out_brt, max_len=args.max_len)
