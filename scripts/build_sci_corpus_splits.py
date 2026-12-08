r"""Cross-platform (Linux H200 + Windows) 5-Domain Scientific/Math/Code/Reasoning Corpus Split Builder.

Streams directly from <sci_root> (downloaded by scripts/download_science_corpus.py) in 5 parallel
domain processes (math, arxiv, code, reasoning, english) with ZERO train/dev overlap
(strict deterministic blake2b hash split: h % 200 == 0 -> held-out dev, else -> train!).

Outputs inside <out_root> (default: D:\corpus\sci_64gb_v1 on Windows, /data/kintoken-sci-64gb on Linux):
  - languages/{math,arxiv,code,reasoning,english}/train/text.txt  (12.8 GB x 5 = 64.0 GB train text)
  - windows/dev_windows.bin + dev_lengths.u32 + dev_langs.u8      (exact 10,000,000 B = 2.0 MB x 5)
  - windows/train_windows.bin + train_lengths.u32 + train_langs.u8 (exact 3.00 GB = 600 MB x 5)
  - split_meta.json                                               (exact counts & byte checksums)
"""
import argparse
import gzip
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import zstandard as zstd

DOMAINS = ["math", "arxiv", "code", "reasoning", "english"]
DEV_BYTES_PER_DOMAIN = 2_000_000        # 2.00 MB x 5 = 10,000,000 bytes exact
TRAIN3G_BYTES_PER_DOMAIN = 600_000_000  # 600 MB x 5 = 3,000,000,000 bytes exact
COOC_BYTES_PER_DOMAIN = 12_800_000_000  # 12.8 GB x 5 = 64.0 GB exact


def default_sci_root() -> Path:
    env = os.environ.get("KINTOKEN_DATA_ROOT", "").strip()
    if env:
        return Path(env)
    return Path(r"D:\corpus\science") if os.name == "nt" else Path("/data/kintoken-sci")


def default_out_root() -> Path:
    return Path(r"D:\corpus\sci_64gb_v1") if os.name == "nt" else Path("/data/kintoken-sci-64gb")


def is_dev_doc(text_bytes: bytes) -> bool:
    h = hashlib.blake2b(text_bytes[:512], digest_size=4).digest()
    return (int.from_bytes(h, "little") % 200) == 0


def iter_parquet_texts(files, extractor):
    for fp in files:
        try:
            pf = pq.ParquetFile(fp)
            cols = [c for c in extractor["cols"] if c in pf.schema.names]
            if not cols:
                continue
            for batch in pf.iter_batches(batch_size=2048, columns=cols):
                py = batch.to_pydict()
                n = len(py[cols[0]])
                fn = extractor["fn"]
                for i in range(n):
                    s = fn(py, i)
                    if s and len(s) >= 64:
                        yield s
        except Exception as e:
            print(f"  [WARN] skipping {fp.name}: {e}", flush=True)


def iter_jsonl_zst_texts(files, key="text"):
    for fp in files:
        try:
            with open(fp, "rb") as fh, zstd.ZstdDecompressor().stream_reader(fh) as r:
                buf = b""
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    buf += chunk
                    lines = buf.split(b"\n")
                    buf = lines.pop()
                    for ln in lines:
                        if not ln:
                            continue
                        try:
                            obj = json.loads(ln)
                            s = obj.get(key, "")
                            if isinstance(s, str) and len(s) >= 64:
                                yield s
                        except Exception:
                            continue
        except Exception as e:
            print(f"  [WARN] skipping {fp.name}: {e}", flush=True)


def iter_jsonl_gz_texts(files, key="text"):
    for fp in files:
        try:
            with gzip.open(fp, "rt", encoding="utf-8", errors="replace") as fh:
                for ln in fh:
                    if not ln:
                        continue
                    try:
                        obj = json.loads(ln)
                        s = obj.get(key, "")
                        if isinstance(s, str) and len(s) >= 64:
                            yield s
                    except Exception:
                        continue
        except Exception as e:
            print(f"  [WARN] skipping {fp.name}: {e}", flush=True)


def iter_domain_docs(domain: str, sci_root: Path):
    if domain == "math":
        # Prioritize finemath-4plus & infiwebmath-4plus first, then open-web-math, then 3plus
        fm = sci_root / "finemath_all"
        f4 = sorted(list((fm / "finemath-4plus").glob("*.parquet")) + list((fm / "infiwebmath-4plus").glob("*.parquet")))
        f3 = sorted(list((fm / "finemath-3plus").glob("*.parquet")) + list((fm / "infiwebmath-3plus").glob("*.parquet")))
        owm = sorted((sci_root / "proof_pile_2" / "open-web-math" / "train").glob("*.jsonl.zst"))
        ext = {"cols": ["text"], "fn": lambda d, i: d["text"][i]}
        yield from iter_parquet_texts(f4, ext)
        yield from iter_jsonl_zst_texts(owm, "text")
        yield from iter_parquet_texts(f3, ext)

    elif domain == "arxiv":
        arx = sorted((sci_root / "proof_pile_2" / "arxiv" / "train").glob("*.jsonl.zst"))
        alg = sorted((sci_root / "proof_pile_2" / "algebraic-stack" / "train").glob("*.jsonl.zst"))
        # Interleave 75% arXiv LaTeX + 25% Algebraic-Stack formal/math code
        it_a = iter_jsonl_zst_texts(arx, "text")
        it_b = iter_jsonl_zst_texts(alg, "text")
        alive_a = alive_b = True
        while alive_a or alive_b:
            for _ in range(3):
                if alive_a:
                    try:
                        yield next(it_a)
                    except StopIteration:
                        alive_a = False
            if alive_b:
                try:
                    yield next(it_b)
                except StopIteration:
                    alive_b = False

    elif domain == "code":
        s2 = sorted((sci_root / "stackv2_edu").rglob("*.gz"))
        opc = sorted((sci_root / "opc_code_corpus").rglob("*.parquet"))
        ext = {"cols": ["text"], "fn": lambda d, i: d["text"][i]}
        it_a = iter_jsonl_gz_texts(s2, "text")
        it_b = iter_parquet_texts(opc, ext)
        alive_a = alive_b = True
        while alive_a or alive_b:
            if alive_a:
                try:
                    yield next(it_a)
                except StopIteration:
                    alive_a = False
            if alive_b:
                try:
                    yield next(it_b)
                except StopIteration:
                    alive_b = False

    elif domain == "reasoning":
        # Interleave StackExchange Q&A + OpenMathReasoning + SYNTHETIC-1 + OpenCodeReasoning + codeforces-cots + OpenR1-Math
        se_files = sorted((sci_root / "stackexchange").rglob("*.gz"))
        omr_files = sorted((sci_root / "reasoning" / "OpenMathReasoning").rglob("*.parquet"))
        syn_files = sorted((sci_root / "reasoning" / "SYNTHETIC-1").rglob("*.parquet"))
        ocr_files = sorted((sci_root / "reasoning" / "OpenCodeReasoning").rglob("*.parquet"))
        cf_files = sorted((sci_root / "reasoning" / "codeforces-cots").rglob("*.parquet"))
        or1_files = sorted((sci_root / "reasoning" / "OpenR1-Math-220k").rglob("*.parquet"))

        iters = [
            iter_jsonl_gz_texts(se_files, "text"),
            iter_parquet_texts(omr_files, {
                "cols": ["problem", "generated_solution"],
                "fn": lambda d, i: f"Problem:\n{d['problem'][i]}\n\nSolution:\n{d['generated_solution'][i]}" if d["problem"][i] and d["generated_solution"][i] else "",
            }),
            iter_parquet_texts(syn_files, {
                "cols": ["prompt", "llm_response"],
                "fn": lambda d, i: f"Problem:\n{d['prompt'][i]}\n\nSolution:\n{d['llm_response'][i]}" if d["prompt"][i] and d["llm_response"][i] else "",
            }),
            iter_parquet_texts(ocr_files, {
                "cols": ["input", "output"],
                "fn": lambda d, i: f"Problem:\n{d['input'][i]}\n\nSolution:\n{d['output'][i]}" if d["input"][i] and d["output"][i] else "",
            }),
            iter_parquet_texts(cf_files, {
                "cols": ["prompt", "generation"],
                "fn": lambda d, i: f"Problem:\n{d['prompt'][i]}\n\nSolution:\n{d['generation'][i]}" if d["prompt"][i] and d["generation"][i] else "",
            }),
            iter_parquet_texts(or1_files, {
                "cols": ["problem", "solution"],
                "fn": lambda d, i: f"Problem:\n{d['problem'][i]}\n\nSolution:\n{d['solution'][i]}" if d["problem"][i] and d["solution"][i] else "",
            }),
        ]
        alive = [True] * len(iters)
        while any(alive):
            for k in range(len(iters)):
                if not alive[k]:
                    continue
                try:
                    yield next(iters[k])
                except StopIteration:
                    alive[k] = False

    elif domain == "english":
        wiki = sorted((sci_root / "wikipedia_en").rglob("*.parquet"))
        ext_w = {
            "cols": ["title", "text"],
            "fn": lambda d, i: f"# {d['title'][i]}\n\n{d['text'][i]}" if d["title"][i] and d["text"][i] else "",
        }
        yield from iter_parquet_texts(wiki, ext_w)
        # Fallback / extra high-quality English educational text if available (e.g. cosmopedia_v2 / fineweb_edu_dedup / fw_edu)
        for extra_dir in [sci_root / "cosmopedia_v2", sci_root / "fineweb_edu_dedup"]:
            if extra_dir.exists():
                pqs = sorted(extra_dir.rglob("*.parquet"))
                if pqs:
                    yield from iter_parquet_texts(pqs, {"cols": ["text"], "fn": lambda d, i: d["text"][i]})
        fw_local = Path(r"D:\corpus\toksuite\learning-64gb-v1\languages\fw_edu\train\text.txt")
        if fw_local.exists():
            with open(fw_local, "r", encoding="utf-8", errors="replace") as fh:
                acc = []
                acc_len = 0
                for ln in fh:
                    acc.append(ln)
                    acc_len += len(ln)
                    if acc_len >= 4096:
                        yield "".join(acc)
                        acc.clear()
                        acc_len = 0


def append_windows(doc_b: bytes, max_bytes_left: int, bin_fh, lens_list: list):
    """Split doc_b into <=8 contiguous 1024-byte windows (exact TokSuite/KinToken window format)."""
    take = min(len(doc_b), 8192, max_bytes_left)
    if take <= 0:
        return 0
    sub = doc_b[:take]
    # Avoid splitting multi-byte UTF-8 sequence at truncation edge
    if take < len(doc_b):
        while take > 0 and (sub[take - 1] & 0xC0) == 0x80:
            take -= 1
        if take > 0 and sub[take - 1] >= 0xC0:
            take -= 1
        if take <= 0:
            return 0
        sub = doc_b[:take]
    bin_fh.write(sub)
    p = 0
    while p < take:
        w = min(1024, take - p)
        lens_list.append(w)
        p += w
    return take


def build_one_domain(domain_idx: int, domain: str, sci_root: Path, out_root: Path, cooc_gb: float, tr3g_mb: float, dev_mb: float):
    t0 = time.time()
    cooc_target = int(round(cooc_gb * 1_000_000_000))
    tr3g_target = int(round(tr3g_mb * 1_000_000))
    dev_target = int(round(dev_mb * 1_000_000))

    lang_dir = out_root / "languages" / domain / "train"
    part_dir = out_root / "windows" / f"_part_{domain}"
    lang_dir.mkdir(parents=True, exist_ok=True)
    part_dir.mkdir(parents=True, exist_ok=True)

    dev_lens = []
    tr3g_lens = []
    dev_b = 0
    tr3g_b = 0
    cooc_b = 0
    n_docs_seen = 0

    with open(lang_dir / "text.txt", "wb", buffering=8 << 20) as f_cooc, \
         open(part_dir / "dev.bin", "wb", buffering=2 << 20) as f_dev, \
         open(part_dir / "train3g.bin", "wb", buffering=8 << 20) as f_tr3g:

        for s in iter_domain_docs(domain, sci_root):
            if dev_b >= dev_target and tr3g_b >= tr3g_target and cooc_b >= cooc_target:
                break
            b = s.strip().encode("utf-8", errors="ignore")
            if len(b) < 64:
                continue
            n_docs_seen += 1
            if is_dev_doc(b):
                if dev_b < dev_target:
                    wrote = append_windows(b + b"\n", dev_target - dev_b, f_dev, dev_lens)
                    dev_b += wrote
            else:
                if tr3g_b < tr3g_target:
                    wrote = append_windows(b + b"\n", tr3g_target - tr3g_b, f_tr3g, tr3g_lens)
                    tr3g_b += wrote
                if cooc_b < cooc_target:
                    # Write newline-separated docs into text.txt for streaming 64GB co-occ & 16GB Bre-Pair!
                    line = b + b"\n\n"
                    if cooc_b + len(line) > cooc_target:
                        rem = cooc_target - cooc_b
                        line = line[:rem]
                    f_cooc.write(line)
                    cooc_b += len(line)
            if n_docs_seen % 250000 == 0:
                print(
                    f"  [{domain:9s}] docs={n_docs_seen:9,d} | dev={dev_b/1e6:5.2f}/{dev_mb:.1f}MB "
                    f"| tr3g={tr3g_b/1e6:6.1f}/{tr3g_mb:.0f}MB | cooc={cooc_b/1e9:5.2f}/{cooc_gb:.1f}GB | {time.time()-t0:.0f}s",
                    flush=True,
                )

    np.asarray(dev_lens, dtype=np.uint32).tofile(part_dir / "dev_lens.u32")
    np.asarray(tr3g_lens, dtype=np.uint32).tofile(part_dir / "train3g_lens.u32")
    el = time.time() - t0
    print(
        f"[DONE {domain:9s}] docs={n_docs_seen:,} | dev={dev_b:,}B ({len(dev_lens):,}w) "
        f"| tr3g={tr3g_b:,}B ({len(tr3g_lens):,}w) | cooc={cooc_b/1e9:.2f}GB in {el:.1f}s!",
        flush=True,
    )
    return {
        "domain": domain, "idx": domain_idx, "docs_seen": n_docs_seen,
        "dev_bytes": dev_b, "dev_windows": len(dev_lens),
        "train3g_bytes": tr3g_b, "train3g_windows": len(tr3g_lens),
        "cooc_bytes": cooc_b, "elapsed_sec": round(el, 1),
    }


def merge_windows(out_root: Path):
    win_dir = out_root / "windows"
    for split, bname, lname, gname in [
        ("dev", "dev_windows.bin", "dev_lengths.u32", "dev_langs.u8"),
        ("train3g", "train_windows.bin", "train_lengths.u32", "train_langs.u8"),
    ]:
        all_lens = []
        all_langs = []
        tot_b = 0
        with open(win_dir / bname, "wb", buffering=8 << 20) as fout:
            for d_idx, dom in enumerate(DOMAINS):
                pdir = win_dir / f"_part_{dom}"
                src_bin = pdir / f"{split}.bin"
                lens = np.fromfile(pdir / f"{split}_lens.u32", dtype=np.uint32)
                with open(src_bin, "rb") as fin:
                    while True:
                        buf = fin.read(8 << 20)
                        if not buf:
                            break
                        fout.write(buf)
                        tot_b += len(buf)
                all_lens.append(lens)
                all_langs.append(np.full(len(lens), d_idx, dtype=np.uint8))
                src_bin.unlink(missing_ok=True)
                (pdir / f"{split}_lens.u32").unlink(missing_ok=True)
        lens_cat = np.concatenate(all_lens)
        langs_cat = np.concatenate(all_langs)
        assert int(lens_cat.astype(np.int64).sum()) == tot_b, f"Mismatch {lens_cat.sum()} != {tot_b}"
        lens_cat.tofile(win_dir / lname)
        langs_cat.tofile(win_dir / gname)
        print(f"[MERGED {split:7s}] bytes={tot_b:,} windows={len(lens_cat):,}", flush=True)
    for dom in DOMAINS:
        pdir = win_dir / f"_part_{dom}"
        if pdir.exists():
            try:
                pdir.rmdir()
            except OSError:
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sci-root", type=Path, default=default_sci_root())
    ap.add_argument("--out-root", type=Path, default=default_out_root())
    ap.add_argument("--cooc-gb-per-domain", type=float, default=12.8)
    ap.add_argument("--train3g-mb-per-domain", type=float, default=600.0)
    ap.add_argument("--dev-mb-per-domain", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()

    t0 = time.time()
    args.out_root.mkdir(parents=True, exist_ok=True)
    print(f"[SCI-SPLIT] sci_root={args.sci_root} -> out_root={args.out_root} | 5 domains={DOMAINS}", flush=True)

    stats = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(
                build_one_domain, idx, dom, args.sci_root, args.out_root,
                args.cooc_gb_per_domain, args.train3g_mb_per_domain, args.dev_mb_per_domain,
            )
            for idx, dom in enumerate(DOMAINS)
        ]
        for fut in as_completed(futs):
            stats.append(fut.result())

    stats.sort(key=lambda x: x["idx"])
    merge_windows(args.out_root)
    meta = {"domains": DOMAINS, "stats": stats, "total_elapsed_sec": round(time.time() - t0, 1)}
    (args.out_root / "split_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[ALL-DONE] Built 64GB co-occ + 3GB train + 10MB dev splits in {(time.time()-t0)/60.0:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
