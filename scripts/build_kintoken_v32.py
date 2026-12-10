"""Reproducible End-to-End KinToken v3.2 (128K -> 8K) Builder (Cross-Platform: Linux & Windows).

Runs the entire 3-Pillar-compliant KinToken v3.2 pipeline on ANY multi-domain or multilingual corpus
(e.g. 5-domain STEM or 5-language TokSuite) with zero hardcoded dataset paths:
  Step 0: Compile the 3 C++20 OpenMP engines (g++ on Linux, MSVC cl on Windows) into <bin-dir>.
  Step 1: Stratified >=15 GB candidate & High-PMI 2/3/4-word semantic compound discovery.
  Step 2: 5-stage Boundary-Pure Option-B OrthoFactor EM pruning -> V=131,072 + 100.000% lossless dev
          byte-for-byte verification + train3gb encoding (with strict train/dev parity!).
  Step 3: Mandatory Pillar-1 Suffix-Array Parsing Stability Gate (LCP>=12 & Hard DiffLeft).
  Step 4: >=25 GB 8K-anchor streaming co-occurrence (--boundary-pure) + geom_flat.pt.
  Step 5: Type- & script-pure Spherical K-Means 8K Core Concept cut (PPMI-SVD or full W2V showdown)
          with automatic n_sing sweep -> cut_winner.pt + extras_emb_*.pt.

Example (5-Domain STEM):
  python -u scripts/build_kintoken_v32.py \
    --lang-root /data/sci_64gb_v1/languages \
    --win-dir   /data/sci_64gb_v1/windows \
    --out-dir   /data/showdown/sci_v32_128k \
    --domains   math,arxiv,code,reasoning,english \
    --vocab-size 131072 --concepts 8192 --min-comp-ndom 2

Example (5-Language TokSuite):
  python -u scripts/build_kintoken_v32.py \
    --lang-root /data/toksuite/learning-64gb-v1/languages \
    --win-dir   /data/toksuite/windows \
    --out-dir   /data/showdown/toksuite_v32_128k \
    --domains   fw_edu,ita_Latn,tur_Latn,fas_Arab,cmn_Hani \
    --vocab-size 131072 --concepts 8192 --min-comp-ndom 1
"""
import argparse
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parent.parent


def run_cmd(cmd: list[str], env=None, shell: bool = False):
    print(f"\n[RUN] {' '.join(cmd) if isinstance(cmd, list) else cmd}", flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True, env=env, shell=shell)
    print(f"[OK] finished in {time.time() - t0:.1f}s", flush=True)


def find_vcvars64() -> Path | None:
    candidates = [
        Path(r"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def compile_tools(bin_dir: Path, force: bool = False) -> dict[str, Path]:
    bin_dir.mkdir(parents=True, exist_ok=True)
    is_win = (platform.system() == "Windows")
    ext = ".exe" if is_win else ""
    sources = {
        "discover": REPO_ROOT / "tokenizer" / "discover_sci_candidates_15gb.cpp",
        "ortho": REPO_ROOT / "tokenizer" / "build_sci_orthofactor.cpp",
        "cooc": REPO_ROOT / "geometry" / "build_sci_cooc_64gb.cpp",
    }
    bins = {k: bin_dir / f"{src.stem}{ext}" for k, src in sources.items()}

    need_build = force or any(
        (not b.exists()) or (b.stat().st_mtime < sources[k].stat().st_mtime)
        for k, b in bins.items()
    )
    if not need_build:
        print(f"[BUILD] All 3 C++20 binaries up-to-date in {bin_dir}", flush=True)
        return bins

    if is_win:
        vcvars = find_vcvars64()
        if vcvars is None:
            raise RuntimeError("Could not find Visual Studio vcvars64.bat to compile C++20 tools.")
        bat = bin_dir / "_compile_kintoken_v32.bat"
        lines = ["@echo off", f'call "{vcvars}" >nul']
        for k, src in sources.items():
            out_exe = bins[k]
            lines.append(
                f'cl /nologo /O2 /arch:AVX2 /EHsc /openmp /std:c++20 "{src}" /Fo:"{bin_dir / (src.stem + ".obj")}" /Fe:"{out_exe}" || exit /b 1'
            )
        bat.write_text("\r\n".join(lines) + "\r\n", encoding="ascii")
        run_cmd(["cmd", "/c", str(bat)])
    else:
        cxx = shutil.which("g++") or shutil.which("clang++")
        if not cxx:
            raise RuntimeError("No g++/clang++ found on PATH.")
        for k, src in sources.items():
            run_cmd([cxx, "-O3", "-std=c++20", "-fopenmp", "-pthread", str(src), "-o", str(bins[k])])
    return bins


def main():
    ap = argparse.ArgumentParser(description="End-to-end KinToken v3.2 (128K -> 8K) reproducible builder")
    ap.add_argument("--lang-root", type=Path, required=True, help="Directory with <domain>/train/text.txt")
    ap.add_argument("--win-dir", type=Path, required=True, help="Directory with {train,dev}_windows.bin, _lengths.u32, _langs.u8")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for vocab, encoded data, cooc & 8K cut")
    ap.add_argument("--bin-dir", type=Path, default=None, help="Directory for compiled C++20 binaries (default: <out-dir>/bin)")
    ap.add_argument("--domains", type=str, default="math,arxiv,code,reasoning,english", help="Comma-separated domain/language names")
    ap.add_argument("--vocab-size", type=int, default=131072, help="Target vocabulary size V (default: 131072 = 128K)")
    ap.add_argument("--concepts", type=int, default=8192, help="Target Core Concept count C (default: 8192 = 8K)")
    ap.add_argument("--max-k", type=int, default=64, help="Max leaves per Ward/Spherical concept cluster")
    ap.add_argument("--discover-gb-per-dom", type=float, default=3.0, help="GB per domain for candidate discovery (>=15 GB total)")
    ap.add_argument("--cooc-gb-per-dom", type=float, default=5.0, help="GB per domain for co-occurrence geometry (>=25 GB total)")
    ap.add_argument("--dump-w2v-gb-per-dom", type=float, default=0.0, help="GB per domain to dump w2v_stream_toks.u32 (0 for pure PPMI-SVD)")
    ap.add_argument("--seed-subword-brt", type=str, default="none", help="Optional prior Bre-Pair vocab.brt for lowercase subword seeding")
    ap.add_argument("--min-comp-ndom", type=int, default=2, help="Min domains for 2W High-PMI compounds (2 for English STEM, 1 for multilingual)")
    ap.add_argument("--algos", type=str, default="ppmi_svd", help="Comma-separated embedding algos for bench_w2v_embeddings.py")
    ap.add_argument("--n-sing", type=int, default=2500, help="Initial singleton count for C=8K")
    ap.add_argument("--sweep-nsing", type=str, default="2000,2500,3500,4500", help="Singleton sweep values for O1_TOTAL selection")
    ap.add_argument("--cpu-only-cut", action="store_true", help="Force CPU-only for PPMI-SVD/cut step (leaves GPU untouched)")
    ap.add_argument("--skip-existing", action="store_true", help="Skip steps whose output artifacts already exist")
    ap.add_argument("--recompile", action="store_true", help="Force recompilation of C++20 tools")
    args = ap.parse_args()

    t_start = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bin_dir = args.bin_dir or (args.out_dir / "bin")
    py = sys.executable

    print("========================================================================", flush=True)
    print(f"[KINTOKEN v3.2 PIPELINE] V={args.vocab_size:,} -> C={args.concepts:,} | domains={args.domains}", flush=True)
    print(f"  lang_root = {args.lang_root}", flush=True)
    print(f"  win_dir   = {args.win_dir}", flush=True)
    print(f"  out_dir   = {args.out_dir}", flush=True)
    print("========================================================================", flush=True)

    # Step 0: Compile C++20 engines
    bins = compile_tools(bin_dir, force=args.recompile)

    # Step 1: Stratified >=15 GB Candidate & High-PMI 2/3/4-Word Compound Discovery
    cand_brt = args.out_dir / "candidates.brt"
    if not (args.skip_existing and cand_brt.exists()):
        run_cmd([
            str(bins["discover"]),
            str(args.lang_root),
            str(cand_brt),
            str(args.discover_gb_per_dom),
            args.seed_subword_brt,
            "--domains", args.domains,
            "--min-comp-ndom", str(args.min_comp_ndom),
        ])

    # Step 2: Boundary-Pure Option-B EM Pruning + 100.000% Lossless Dev + 3 GB Train Encoding
    vocab_brt = args.out_dir / "vocab.brt"
    tr_toks = args.out_dir / "train3gb_toks.u32"
    if not (args.skip_existing and vocab_brt.exists() and tr_toks.exists()):
        run_cmd([
            str(bins["ortho"]),
            str(args.out_dir),
            str(args.win_dir),
            str(args.vocab_size),
            "--boundary-pure",
            "--domains", args.domains,
        ])

    # Step 3: Mandatory Pillar-1 Suffix-Array Stability Release Gate
    run_cmd([
        py, "-u", str(REPO_ROOT / "scripts" / "eval_suffix_stability.py"),
        "--dir", str(args.out_dir),
        "--win-dir", str(args.win_dir),
        "--domains", args.domains,
        "--kind", "kt",
    ])

    # Step 4: >=25 GB Co-Occurrence Streaming (--boundary-pure) + geom_flat.pt
    cooc_indptr = args.out_dir / "cooc64g_indptr.u64"
    if not (args.skip_existing and cooc_indptr.exists()):
        run_cmd([
            str(bins["cooc"]),
            str(args.out_dir),
            str(args.lang_root),
            str(args.dump_w2v_gb_per_dom),
            "cooc64g",
            str(args.cooc_gb_per_dom),
            "--boundary-pure",
            "--domains", args.domains,
        ])
    geom_pt = args.out_dir / "geom_flat.pt"
    torch.save({"V": args.vocab_size, "N_INT": args.vocab_size - 1}, geom_pt)
    print(f"[SAVED] {geom_pt} (V={args.vocab_size:,})", flush=True)

    # Step 5: Distributional Embedding & 8K Core Concept Cut (O1_TOTAL Selection)
    env_cut = os.environ.copy()
    if args.cpu_only_cut:
        env_cut["CUDA_VISIBLE_DEVICES"] = ""
    run_cmd([
        py, "-u", str(REPO_ROOT / "geometry" / "bench_w2v_embeddings.py"),
        "--dir", str(args.out_dir),
        "--algos", args.algos,
        "--C", str(args.concepts),
        "--max-k", str(args.max_k),
        "--n-sing", str(args.n_sing),
        "--sweep-nsing", args.sweep_nsing,
    ], env=env_cut)

    # Compute exact byte-matched step counts for 375 MB and 1.00 GB training!
    n_tr_toks = tr_toks.stat().st_size // 4
    tr_lens = np.fromfile(args.win_dir / "train_lengths.u32", dtype=np.uint32)
    tr_raw_bytes = int(tr_lens.astype(np.int64).sum())
    b_per_tok = tr_raw_bytes / max(n_tr_toks, 1)
    tok_per_step = 8 * 6 * 512  # batch=8, grad_accum=6, seq_len=512 = 24,576 tok/step
    steps_375m = int(round(375_000_000 / (b_per_tok * tok_per_step)))
    steps_1gb = int(round(1_000_000_000 / (b_per_tok * tok_per_step)))

    print("\n========================================================================", flush=True)
    print(f"[KINTOKEN v3.2 COMPLETE in {(time.time() - t_start)/60:.1f} min!]", flush=True)
    print(f"  Output dir : {args.out_dir}", flush=True)
    print(f"  Train B/tok: {b_per_tok:.4f} ({n_tr_toks:,} toks / {tr_raw_bytes:,} bytes)", flush=True)
    print(f"  Winning cut: {args.out_dir / 'cut_winner.pt'}", flush=True)
    print(f"  Exact steps (24,576 tok/step): 375MB={steps_375m} | 1.00GB={steps_1gb}", flush=True)
    print("\nReady-to-run LLM training command (1.00 GB):", flush=True)
    print(
        f"  python -u model/ward_cluster_lm.py --tag kintoken_v32_{args.out_dir.name} "
        f"--data-dir {args.out_dir} --out-dir runs/kintoken_v32_{args.out_dir.name} "
        f"--brt vocab.brt --geom geom_flat.pt --cut cut_winner.pt --extras extras_emb_ppmi_svd.pt "
        f"--d-model 640 --n-layers 12 --n-heads 10 --d-leaf 256 --leaf-rank 64 --tok-in-rank 64 "
        f"--modern-backbone --use-moe --moe-experts 8 --moe-topk 2 --no-ward-moe-prior "
        f"--ortho-factor --fast-ortho-head --untie-concept-head --tie-tok-id --drop-wsum "
        f"--engram-v3 --engram-ortho --engram-layers 0,3,7 --engram-scale 0.75 --engram-dropout 0.12 "
        f"--in-doc-copy --super-mtp 2 --super-mtp-weight 0.15 --use-muon --muon-lr 0.0025 --lr 0.002 "
        f"--batch-size 8 --grad-accum 6 --seq-len 512 --max-steps {steps_1gb} --total-schedule-steps {steps_1gb} "
        f"--eval-steps {steps_375m},{int(round(steps_1gb*0.75))},{steps_1gb} --domain-names {args.domains}",
        flush=True,
    )
    print("========================================================================", flush=True)


if __name__ == "__main__":
    main()
