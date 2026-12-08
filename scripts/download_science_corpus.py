r"""Resumable, disk-safe downloader for the KinToken-Reason (Reasoning + Math + Coding + Core STEM) Corpus.

All HuggingFace Hub cache & downloads stay strictly on D:\corpus\science (never filling C:\).
Uses hf_xet multi-stream accelerated downloads when installed.

Stages:
  stage1 (~640 GB compressed -> ~1.9 TB raw text — Reasoning, Math & Coding FIRST, zero PubMed bloat):
    [Reasoning / CoT / SFT — ~114 GB compressed]
    - open-thoughts/OpenThoughts-114k, bespokelabs/Bespoke-Stratos-17k, AI-MO/NuminaMath-CoT,
      allenai/tulu-3-sft-mixture, GeneralReasoning/GeneralThought-430K, allenai/SciRIFF
    - open-r1/OpenR1-Math-220k          (12.7 GB: verified math reasoning traces)
    - open-r1/codeforces-cots           (9.7 GB: competitive programming reasoning traces)
    - nvidia/OpenCodeReasoning          (9.7 GB: verified coding reasoning traces)
    - PrimeIntellect/SYNTHETIC-1        (26.4 GB: verified R1 math/code/science reasoning)
    - nvidia/OpenMathReasoning          (49.5 GB: verified AIMO-grade math CoT + TIR)
    [Core Pretraining Math, Code & STEM Q&A — ~500 GB compressed]
    - wikimedia/wikipedia               (11.6 GB: English Wikipedia 20231101.en)
    - HuggingFaceTB/stack-edu           (17.5 GB: curated educational code)
    - common-pile/stackexchange         (39.2 GB: StackOverflow, Math.SE, Physics.SE, CS.SE)
    - EleutherAI/proof-pile-2           (51.1 GB: arXiv LaTeX, OpenWebMath, Algebraic-Stack)
    - common-pile/stackv2_edu_filtered  (83.0 GB: clean educational Python/C++/Rust/CUDA/systems code)
    - HuggingFaceTB/finemath            (149.5 GB: finemath-4plus/3plus + infiwebmath-4plus/3plus)
    - OpenCoder-LLM/opc-fineweb-code-corpus (148.0 GB: high-grade code + algorithm/CS web corpus)

  stage2 (~793 GB compressed -> ~1.9 TB additional STEM papers, textbooks & edu backbone):
    - allenai/peS2o                     (119.9 GB: Semantic Scholar v3 STEM papers)
    - HuggingFaceTB/smollm-corpus       (122.4 GB cosmopedia-v2 textbooks + 550.1 GB fineweb-edu-dedup)
"""
import argparse
import os
import time
from pathlib import Path

DEFAULT_ROOT = Path(r"D:\corpus\science")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--stage", choices=["stage1", "stage2", "all", "reasoning"], default="stage1")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", type=str, default="", help="Optional comma-separated job names to run")
    return ap.parse_args()


STAGE1_JOBS = [
    # --- High-Signal Verified Reasoning, Math & Code CoT / SFT (~114 GB) ---
    ("sft/Bespoke-Stratos-17k", "bespokelabs/Bespoke-Stratos-17k", None),
    ("sft/SciRIFF", "allenai/SciRIFF", None),
    ("sft/OpenThoughts-114k", "open-thoughts/OpenThoughts-114k", None),
    ("sft/NuminaMath-CoT", "AI-MO/NuminaMath-CoT", None),
    ("sft/GeneralThought-430K", "GeneralReasoning/GeneralThought-430K", None),
    ("sft/tulu-3-sft-mixture", "allenai/tulu-3-sft-mixture", None),
    ("reasoning/codeforces-cots", "open-r1/codeforces-cots", None),
    ("reasoning/OpenCodeReasoning", "nvidia/OpenCodeReasoning", None),
    ("reasoning/OpenR1-Math-220k", "open-r1/OpenR1-Math-220k", None),
    ("reasoning/SYNTHETIC-1", "PrimeIntellect/SYNTHETIC-1", None),
    ("reasoning/OpenMathReasoning", "nvidia/OpenMathReasoning", None),
    # --- Core Pretraining: Coding, Math, Formal Proofs & Technical Q&A (~500 GB) ---
    ("wikipedia_en", "wikimedia/wikipedia", ["20231101.en/*"]),
    ("stack_edu", "HuggingFaceTB/stack-edu", None),
    ("stackexchange", "common-pile/stackexchange", None),
    ("proof_pile_2", "EleutherAI/proof-pile-2", ["arxiv/*", "open-web-math/*", "algebraic-stack/*"]),
    ("stackv2_edu", "common-pile/stackv2_edu_filtered", None),
    ("finemath_all", "HuggingFaceTB/finemath", ["finemath-4plus/*", "infiwebmath-4plus/*", "finemath-3plus/*", "infiwebmath-3plus/*"]),
    ("opc_code_corpus", "OpenCoder-LLM/opc-fineweb-code-corpus", None),
]

STAGE2_JOBS = [
    ("pes2o_v3", "allenai/peS2o", ["data/v3/*"]),
    ("cosmopedia_v2", "HuggingFaceTB/smollm-corpus", ["cosmopedia-v2/*"]),
    ("fineweb_edu_dedup", "HuggingFaceTB/smollm-corpus", ["fineweb-edu-dedup/*"]),
]


def main():
    args = parse_args()
    root = args.root
    cache_dir = root / "_hf_cache"
    root.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HF_HUB_CACHE"] = str(cache_dir / "hub")
    os.environ["HF_XET_CACHE"] = str(cache_dir / "xet")
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

    from huggingface_hub import snapshot_download

    if args.stage == "reasoning":
        jobs = [j for j in STAGE1_JOBS if j[0].startswith(("sft/", "reasoning/"))]
    elif args.stage == "stage1":
        jobs = STAGE1_JOBS
    elif args.stage == "stage2":
        jobs = STAGE2_JOBS
    else:
        jobs = STAGE1_JOBS + STAGE2_JOBS

    if args.only.strip():
        want = {x.strip() for x in args.only.split(",") if x.strip()}
        jobs = [j for j in jobs if j[0] in want]

    print(f"[SCI-DL] root={root} | cache={cache_dir} | workers={args.workers} | jobs={len(jobs)}", flush=True)
    t_all = time.time()
    for idx, (subdir, repo_id, patterns) in enumerate(jobs, 1):
        out_dir = root / subdir
        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        print(f"\n[{idx}/{len(jobs)}] Downloading {repo_id} (patterns={patterns}) -> {out_dir} ...", flush=True)
        for attempt in range(1, 6):
            try:
                snapshot_download(
                    repo_id=repo_id,
                    repo_type="dataset",
                    local_dir=str(out_dir),
                    allow_patterns=patterns,
                    max_workers=args.workers,
                )
                break
            except Exception as e:
                print(f"  [WARN] attempt {attempt}/5 failed for {repo_id}: {e}", flush=True)
                if attempt == 5:
                    raise
                time.sleep(15 * attempt)
        tot_b = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file())
        el = time.time() - t0
        print(f"  [DONE] {subdir}: {tot_b / 1e9:.2f} GB on disk in {el / 60.0:.1f} min", flush=True)

    print(f"\n[ALL-DONE] Finished {len(jobs)} jobs in {(time.time() - t_all) / 60.0:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
