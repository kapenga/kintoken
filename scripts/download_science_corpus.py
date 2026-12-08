"""Resumable, disk-safe downloader for the KinToken-Sci English Scientific Corpus.

All HuggingFace Hub cache & downloads stay strictly on D:\corpus\science (never filling C:\).
Uses hf_xet multi-stream accelerated downloads when installed.

Stages:
  stage1 (~352 GB compressed -> ~1.05 TB raw text):
    - EleutherAI/proof-pile-2          (51.1 GB: arXiv LaTeX, OpenWebMath, Algebraic-Stack)
    - common-pile/pubmed               (45.3 GB: PubMed Central Open Access full-text papers)
    - HuggingFaceTB/finemath           (37.6 GB: finemath-4plus + infiwebmath-4plus)
    - wikimedia/wikipedia              (11.6 GB: English Wikipedia 20231101.en)
    - allenai/peS2o                    (119.9 GB: Semantic Scholar / S2ORC v3 full-text papers)
    - common-pile/stackv2_edu_filtered (83.0 GB: clean educational STEM/systems code)
    - Scientific SFT/Reasoning         (~4.0 GB: SciRIFF, OpenThoughts-114k, NuminaMath-CoT, Tulu-3)
  stage2 (~673 GB compressed -> ~1.5 TB raw text):
    - HuggingFaceTB/smollm-corpus      (122.4 GB cosmopedia-v2 + 550.1 GB fineweb-edu-dedup)
"""
import argparse
import os
import sys
import time
from pathlib import Path

# Redirect HF cache onto the target drive BEFORE importing huggingface_hub
DEFAULT_ROOT = Path(r"D:\corpus\science")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--stage", choices=["stage1", "stage2", "all", "sft"], default="stage1")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", type=str, default="", help="Optional comma-separated job names to run")
    return ap.parse_args()


STAGE1_JOBS = [
    # (local_subdir, repo_id, allow_patterns)
    ("sft/SciRIFF", "allenai/SciRIFF", None),
    ("sft/OpenThoughts-114k", "open-thoughts/OpenThoughts-114k", None),
    ("sft/NuminaMath-CoT", "AI-MO/NuminaMath-CoT", None),
    ("sft/tulu-3-sft-mixture", "allenai/tulu-3-sft-mixture", None),
    ("wikipedia_en", "wikimedia/wikipedia", ["20231101.en/*"]),
    ("finemath_4plus", "HuggingFaceTB/finemath", ["finemath-4plus/*", "infiwebmath-4plus/*"]),
    ("proof_pile_2", "EleutherAI/proof-pile-2", ["arxiv/*", "open-web-math/*", "algebraic-stack/*"]),
    ("pubmed_oa", "common-pile/pubmed", None),
    ("stackv2_edu", "common-pile/stackv2_edu_filtered", None),
    ("pes2o_v3", "allenai/peS2o", ["data/v3/*"]),
]

STAGE2_JOBS = [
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

    if args.stage == "sft":
        jobs = [j for j in STAGE1_JOBS if j[0].startswith("sft/")]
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
        # Compute local dir size
        tot_b = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file())
        el = time.time() - t0
        print(f"  [DONE] {subdir}: {tot_b / 1e9:.2f} GB on disk in {el / 60.0:.1f} min", flush=True)

    print(f"\n[ALL-DONE] Finished {len(jobs)} jobs in {(time.time() - t_all) / 60.0:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
