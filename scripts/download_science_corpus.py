r"""Cross-platform (Linux H200 + Windows), corporate-friendly, resumable downloader
for the KinToken-Reason (Reasoning + Math + Coding + Core STEM) Corpus.

Features:
  - 100% portable across Linux (e.g. 8xH200 server) and Windows (no hardcoded D:\ required).
  - Keeps ALL HuggingFace Hub & Xet caches strictly inside <root>/_hf_cache (never fills / or C:\).
  - Respects corporate HTTPS_PROXY / HTTP_PROXY / HF_TOKEN / HF_ENDPOINT automatically.
  - Supports --stage (reasoning | stage1 | stage2 | all), --only, --skip, and --verify.
  - Writes <root>/manifest.json with exact file counts and byte sizes for reproducibility.

Quickstart on Linux (e.g. Curaçao 8xH200 server):
  pip install -r scripts/requirements-sci.txt
  python -u scripts/download_science_corpus.py --root /data/kintoken-sci --stage stage1 --workers 8
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path


def default_root() -> Path:
    env_root = os.environ.get("KINTOKEN_DATA_ROOT", "").strip()
    if env_root:
        return Path(env_root)
    return Path(r"D:\corpus\science") if os.name == "nt" else Path("/data/kintoken-sci")


def parse_args():
    ap = argparse.ArgumentParser(description="Download KinToken-Reason scientific/math/code corpus.")
    ap.add_argument("--root", type=Path, default=default_root(), help="Target directory on fast NVMe/data volume")
    ap.add_argument("--stage", choices=["stage1", "stage2", "all", "reasoning"], default="stage1")
    ap.add_argument("--workers", type=int, default=8, help="Concurrent file download workers (reduce to 4 on strict proxies)")
    ap.add_argument("--max-retries", type=int, default=6)
    ap.add_argument("--only", type=str, default="", help="Comma-separated subdir names to download exclusively")
    ap.add_argument("--skip", type=str, default="", help="Comma-separated subdir names to skip")
    ap.add_argument("--verify", action="store_true", help="Only audit local files & write manifest.json without downloading")
    return ap.parse_args()


# All repositories below are verified open-access (gated=False, zero manual approval needed).
STAGE1_JOBS = [
    # --- High-Signal Verified Reasoning, Math & Code CoT / SFT (~114 GB compressed) ---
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
    # --- Core Pretraining: Coding, Math, Formal Proofs & Technical Q&A (~500 GB compressed) ---
    ("wikipedia_en", "wikimedia/wikipedia", ["20231101.en/*"]),
    ("stack_edu", "HuggingFaceTB/stack-edu", None),
    ("stackexchange", "common-pile/stackexchange", None),
    ("proof_pile_2", "EleutherAI/proof-pile-2", ["arxiv/*", "open-web-math/*", "algebraic-stack/*"]),
    ("stackv2_edu", "common-pile/stackv2_edu_filtered", None),
    ("finemath_all", "HuggingFaceTB/finemath", ["finemath-4plus/*", "infiwebmath-4plus/*", "finemath-3plus/*", "infiwebmath-3plus/*"]),
    ("opc_code_corpus", "OpenCoder-LLM/opc-fineweb-code-corpus", None),
]

STAGE2_JOBS = [
    # --- Broader STEM Papers, Synthetic Textbooks & Deduplicated Edu English (~793 GB compressed) ---
    ("pes2o_v3", "allenai/peS2o", ["data/v3/*"]),
    ("cosmopedia_v2", "HuggingFaceTB/smollm-corpus", ["cosmopedia-v2/*"]),
    ("fineweb_edu_dedup", "HuggingFaceTB/smollm-corpus", ["fineweb-edu-dedup/*"]),
]


def dir_stats(p: Path):
    if not p.exists():
        return 0, 0
    n_files = 0
    tot_bytes = 0
    for f in p.rglob("*"):
        if f.is_file() and ".cache" not in f.parts:
            n_files += 1
            tot_bytes += f.stat().st_size
    return n_files, tot_bytes


def main():
    args = parse_args()
    root = args.root.resolve()
    cache_dir = root / "_hf_cache"
    root.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Lock all HF Hub & Xet caches strictly inside <root>/_hf_cache
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HF_HUB_CACHE"] = str(cache_dir / "hub")
    os.environ["HF_XET_CACHE"] = str(cache_dir / "xet")
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

    from huggingface_hub import snapshot_download

    if args.stage == "reasoning":
        jobs = [j for j in STAGE1_JOBS if j[0].startswith(("sft/", "reasoning/"))]
    elif args.stage == "stage1":
        jobs = list(STAGE1_JOBS)
    elif args.stage == "stage2":
        jobs = list(STAGE2_JOBS)
    else:
        jobs = list(STAGE1_JOBS) + list(STAGE2_JOBS)

    if args.only.strip():
        want = {x.strip() for x in args.only.split(",") if x.strip()}
        jobs = [j for j in jobs if j[0] in want]
    if args.skip.strip():
        drop = {x.strip() for x in args.skip.split(",") if x.strip()}
        jobs = [j for j in jobs if j[0] not in drop]

    has_token = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    print(
        f"[SCI-DL] platform={sys.platform} | root={root} | workers={args.workers} "
        f"| hf_token={'set' if has_token else 'anon'} | jobs={len(jobs)} | verify_only={args.verify}",
        flush=True,
    )

    manifest = {"root": str(root), "stage": args.stage, "datasets": {}}
    t_all = time.time()

    for idx, (subdir, repo_id, patterns) in enumerate(jobs, 1):
        out_dir = root / subdir
        if not args.verify:
            out_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            print(f"\n[{idx}/{len(jobs)}] Downloading {repo_id} (patterns={patterns}) -> {out_dir} ...", flush=True)
            for attempt in range(1, args.max_retries + 1):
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
                    print(f"  [WARN] attempt {attempt}/{args.max_retries} failed for {repo_id}: {e}", flush=True)
                    if attempt == args.max_retries:
                        raise
                    time.sleep(min(180, 15 * attempt))
            el = time.time() - t0
            n_files, tot_b = dir_stats(out_dir)
            print(f"  [DONE] {subdir}: {n_files:,} files, {tot_b / 1e9:.2f} GB on disk in {el / 60.0:.1f} min", flush=True)
        else:
            n_files, tot_b = dir_stats(out_dir)
            print(f"  [VERIFY] {subdir:30s} | {n_files:6,d} files | {tot_b / 1e9:7.2f} GB | {repo_id}", flush=True)

        manifest["datasets"][subdir] = {
            "repo_id": repo_id,
            "allow_patterns": patterns,
            "files": n_files,
            "bytes": tot_b,
            "gb": round(tot_b / 1e9, 3),
        }

    manifest["total_gb"] = round(sum(v["bytes"] for v in manifest["datasets"].values()) / 1e9, 3)
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"\n[ALL-DONE] {len(jobs)} datasets | total={manifest['total_gb']:.2f} GB "
        f"| manifest={manifest_path} | elapsed={(time.time() - t_all) / 60.0:.1f} min",
        flush=True,
    )


if __name__ == "__main__":
    main()
