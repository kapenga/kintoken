# KinToken-Reason — `4× H200` (Power-Capped) Server Quickstart

This workflow is 100% reproducible across Windows (local dev/laptop) and Linux (corporate `8× H200` server) — download directly on the server instead of copying terabytes across the network.

## 1. Environment Setup (Zero Root Required)
```bash
git clone https://github.com/kapenga/kintoken.git
cd kintoken && git checkout v2-arch
python3 -m venv .venv && source .venv/bin/activate
pip install -r scripts/requirements-sci.txt
```

*(If behind a corporate proxy or shared NAT IP, optionally export `HTTPS_PROXY=...` and/or `HF_TOKEN=hf_...` for higher HuggingFace Hub rate limits — all repos are open `gated=False`.)*

## 2. Download Exact Reproducible Corpus Directly on Server NVMe
```bash
# Stage 1 (~640 GB compressed -> ~1.9 TB raw Reasoning, Math, Coding & STEM Q&A):
nohup python -u scripts/download_science_corpus.py \
  --root /data/kintoken-sci --stage stage1 --workers 8 \
  > download_stage1.log 2>&1 < /dev/null &

# Optional Stage 2 (~793 GB compressed -> peS2o v3 + Cosmopedia-v2 + FineWeb-Edu-Dedup):
nohup python -u scripts/download_science_corpus.py \
  --root /data/kintoken-sci --stage stage2 --workers 8 \
  > download_stage2.log 2>&1 < /dev/null &

# Verify exact dataset sizes & generate manifest.json anytime:
python scripts/download_science_corpus.py --root /data/kintoken-sci --stage all --verify
```

## 3. Safe `4× H200` Isolation & ~80% Power-Capping (Shared 8×H200 Host)
When sharing an `8× H200` node with a live `4× H200` inference cluster on GPUs `0–3`:
```bash
# Strictly isolate training to GPUs 4,5,6,7
export CUDA_VISIBLE_DEVICES=4,5,6,7

# Optional (requires admin/sudo): cap training GPUs to ~75–80% TDP (520–560W vs 700W)
# Cuts power & heat by 20–25% while keeping ~91–94% of full Hopper training throughput!
sudo nvidia-smi -i 4,5,6,7 -pl 540
```
