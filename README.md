# KinToken

**Grouped Semantic Tokenization + Factorized Surface Orthography for Language Models**

KinToken is a drop-in representation, geometry, and I/O interface for standard Transformer/MoE language models. Instead of forcing a flat softmax over a small BPE vocabulary (`32K`) or paying `4×` softmax FLOPs for a huge flat vocabulary (`128K+`), KinToken:

1. **Factors Surface Orthography (`(canonical_id, ortho_mode)`):** Collapses case and leading-space variants (`[' vitamin', ' Vitamin', 'Vitamin', 'vitamin', 'VITAMIN']`) into a single canonical token ID with a deterministic surface mode — eliminating ~`20,000` duplicate vocabulary slots with **zero extra sequence length** and **100.000% byte-exact lossless roundtrip**.
2. **Groups Tokens on the Distributional Sphere (`V = 131,072 → C = 32,768`):** Uses balanced bidirectional co-occurrence SVD + exact full-vocab Ward initialization + constrained Spherical K-Means (`max_K = 32`) to group semantically interchangeable words into tight Core Concepts (`C = 32K`) and Super-Concepts (`S = 2K`).
3. **Provides a Drop-In 3-Head Factorized LLM I/O + Concept N-Grams:** Keeps the Transformer backbone completely standard and the main output softmax at `32K`, computing the exact lossless joint distribution:
   $$P(v_t, m_t \mid h_t) = P(c(v_t) \mid h_t) \cdot P(v_t \mid c(v_t), h_t) \cdot P(m_t \mid h_t, v_t)$$

---

## Key Results (`10,003,047`-Byte 5-Language Benchmark, Zero External Retrieval)

All models below use the **exact same 2026 Frontier MoE + Muon + Engram v2 Transformer backbone** (`d=640, L=12, H=10`, Iso-FLOP Shared+Routed SwiGLU MoE, `seed=42`, verified `0.00e+00` CPU `fp32` zero-leak), matched to exact raw UTF-8 bytes seen (`fw_edu, ita_Latn, tur_Latn, fas_Arab, cmn_Hani`):

| Tokenizer / Run | Vocab `V` (`B/tok`) | Steps (`375 MB`) | `150 MB` BPB | `300 MB` BPB | **`375 MB` BPB** | Wall-Clock (RTX 5000 Ada) |
|---|---:|---:|---:|---:|---:|---:|
| `32K BPE` Control (Same MoE Engine) | `32,768` (`4.00`) | `3,812` (`+24.1%` FLOPs) | `1.46741` | `1.32950` | **`1.30897`** | `91.3m` |
| `cw128k` Free MoE | `131,072` (`5.04`) | `3,030` | `1.49438` | `1.36392` | `1.34539` | `88.6m` |
| `BreSent-128K` MoE | `131,072` (`4.87`) | `3,131` | `1.45478` | `1.33124` | `1.31369` | `80.8m` |
| **`KinToken` (`OrthoFactor-128K` MoE)** | **`131,072` (`4.97`)** | **`3,071`** | **`1.43654`** | **`1.31341`** | **`1.29616`** | **`79.6m`** |

- **`KinToken` breaks `1.30 bpb` at `375 MB` (`1.29616` = `1.23301 concept + 0.05261 leaf + 0.01053 ortho`)** — beating `32K BPE` on the exact same frontier engine by **`-0.01281 bpb` at `375 MB`** (`-0.03087` at `150 MB`, `-0.01609` at `300 MB`), while using **`19.4%` fewer FLOPs/tokens** and running **`12.8%` faster (`79.6m` vs `91.3m`)**.

---

## Repository Layout

- [`tokenizer/`](tokenizer/) — C++ canonical preprocessor (`preproc_orthofactor.cpp`), 5-stage Viterbi EM + lossless roundtrip builder (`build_orthofactor.cpp`), and 24-thread `3 GB` O1 bigram evaluator (`eval_o1_3gb.cpp`).
- [`geometry/`](geometry/) — C++ AVX2 full-vocab Ward tree builder (`opt_hamming_ward_tree.cpp`) and CPU Spherical K-Means / Super-Cluster / Soft-Prototype pipeline (`build_geometry.py`).
- [`model/`](model/) — Self-contained PyTorch implementation of `WardClusterLM` (`ward_cluster_lm.py`), Iso-FLOP `WardMoEFFN` (`ward_moe.py`), `WardEngramV2` (`ward_engram.py`), Moonshot `Muon` (`muon_opt.py`), and `utils.py`.
- [`results/`](results/) — Verified `summary.json` logs from the `375 MB` ablation series.
- [`docs/MASTER_RESEARCH_REPORT.md`](docs/MASTER_RESEARCH_REPORT.md) — Full continuity report, dead ends not to repeat, exact CLI commands, and v2.0 roadmap.
