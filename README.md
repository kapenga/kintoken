# KinToken

**Embedding-Grouped Tokenization & Factorized Surface Orthography for Language Models**

KinToken is a drop-in tokenization, semantic grouping, and LLM I/O architecture designed to give any standard Transformer or MoE language model the **compression and context efficiency of a `131K+` vocabulary** at the **embedding and softmax cost of a `32K` vocabulary** — with **100.000% byte-exact lossless reconstruction**.

---

## What We Are Trying to Accomplish

Modern LLM tokenizers are stuck in an awkward trade-off:
- **Small vocabularies (`32K` BPE):** Cheap output softmax, but short bytes-per-token (`~4.0 B/tok` multilingually) — forcing **`+20–25%` more Transformer forward passes per byte** and shrinking the effective context window, especially outside English.
- **Large flat vocabularies (`128K–256K+` BPE):** Better compression, but `4–8×` heavier embedding/softmax matrices, sparse tail gradients, and tens of thousands of wasted vocabulary slots burned on surface duplicates (`" vitamin"`, `" Vitamin"`, `"Vitamin"`, `"vitamin"`, `"VITAMIN"`).

**KinToken breaks this trade-off with three tightly coupled ideas:**

1. **Factorized Surface Orthography `(canonical_id, ortho_mode)`**
   Case and leading-space variants collapse into a **single canonical token ID** paired with a small deterministic surface mode (`0–5`). This frees ~`20,000` duplicate vocabulary slots with **zero extra sequence length** (unlike inline `<CAP>` tokens, which fragment proper nouns and break bigrams) and **100.000% byte-exact lossless roundtrip**.
2. **Distributional Semantic Grouping (`131K → 32K` Core Concepts + `2K` Super-Concepts)**
   Before LLM training starts, KinToken learns `w2v`-style distributional embeddings (`8,192`-anchor asymmetric shifted-PPMI SVD over `64 GB` of disjoint text) and groups semantically interchangeable *"kin"* words on the unit sphere (exact Ward tree initialization + type-partitioned, zero-parasite Spherical K-Means, `max_K <= 32`).
   - High-frequency tokens stay **0-bit singletons** (`80.3%` of dev tokens pay `0` leaf bits!).
   - Long-tail words group with true semantic kin (median cluster cosine **`0.9704`**, `0` cross-script leaks, single lowest-cosine significant cluster across all `32,768` concepts is **`0.899`**).
3. **Drop-In 3-Head Factorized LLM I/O (Standard Transformer Backbone)**
   The Transformer backbone itself is **completely unmodified**. Only the input/output boundary changes:
   - **Input:** `emb_concept(c) + detail_emb(v) + emb_ortho(m)` — zero surface information is lost.
   - **Output:** Exact lossless 3-stage factorization (guaranteed $\sum P = 1.0000$):
     $$P(v_t, m_t \mid h_t) = \underbrace{P(c(v_t) \mid h_t)}_{\text{32K Concept Softmax}} \times \underbrace{P(v_t \mid c(v_t), h_t)}_{\text{Flat } K_c \le 32 \text{ Leaf Softmax (0 bits on singletons)}} \times \underbrace{P(m_t \mid h_t, v_t)}_{\le 6\text{-way Surface Head (0 bits on fixed tokens)}}$$
   - **Hierarchy Bonus:** Multi-resolution Concept N-Grams (`Engram`) and `S = 2,048` Super-Cluster Multi-Token Prediction (`v2-arch`) operate directly on KinToken's semantic groups.

```text
Raw UTF-8 bytes
      │
      ▼  [1. Bre-Pair Vocabulary Discovery + Factorized Orthography]
 (canonical_id v ∈ 131K, ortho_mode m ∈ 0..5)   ── 0 extra tokens, 100.000% lossless
      │
      ▼  [2. Distributional Sphere Grouping (64 GB w2v-SVD + Spherical K-Means)]
 Super-Concept s ∈ 2K  ──►  Core Concept c ∈ 32K  ──►  Kin Leaves v ∈ c (K_c ≤ 32)
      │
      ▼  [3. Standard Transformer / MoE Backbone + 3-Head KinToken I/O]
 P(c | h)  ×  P(v | c, h)  ×  P(m | h, v)       ── 32K softmax cost, ~20% fewer steps/byte
```

---

## Relationship to Bre-Pair

KinToken is the companion language-modeling project to **Bre-Pair** (*Batched Re-Pair*):

- **`Bre-Pair`** solves **vocabulary discovery at scale**: finding clean, high-compression large lexical vocabularies (`128K–500K+`) rapidly across multi-GB multilingual corpora.
- **`KinToken`** solves **how a neural language model actually uses that large vocabulary efficiently**: factoring surface orthography, grouping lexical kin into a `32K` concept space via distributional geometry, and providing a drop-in 3-head I/O interface for standard Transformers.

While we build our canonical `131K` token set with `Bre-Pair`, KinToken's grouping and I/O architecture is vocabulary-agnostic and can wrap any large clean token set.

> **Latest Milestone (`KinToken v3.2`, `128K → 8K`):** **`0.97774 bpb`** on `1.00 GB` 5-domain STEM — sweeping **`In-Domain 32K BPE` (`0.99767 bpb`)** on **5/5 domains** by **`-0.01993 bpb`** with **4× smaller softmax (`8,192` vs `32,768`)**, **21% fewer active parameters (`87.7M` vs `111.0M`)**, **`1.7 GB` less VRAM**, and **33 min faster training**!
> - **Full Why, How & Benchmarks:** **[docs/KINTOKEN_V32_REPORT.md](docs/KINTOKEN_V32_REPORT.md)**
> - **Tokenizer Design Manifesto (3 Pillars):** **[docs/TOKENIZER_PRINCIPLES.md](docs/TOKENIZER_PRINCIPLES.md)**
> - **Reproducible One-Command Pipeline (`128K → 8K` on any corpus):** **[scripts/build_kintoken_v32.py](scripts/build_kintoken_v32.py)** & **[docs/TOKENIZER_BUILD_PLAYBOOK.md](docs/TOKENIZER_BUILD_PLAYBOOK.md)**

---

## Apples-to-Apples STEM Showdown (`1.00 GB`, 5 Domains, Exact `10.00 MB` Lossless Dev)

Identical 12-layer MoE + Muon + Engram v3 + Super-MTP-2 + InDocCopy backbone (`d=640, L=12, H=10, E=8/K=2`, `seed=42`, CPU `fp32` zero-leak `≤ 1.91e-6`, `100.000%` lossless byte-exact roundtrip):

| Model | Active Params | Softmax `C` | VRAM / Time | `375 MB` | `750 MB` | **`1.00 GB`** | `math` | `arxiv` | `code` | `reasoning` | `english` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`KinToken v3.2 (128K→8K)`** | **`87.7M`** | **`8,192`** | **`9.04G / 261m`** | **`1.09645`** | **`1.00318`** | **`0.97774`** | **`0.9418`** | **`0.9717`** | **`1.1072`** | **`0.7574`** | **`1.1106`** |
| `In-Domain 32K BPE` | `111.0M` | `32,768` | `10.7G / 294m` | `1.13297` | `1.02561` | `0.99767` | `0.9604` | `0.9887` | `1.1353` | `0.7667` | `1.1373` |
| `KinToken v3.1 (128K→16K)` | `98.2M` | `16,384` | `9.68G / 274m` | `1.13337` | `1.04128` | `1.01502` | `0.9643` | `1.0017` | `1.1899` | `0.7941` | `1.1250` |
| `KinToken v3.1 (128K→8K)` | `87.7M` | `8,192` | `9.04G / 262m` | `1.13287` | `1.04304` | `1.01709` | `0.9657` | `1.0042` | `1.1909` | `0.7954` | `1.1293` |
| `KinToken v1 (448K→64K)` | `184.4M` | `65,536` | `11.0G / 341m` | `1.17068` | `1.06896` | `1.04376` | `1.0026` | `1.0510` | `1.1677` | `0.8437` | `1.1538` |

---

## Apples-to-Apples Multilingual Benchmark (`toksuite_pretraining_data`, 5 Languages)

Evaluated on an exact **`10,003,047`-byte** 5-language held-out split (`fw_edu` English, `ita_Latn` Italian, `tur_Latn` Turkish, `fas_Arab` Persian, `cmn_Hani` Chinese) derived from public `toksuite/toksuite_pretraining_data`, with **zero external retrieval**, **100.000% byte-exact lossless roundtrip**, and automated pre-step-1 CPU `fp32` zero-leak & probability-normalization checks.

Both runs below use the **exact same unmodified MoE + Muon Transformer backbone** (`d=640, L=12, H=10`, Iso-FLOP Shared+Routed SwiGLU MoE, `seed=42`) matched to exact raw UTF-8 bytes seen (`375.0 MB`):

| Tokenizer (Identical Backbone, `375 MB` Exact) | Active / `C` | Vocab (`B/tok`) | Steps | Wall-Clock (RTX 5000 Ada) | `150 MB` BPB | `300 MB` BPB | **`375 MB` BPB** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`32K BPE` (`v2.2` backbone)** | `109.9M / 32K` | `32,768` (`4.00`) | `3,812` | `106.8 min` (`14.65G`) | `1.45028` | `1.32259` | `1.30314` |
| **`KinToken v3.2 (128K→8K)`** *(native, 0 Bre-Pair seed)* | **`87.7M / 8K`** | **`131,072` (`4.94`)** | **`3,087`** | **`83.8 min` (`12.30G`)** | **`1.41726`** | **`1.31528`** | **`1.30010`** |
| **`KinToken v2.2 (128K→32K)`** *(Bre-Pair seeded)* | `119.3M / 32K` | `131,072` (`4.97`) | `3,071` | `92.2 min` (`15.09G`) | `1.40988` | `1.29839` | **`1.28186`** |

- Exact `375 MB` lossless decomposition: **`1.29616 bpb` = `1.23301` (Concept) + `0.05261` (Kin Leaf) + `0.01053` (Surface Ortho)**.
- Per-language at `375 MB`: `fw_edu 1.2491` (`-0.0236` vs BPE), `ita 1.3350` (`-0.0239`), `tur 1.3142` (`-0.0031`), `fas 0.8763` (`-0.0144`), `cmn 1.7398` (`+0.0086`).
- **Scaling Proof (`3.00 GB` single epoch, `24,566` steps, `10.4h` on single RTX 5000 Ada, zero external retrieval):**
  - `375 MB`: `1.33832` → `750 MB`: `1.26938` → `1.50 GB`: `1.19943` → `2.25 GB`: `1.14240` → **`3.00 GB`: `1.11517 bpb`**!
  - Exact `3.00 GB` decomposition: **`1.11517` = `1.06666` (Concept) + `0.03982` (Kin Leaf) + `0.00870` (Surface Ortho)** (`fw_edu 1.0748`, `ita 1.1463`, `tur 1.1171`, `fas 0.7548`, `cmn 1.5117`).

### Upcoming Public Reproducibility Benchmark
To make every comparison 100% replayable by anyone without relying on internal baselines, our next benchmark suite will compare **`KinToken`** directly against widely used public tokenizers from **TokSuite** (e.g., **Mistral, Llama-3, Qwen, tiktoken**) on the same public `3.00 GB` `toksuite_pretraining_data` split.

---

## Repository Structure & Branches

- **`main`** — Frozen v1.0 baseline (`1.29616 bpb` @ `375 MB`).
- **`v2-arch`** — Active v2 development:
  - **Architecture & speed:** Sort-dispatched MoE (`8–16×` fewer GPU syncs, `-15.7%` CPU iter), untied `lm_head_c` (solving the `6.2×` output-over-input gradient imbalance), tied `64-D` token identity, exact iso-FLOP `E=16/K=4` MoE, stack-native `S = 2,048` Super-Cluster MTP, fused ortho-aware Engram, and removal of legacy binary-tree features.
  - **`64 GB` 8K-anchor grouping (`build_cooc_64gb.cpp` + `build_geometry.py --from-64gb`):** 32-thread streaming co-occurrence over `64 GB` disjoint TokSuite train text (`12.89B` tokens, reducing `<200`-count tokens `30×` from `10.1% → 0.33%`), asymmetric left-weighted SVD, offline Persian `ي/ك` anchor folding, zero-parasite singletons, and 6-class type-partitioned Spherical K-Means.

```text
kintoken/
├── tokenizer/   # C++ canonical preprocessor, Viterbi EM factorized builder, 3GB O1 evaluator
├── geometry/    # C++ 32-thread 64GB co-occurrence engine, AVX2 Ward builder, spherical v2-cut
├── model/       # Self-contained PyTorch WardClusterLM, sort-MoE, fused Engram, Muon, utils
├── tests/       # CPU fp32 zero-leak, probability normalization, gradient, and timing suite
├── results/     # Verified JSON summaries
└── docs/        # Full engineering & continuity notes (MASTER_RESEARCH_REPORT.md)
```
