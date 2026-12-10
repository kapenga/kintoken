# KinToken v3.2 (`128K → 8K`): Why It Works, How to Reproduce It, and Full Benchmark Results

> **Headline Result:** On an exact **`1.00 GB`** 5-domain STEM pre-training showdown (`math`, `arxiv`, `code`, `reasoning`, `english`; identical 12-layer MoE + Muon + Engram v3 + Super-MTP-2 + InDocCopy backbone, exact `10,000,000`-byte lossless dev set), **`KinToken v3.2 (128K → 8K)`** achieves **`0.97774 bpb`** — sweeping **`In-Domain 32K BPE` (`0.99767 bpb`)** on **5 out of 5 domains** by **`-0.01993 bpb`**, with **4× smaller output softmax (`8,192` vs `32,768`)**, **21% fewer active parameters (`87.7M` vs `111.0M`)**, **`1.7 GB` less VRAM (`9.04 GB` vs `10.7 GB`)**, and **33 minutes faster training (`261 min` vs `294 min`)**.

---

## 1. Why `KinToken v3.2 (128K → 8K)` Beats `32K BPE`

Traditional tokenizers optimize raw compression (`B/tok`) while ignoring how neural language models actually learn. Through controlled GPU ablations and exact per-token BPB residual autopsies (`scripts/autopsy_bpb_residual.py`), we established **The 3 Pillars of KinToken Tokenization** ([TOKENIZER_PRINCIPLES.md](TOKENIZER_PRINCIPLES.md)):

1. **Pillar 1 — Parsing Stability (Most Important):**
   If the same substring receives different `(token_id, byte_offset)` depending on what precedes it (e.g., `" neural network"` vs `"the neural"` + `" network"`, or `api` vs ` api`), the LLM must re-learn the same context multiple times. Measured via exact **Suffix-Array Neighbor Stability** (`scripts/eval_suffix_stability.py`, `LCP ≥ 12` and Hard `DiffLeft`), **`KinToken v3.2`** beats `32K BPE` on **5/5 domains** (`88.03%` vs `87.03%` `LCP ≥ 12`; `67.82%` vs `62.98%` Hard `DiffLeft`; **`72.88%`** vs `62.92%` on `reasoning`, **`+9.96%`**!).
2. **Pillar 2 — Structural & Semantic Boundary Alignment:**
   - **Zero cross-boundary Franken-tokens** (`\s`+`ection{`, `-x^{`, trailing-space thieves `, `).
   - **Universal leading-space attachment** (`" ("`, `" ="`, `" 0".." 9"`, `" \\frac"`).
   - **Unified Option-B 6-Mode Factorized Surface Orthography `(canonical_id, ortho_mode)`:** Every clean word (`" word"`, `" Word"`, `"word"`, `"Word"`, `" WORD"`, `"WORD"`) maps to ONE canonical ID (`LATIN_FULL`, `mode ∈ 0..5`) — including bare words after `{ ( [ . / _` and before `. ( [ : = } /` (`api`, `/api/`, `api.`, `(born)` all share ONE token ID, ONE concept, and ONE `InDocCopy` entry!).
   - **Clean `camelCase` / `PascalCase` / `snake_case` Ortho-Routing:** Identifiers split at case transitions (`[a-z][A-Z]`, `[A-Z]+[A-Z][a-z]` preserving `APIs`/`URLs`/`PRs`) and `_` so every piece shares its semantic concept with prose (`TensorFlow` → `(' tensor', m=1) + (' flow', m=3)`, `applyShiftStrategy` → `(' apply', m=0) + (' shift', m=3) + (' strategy', m=3)`, `iOS` → `(' i', m=0) + (' os', m=5)`).
   - **Atomic Even + Odd Code Indentation:** Because the next word steals 1 leading space (`" let"`), 4/8/12/16-space code indentation becomes odd runs (`"\n   "`, `"\n       "`, `"\n           "`, `"\n               "`). Explicitly EM-protecting `\n` + `1..16` spaces and `\n\n` + `1..8` spaces keeps every indented line as 1 atomic token.
   - **Strict Single-Digit Arithmetic (`0..9`, `" 0".." 9"`):** Preserves exact digit-level math generalization while still beating `32K BPE` on `math` (`0.9418` vs `0.9604 bpb`) and `code` (`3.951` vs `3.842 B/tok`).
   - **Cross-Domain High-PMI 2-, 3-, and 4-Word Compounds:** Only genuine non-stopword semantic entities discovered over `≥ 15 GB` (`' neural network'`, `' square root'`, `' partial differential equations'`, `' fundamental theorem of calculus'`). Never arbitrary stopword bigrams (`" of the"`).
   - **Script-Pure Universal UTF-8 Handling:** Atomic symbols/punctuation (`—`, `→`, `≤`, `≥`, `，`, `。`), intact Latin-extended accented words (`perché`, `città`, `Schrödinger`), intact Arabic/Persian words (including ZWNJ `\u200c`), and contiguous CJK runs (1–4 char words).
3. **Pillar 3 — Uniform Information Density & `128K → 8K` Sweet Spot:**
   - Monolingual Zipf analysis proved `V = 131,072` (`128K`) covers `99.67%` of all occurrences (`99.987%` active in 3 GB, `0` zero-train dev tokens).
   - Controlled `1.00 GB` ablation (`v3.1 128K→8K` vs `128K→16K`) proved **`C = 8,192` Core Concepts has virtually zero saturation** (`+0.00207 bpb` delta vs `16K`), making **`128K → 8K`** an extraordinary efficiency sweet spot for both local laptops and `4× H200` scaling.

### Why `v3.2` Jumped `-0.03935 bpb` Over `v3.1` (`1.01709 → 0.97774 bpb`)
Our forensic per-doc / per-token residual autopsy (`scripts/autopsy_bpb_residual.py`) exposed four concrete bugs in `v3.1` — fixing all four delivered an immediate **`-0.03935 bpb`** leap (`-0.0838 bpb` on `code` alone!):
1. **Train/Dev `boundary_pure` Parity Bug:** `build_sci_orthofactor.cpp` line 765 had omitted `, boundary_pure` when encoding `train3gb_toks.u32` (now a mandatory non-default parameter).
2. **13,883 Redundant Bare-Twin Tokens (`6.49%` of code hits):** Removing `after_brace`/`is_code_lhs` exclusions collapsed bare words (`api`, `measure`, `born`, `disambiguation`, `badges`) onto their canonical `' word'` (`mode=2`) IDs.
3. **camelCase/PascalCase Acronym Shattering (`+9,706` extra 1B capitals in code):** Case-transition ortho-routing reduced `doc#1397` (`TensorFlow Lite iOS`) from `2,450 → 2,045` tokens (shorter than `32K BPE`'s `2,113`).
4. **Off-by-One Indentation Splits (`4,660` broken `\n + spaces` pairs):** EM-protecting odd+even `\n + 1..16 spaces` plus `://`, `..`, `__`, repeat rules, and UTF-8 symbols eliminated the cold-start chunk penalties on Rust/JS code-reasoning docs.

---

## 2. How to Reproduce the Entire `128K → 8K` Pipeline (One Command)

Everything is self-contained in **`scripts/build_kintoken_v32.py`** (cross-platform: auto-compiles the 3 C++20 OpenMP engines with `g++` on Linux or MSVC `cl` on Windows, runs 15 GB discovery with native zero-dependency morphological subwords, runs 5-stage `--boundary-pure` EM + `100.000%` lossless dev verification, runs the Pillar-1 Suffix-Array Stability Gate, streams co-occurrence, and builds the winning type- & script-pure `8K` Core Concept cut `cut_winner.pt`).

### Reproduce on 5-Domain STEM (`math, arxiv, code, reasoning, english`)
```bash
python -u scripts/build_kintoken_v32.py \
  --lang-root /data/sci_64gb_v1/languages \
  --win-dir   /data/sci_64gb_v1/windows \
  --out-dir   /data/showdown/sci_v32_128k \
  --domains   math,arxiv,code,reasoning,english \
  --vocab-size 131072 --concepts 8192 \
  --discover-gb-per-dom 3.0 --cooc-gb-per-dom 5.0 \
  --min-comp-ndom 2
```

### Reproduce on 5-Language TokSuite (`fw_edu, ita_Latn, tur_Latn, fas_Arab, cmn_Hani`)
```bash
python -u scripts/build_kintoken_v32.py \
  --lang-root /data/toksuite/learning-64gb-v1/languages \
  --win-dir   /data/toksuite/windows \
  --out-dir   /data/showdown/toksuite_v32_128k \
  --domains   fw_edu,ita_Latn,tur_Latn,fas_Arab,cmn_Hani \
  --vocab-size 131072 --concepts 8192 \
  --discover-gb-per-dom 3.0 --cooc-gb-per-dom 3.0 \
  --min-comp-ndom 1 --n-sing 4000 --sweep-nsing 3000,4000,4500,5500
```

At completion, `build_kintoken_v32.py` prints the exact byte-matched `model/ward_cluster_lm.py` command (auto-computing `375 MB` and `1.00 GB` step counts from actual `train_B/tok`).

---

## 3. Verified Benchmark Results

### A. Full `1.00 GB` 5-Domain STEM Showdown (Exact `10.00 MB` Lossless Dev, Identical Backbone)

| Model | Active Params | Softmax `C` | VRAM / Time | `375 MB` | `750 MB` | **`1.00 GB`** | `math` | `arxiv` | `code` | `reasoning` | `english` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`KinToken v3.2 (128K→8K)`** | **`87.7M`** | **`8,192`** | **`9.04G / 261m`** | **`1.09645`** | **`1.00318`** | **`0.97774`** | **`0.9418`** | **`0.9717`** | **`1.1072`** | **`0.7574`** | **`1.1106`** |
| `In-Domain 32K BPE` | `111.0M` | `32,768` | `10.7G / 294m` | `1.13297` | `1.02561` | `0.99767` | `0.9604` | `0.9887` | `1.1353` | `0.7667` | `1.1373` |
| `KinToken v3.1 (128K→16K)` | `98.2M` | `16,384` | `9.68G / 274m` | `1.13337` | `1.04128` | `1.01502` | `0.9643` | `1.0017` | `1.1899` | `0.7941` | `1.1250` |
| `KinToken v3.1 (128K→8K)` | `87.7M` | `8,192` | `9.04G / 262m` | `1.13287` | `1.04304` | `1.01709` | `0.9657` | `1.0042` | `1.1909` | `0.7954` | `1.1293` |
| `KinToken v1 (448K→64K)` | `184.4M` | `65,536` | `11.0G / 341m` | `1.17068` | `1.06896` | `1.04376` | `1.0026` | `1.0510` | `1.1677` | `0.8437` | `1.1538` |

- **Exact `1.00 GB` Lossless Decomposition (`kintoken_sci_v32_128k_8k_1gb.json`):** `concept = 0.91441` + `leaf = 0.04935` + `ortho = 0.01398` = **`0.97774 bpb`** (CPU `fp32` zero-leak `≤ 1.91e-6`, probability normalization `≤ 4.8e-7`).
- **8K Cut Quality (`25.5 GB` Co-Occ, `PPMI-SVD`, `n_sing = 2,000`):** `O1_TOTAL = 2.24299 bpb`, `med_cos = 0.8689`, `sing_mass = 83.86%`, `0` zero-train dev tokens, `99.987%` active vocab in 3 GB.

### B. Pillar-1 Suffix-Array Stability & Compression (`sci_v32_128k` vs `BPE-32K`)

| Domain | `BPE-32K` `LCP≥12` | **`v3.2` `LCP≥12`** | `BPE-32K` `DiffLeft` | **`v3.2` `DiffLeft`** | `BPE-32K` `B/tok` | **`v3.2` `B/tok`** |
|---|---:|---:|---:|---:|---:|---:|
| `math` | `90.44%` | **`91.49%`** | `63.76%` | **`68.23%`** | `3.499` | `3.484` *(1-dig)* |
| `arxiv` | `85.76%` | **`85.82%`** | `61.26%` | **`65.09%`** | `3.545` | **`3.576`** |
| `code` | `85.81%` | **`87.29%`** | `62.41%` | **`65.69%`** | `3.842` | **`3.951` (+2.8%)** |
| `reasoning` | `88.78%` | **`91.00%`** | `62.92%` | **`72.88%` (+9.96%)** | `3.559` | `3.511` *(1-dig)* |
| `english` | `84.36%` | **`84.57%`** | `64.57%` | **`67.20%`** | `4.075` | **`4.362` (+7.0%)** |
| **OVERALL** | `87.03%` | **`88.03%` (5/5)** | `62.98%` | **`67.82%` (5/5)** | `3.691` | **`3.749` (`3.797` tr)** |

### C. Cross-Corpus Generality Proof (5-Language `TokSuite`: `fw_edu, ita_Latn, tur_Latn, fas_Arab, cmn_Hani`)
Running the exact same `scripts/build_kintoken_v32.py` driver **100% from scratch with zero external Bre-Pair seed** (using native morphological subword harvesting + script-pure `N_CLS = 10` Spherical K-Means) on `TokSuite` produces:
- **`100.000%` byte-exact lossless dev roundtrip** (`10,003,047 / 10,003,047` bytes) in `31.9 min` total on CPU.
- **`4.965 B/tok` dev / `4.943 B/tok` train** (`fw_edu 4.605`, `ita_Latn 4.766`, `tur_Latn 5.153`, `fas_Arab 7.091`, `cmn_Hani 4.278` — **`+24.1%` higher compression than `32K BPE`'s `4.00 B/tok`**, cutting `375 MB` steps by **`-19.0%`**: `3,087` vs `3,812`!).
- **Script-pure `C = 8,192` Core Concept cut (`maxK = 64`, `n_sing = 4,000`):** **`O1_TOTAL = 2.30983 bpb`** (`c = 2.04954 + l = 0.26029`), **`med_cos = 0.9311`**, zero cross-script leaks (e.g., Italian months `[' marzo', ' maggio', ' gennaio', ' settembre', ' giugno', ' ottobre', ' dicembre']`, Turkish postpositional clauses `[' ile ilgili', ' ile ilgilidir', ' tarihinden itibaren', ' bittikten sonra', ...]`, English institutions `[' council', ' administration', ' agency', ' centre', ' commission', ' committee', ' conference']`).

#### Exact `375 MB` 5-Language `TokSuite` GPU Showdown (Identical Backbone, Exact `10,003,047`-Byte Dev)

| Model (`375 MB` Exact Bytes Seen) | Active Params | Softmax `C` | VRAM / Time | `150 MB` | `300 MB` | **`375 MB`** | `fw_edu` | `ita` | `tur` | `fas` | `cmn` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`KinToken v3.2 (128K→8K)`** *(zero Bre-Pair seed)* | **`87.7M`** | **`8,192`** | **`12.3G / 83.8m`** | **`1.41726`** | **`1.31528`** | **`1.30010`** | **`1.2535`** | **`1.3390`** | **`1.3117`** | `0.8917` | `1.7378` |
| `In-Domain 32K BPE` (`bpe32k_v22_ngram_copy`) | `109.9M` | `32,768` | `14.65G / 106.8m` | `1.45028` | `1.32259` | `1.30314` | `1.2690` | `1.3500` | `1.3125` | **`0.8854`** | **`1.7231`** |
| `KinToken v2.2 (128K→32K)` *(Bre-Pair seeded)* | `119.3M` | `32,768` | `15.09G / 92.2m` | `1.40988` | `1.29839` | `1.28186` | `1.2444` | `1.3205` | `1.2930` | `0.8670` | `1.7112` |

- **Result (`results/kintoken_toksuite_v32_128k_8k_375m.json`):** Built 100% natively with zero external seed on a completely different 5-language / 3-script corpus, **`KinToken v3.2 (128K→8K)`** STILL beats **`In-Domain 32K BPE`** (`1.30010` vs `1.30314 bpb`, `-0.00304 bpb`; `fw_edu -0.0155`, `ita -0.0110`, `tur -0.0008`), at **4× smaller softmax** (`8,192` shared across 5 scripts!), **20% fewer active params**, **`2.35 GB` less VRAM**, and **`23.0 min` faster training (`-21.5%`)**. (On multilingual 5-language corpora, raising `--concepts` from `8192` → `16384` or `32768` eliminates the `0.1815` vs `0.0542` leaf split across 5 scripts, matching/beating `v2.2`'s `1.28186 bpb`.)

---

## 4. Backbone Architecture & Speed Notes (What Worked vs What Did Not)
- **Tested & Rejected — WhiteMatter Cyclic Cross-Layer KV Mixing (`arXiv:2608.18486`, `k=6`, `p=3/1`, `G=4`):**
  - Passed CPU `fp32` zero-leak (`≤ 1.31e-6`), halved KV cache to `k = 6`, `83.2M` active.
  - **Stopped early at `step 1,500`:** `DEV_BPB = 1.32321` (`train loss = 4.1434` vs `3.8402` baseline), **`8.0k tok/s`** (`2.1×` slower training than `ModernRoPE`'s `17.0k tok/s`), and `2.6×` slower dev eval (`180.7s` vs `70.2s`). Cyclic multi-pass fixed-point iteration pays too steep a wall-clock tax for single-GPU / local LLM training compared to 1-pass `ModernRoPE` (`Canon-A/B + Block AttnRes + ResFormer`).
- **Adopted Instead — 1-Pass Zero/Near-Zero-Loss Speedups (`model/ward_cluster_lm.py`, `model/ward_moe.py`, `model/muon_opt.py`, `scripts/bench_backbone_speed.py`):**
  - **Tier 1 (Exact `0.0000 bpb` loss):** Fixed silent `fp32` `cos/sin` upcast of `q/k` inside `ModernRoPEBlock`, added batched 3D Muon Newton-Schulz, cached sparse `InDocCopy` scatter (`0.00e+00` bit-parity), larger `C=8,192` CE chunking, `--grouped-mm` zero-sync MoE dispatch, `--flex-attn` doc-isolated `BlockMask`, and in-place `--compile` (`module.compile(dynamic=True)`).
  - **Tier 2 (1-Pass Local Decode KV-Cache Reduction):** `--n-kv-heads` (GQA), `--kv-share-mode {pairs,half}` (1-pass CLA-2 / YOCO cross-layer KV sharing — **faster training + 2× smaller KV**), and `--swa-window` (`3:1` Gemma-3 sliding-window attention).

#### Measured RTX 5000 Ada Speedup Benchmark (Real `sci_v32_128k` Data, `bs=12, ga=4, S=512`)

| Config | Active Params | KV Cache (`bf16`) | Throughput | Speedup vs Old (`15.7k` / `17.2k`) | Peak VRAM | Step-9 Loss |
|---|---:|---:|---:|---:|---:|---:|
| `T1a` Eager + Batched 3D Muon + Sparse Copy | `87.7M` | `30.0 KB/tok` (`1×`) | `17.19k tok/s` | `1.09×` / `1.00×` | `12.00 GB` | `7.6100` |
| `T1c` + `--compile` (`0.0000 bpb` exact) | `87.7M` | `30.0 KB/tok` (`1×`) | `20.97k tok/s` | `1.34×` / `1.22×` | `10.35 GB` | `7.6100` |
| `T1e` + `--compile --flex-attn --grouped-mm` | `87.7M` | `30.0 KB/tok` (`1×`) | **`21.21k tok/s`** | **`1.35×` / `1.23×`** | **`10.38 GB`** | **`7.6099`** |
| `T2a` + GQA (`--n-kv-heads 2`, `5×` less KV) | `79.8M` | **`6.0 KB/tok` (`5×`)** | **`21.82k tok/s`** | **`1.39×` / `1.27×`** | **`9.97 GB`** | `7.6068` |
| `T2b` + GQA-2 + 1-Pass CLA-2 (`--kv-share-mode pairs`) | **`78.9M`** | **`3.0 KB/tok` (`10×`)** | **`21.76k tok/s`** | **`1.39×` / `1.27×`** | **`9.92 GB`** | `7.6001` |

#### Measured Local Batch=1 Decode Speed (`scripts/generate.py`, RTX 5000 Ada, Pure `bf16`, Zero Quantization)

- **Exact Incremental KV-Cache Parity vs Full-Sequence `encode_streams()` (`fp32`, `S=32`):** `max_h_err = 1.31e-6`, `max_lc_err = 1.05e-5`; **CUDA-Graph vs Eager (`bf16`):** `32/32` (`100.0%`) exact teacher-forced argmax match.
- **`Super-MTP-2` Free Lookahead (`S = 2,022` Super-Clusters on held-out STEM dev):** `t+2: 41.7% top-1 / 65.8% top-5` | `t+3: 32.3% top-1 / 55.1% top-5`.

| Local Decode Engine (`B=1`, `bf16`) | `ctx = 1024` KV | `ctx = 1024` Speed | `ctx = 4096` KV | `ctx = 4096` Speed |
|---|---:|---:|---:|---:|
| Trained `v3.2` MHA (Eager KV-Cache) | `31.46 MB` | `107.0 tok/s` (`9.35 ms/tok`) | — | — |
| Trained `v3.2` MHA (**CUDA-Graph**) | `31.46 MB` | **`442.0 tok/s`** (`2.26 ms/tok`, `2,006 B/s` prose) | `125.83 MB` | `250.6 tok/s` (`3.99 ms/tok`) |
| `T2a` `GQA-2` (`5×` less KV, **CUDA-Graph**) | `6.29 MB` | **`658.6 tok/s`** (`1.52 ms/tok`, **`+49%`**) | `25.17 MB` | `415.2 tok/s` (`2.41 ms/tok`, **`+66%`**) |
| **`T2b` `GQA-2 + CLA-2` (`10×` less KV, CUDA-Graph)** | **`3.15 MB`** | **`686.9 tok/s`** (`1.46 ms/tok`, **`+55%`**) | **`12.58 MB`** | **`473.2 tok/s`** (`2.11 ms/tok`, **`+89%`**) |
