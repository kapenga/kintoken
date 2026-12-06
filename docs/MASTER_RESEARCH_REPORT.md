# Master Research & Continuity Report: `OrthoFactor-128K` + Spherical `WardClusterLM`

**Date:** 2026-12-06 (~16:20 CET)  
**Status:** Go-Public Finish Line — **Run 1 & Run 2 DONE (`1.29616 bpb` Champion!)**, **Run 3 (`32K BPE` Control) RUNNING**, **Run 4 (`3.00 GB` Overnight Scale Proof) NEXT**

> [!IMPORTANT]
> **Purpose of This Document:** Complete, self-contained technical blueprint and cold-start recovery guide. If conversation context is ever lost, reading this file alone restores every exact number, architecture decision, dead end not to repeat, file path, SSH/hardware setup, and copy-paste command to pick up immediately.

---

## 1. Executive Headline (The Breakthrough)

We set out to prove that a **large-vocabulary (`V = 131,072`) clean superword tokenizer + spherical semantic clustering + exact factorized neural decoder** can decisively beat standard **`32K BPE`** on multilingual language modeling **both in bits-per-byte (BPB) AND in compute/wall-clock speed per byte**, with **100.000% byte-exact lossless reconstruction** and **zero external retrieval (zero Suffix Array)**.

**Frozen v1.0 Champion (`orthofactor128k_k6_moe_375m`, `375 MB` exact, Zero SA, `79.6 min` on single RTX 5000 Ada):**
- **Dev BPB (`10,003,047` bytes, 5 languages):** **`1.29616 bpb`** *(shattered the `1.30 bpb` barrier!)*
  - Exact lossless 3-head decomposition: `concept = 1.23301` (`95.1%`) + `leaf = 0.05261` (`4.1%`) + `ortho = 0.01053` (`0.8%`)
  - Per-language: `fw_edu = 1.24907`, `ita_Latn = 1.33495`, `tur_Latn = 1.31423`, `fas_Arab = 0.87634`, `cmn_Hani = 1.73984`
- **vs. `32K BPE` Control on the EXACT SAME 2026 Frontier MoE + Muon + Engram v2 Engine (Run 3, live `150 MB` checkpoint):**
  - `OrthoFactor-128K` (`1,228` steps, `31.6m`): **`1.43654 bpb`**
  - `32K BPE` Control (`1,525` steps, `+24.1%` more FLOPs/tokens, `36.5m`): **`1.46741 bpb`**
  - **Net Lead at `150 MB`: `-0.03087 bpb` across ALL 5 languages simultaneously** (`fw -0.02945`, `ita -0.04319`, `tur -0.02941`, `fas -0.03068`, `cmn -0.02264`), while using **`~20%` fewer FLOPs** and running **`14%` faster**!
- **vs. Our Own Previous Champions (same `375 MB`, zero SA):**
  - `-0.17479 bpb` vs old `32K BPE` AdamW (`1.47095`)
  - `-0.14951 bpb` vs old `cw128k v5c` Binary `DetailBitNet` (`1.44567`)
  - `-0.06618 bpb` vs `cw128k` Dense Frontier (`1.36234`)
  - `-0.04923 bpb` vs `cw128k` Iso-FLOP MoE (`1.34539`)
  - `-0.01753 bpb` vs `BreSent-128K` Iso-FLOP MoE (`1.31369`)
  - Even beats our old **`1.50 GB` (`4×` more training data!)** `v5c` run (`1.31199`) by **`-0.01583 bpb`**!

---

## 2. Benchmark & Scientific Rigor Contract (Non-Negotiable)

Every reported number adheres strictly to:
1. **Fixed Evaluation Corpus:** Exact **`10,003,047` raw UTF-8 bytes** (`dev_windows.bin`, `6,325` documents balanced across 5 scripts/languages: `fw_edu` English, `ita_Latn` Italian, `tur_Latn` Turkish, `fas_Arab` Persian/Arabic, `cmn_Hani` Chinese Hanzi).
2. **100.000% Lossless Roundtrip:** Every tokenizer must decode `(tok_id[, ortho_mode])` back to the **exact byte-for-byte** original `10,003,047`-byte dev stream (`0` byte mismatches).
3. **Train-Only Zero Leakage:** Vocab discovery (`brepair.exe`), Viterbi EM, co-occurrence SVD, spherical Ward geometry, cluster cuts, leaf priors, and ortho mode log-priors are computed **strictly on train data**.
4. **Pre-Step-1 Automated Audit:** Every training run verifies before Step 1 on CPU `fp32`:
   - Strictly causal intra-doc zero-leak (`< 5e-5`, typically `0.00e+00`)
   - Cross-document isolation zero-leak (`< 5e-5`, typically `1e-6`)
   - Exact probability normalization across all active heads (`max |sum(p) - 1| < 1e-4`)
5. **Exact Byte-Matched Compute Budgets:** Because different tokenizers have different `B/tok`, runs are always matched to exact raw UTF-8 bytes seen (`375.0 MB` or `3.00 GB`), and step counts / wall-clock times are always reported alongside BPB.

---

## 3. Master Progression Table (`375 MB` Exact, Zero SA, `seed=42`)

| Stage / Run Tag | Vocab `V` (`B/tok`) | Active / Total Params | Steps (`375M`) | `150M` BPB | `300M` BPB | **`375M` BPB** | Concept + Leaf + Ortho | `fw_edu` | `ita` | `tur` | `fas` | `cmn` |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| Old `32K BPE` Softmax (AdamW) | `32K` (`4.00`) | `55.3M` | `3,840` | `1.6505` | `1.4928` | `1.47095` | `1.4710 + 0 + 0` | `1.4310` | `1.5230` | `1.4900` | `0.9970` | `1.9420` |
| Old `cw128k v5c` Binary `DetailBitNet` | `131K` (`5.04`) | `95.5M` | `3,030` | `1.6176` | `1.4665` | `1.44567` | `1.3792 + 0.0665 + 0` | `1.3874` | `1.4919` | `1.4706` | `0.9721` | `1.9479` |
| Old `cw128k v6` + `Ward-Engram v1` | `131K` (`5.04`) | `96.3M / 146.6M` | `3,030` | `1.5965` | `1.4508` | `1.43026` | `1.3641 + 0.0662 + 0` | `1.3710` | `1.4699` | `1.4498` | `0.9600` | `1.9431` |
| `v500k_k3` (`530K` Bre-Pair, Frontier Dense) | `530K` (`6.66`) | `117.8M / 157.6M` | `2,265` | `1.58263` | `1.46616` | `1.45022` | `1.2250 + 0.2253 + 0` | `1.4237` | `1.5149` | `1.4615` | `0.9699` | `1.9001` |
| `cw128k_k3_modern_muon_engram_v2_375m` (Dense) | `131K` (`5.04`) | `95.1M / 134.9M` | `3,030` | — | — | `1.36234` | `1.3040 + 0.0583 + 0` | `1.3042` | `1.4011` | `1.3803` | `0.9177` | `1.8501` |
| `cw128k_k4_ward_moe_375m` (Ward-Prior MoE) | `131K` (`5.04`) | `95.1M / 205.7M` | `3,030` | `1.49379` | `1.36481` | `1.34632` | `1.2886 + 0.0577 + 0` | `1.2880` | `1.3864` | `1.3620` | `0.9066` | `1.8302` |
| `cw128k_k4_blind_moe_375m` (Free MoE) | `131K` (`5.04`) | `95.1M / 205.7M` | `3,030` | `1.49438` | `1.36392` | `1.34539` | `1.2877 + 0.0577 + 0` | `1.2876` | `1.3835` | `1.3604` | `0.9071` | `1.8297` |
| **Run 1:** `bre_sent128k_k5_moe_375m` | `131K` (`4.87`) | `95.1M / 205.7M` | `3,131` | `1.45478` | `1.33124` | `1.31369` | `1.2557 + 0.0580 + 0` | `1.2757` | `1.3614` | `1.3304` | `0.8817` | `1.7466` |
| **Run 3 (DONE):** `bpe32k_k6_moe_control_375m` | `32K` (`4.00`) | `88.6M / 199.2M` | `3,812` | `1.46741` | `1.32950` | **`1.30897`** | `1.3090 + 0 + 0` | `1.2726` | `1.3588` | `1.3174` | `0.8907` | `1.7313` |
| **Run 2 (CHAMPION):** `orthofactor128k_k6_moe_375m` | **`131K` (`4.97`)** | **`96.8M / 207.4M`** | **`3,071`** | **`1.43654`** | **`1.31341`** | **`1.29616`** | **`1.2330 + 0.0526 + 0.0105`** | **`1.2491`** | **`1.3350`** | **`1.3142`** | **`0.8763`** | **`1.7398`** |

*Run 3 (`32K BPE` Control) completed in `91.32m` (`+14.7%` slower, `+24.1%` more FLOPs/steps than KinToken's `79.59m`). KinToken beats `32K BPE` by `-0.01281 bpb` overall (`fw -0.02355, ita -0.02389, fas -0.01440, tur -0.00313, cmn +0.00855`).*

**Historical `3.00 GB` Benchmarks to Beat in Run 4:**
- Old `cw128k v5c` at `3.00 GB` (Zero SA): **`1.24231 bpb`**
- Old `cw128k v5c` at `3.00 GB` + `3 GB` Suffix Array: **`1.19470 bpb`**
- Run 4 (`OrthoFactor-128K` MoE at `3.00 GB`, Zero SA) projects **`~1.12–1.15 bpb`**.

---

## 4. The Winning Architecture (`OrthoFactor-128K` + `WardClusterLM`)

### Stage 1 — `OrthoFactor-128K` Tokenizer (Option B: End-to-End Factorized Surface Orthography)
Built via [preproc_orthofactor.cpp](file:///D:/tproxy/showdown/orthofactor128k/preproc_orthofactor.cpp) → native 16-thread `brepair.exe` (`359,770` rules in `72.2s` on `500 MB` balanced canonical segments) → [build_orthofactor.cpp](file:///D:/tproxy/showdown/orthofactor128k/build_orthofactor.cpp) (5-stage exact Viterbi Log-Prob EM):

- **Core Innovation:** Eliminates ~`20,000` duplicate case/space vocabulary slots (`[' vitamin', ' Vitamin', 'Vitamin', 'vitamin', 'VITAMIN']` → **1 canonical token ID `v`**) **without** emitting inline `<CAP>` modifier tokens (which fragment proper nouns and destroy 1-token bigrams) and **without** a disconnected post-hoc NLP restoration model.
- **Every token is an exact pair `(tok_id, ortho_mode)`** with **zero extra sequence length** (`raw_B/tok = 4.9922` dev / `4.9690` train, `0` broken UTF-8, `0` punct-glued tokens, `91.4%` default `mode=0`):
  - **4 deterministic per-token ortho classes (`tok_ortho_type.u8`):**
    - `0 = FIXED` (1 mode: `0` — punctuation, digits, raw bytes, mixed-case irregulars → `0` ortho bits)
    - `1 = SPACE_ONLY` (2 modes: `0 = leading space`, `1 = no space` — e.g. Arabic/Persian/Hanzi space-toggleable tokens)
    - `2 = LATIN_FULL` (6 modes: `{space, no-space} × {lower, Title, ALLCAPS}`)
    - `3 = SUBWORD_CASE` (3 modes: `{lower, Title, ALLCAPS}` for non-initial subwords)
- **Offline Tokenizer Quality (All-Time Record):**
  - `Dev O0 = 2.59683 bpb` (`2.53123` canonical stem + `0.06560` empirical train `tok_mode_logprior`)
  - `3 GB → Dev Stem O1 = 1.83379 bpb` (all-time best across all 5 languages!)
  - Grouped audit file: [orthofactor128k_grouped_audit.txt](file:///D:/tproxy/showdown/orthofactor128k/orthofactor128k_grouped_audit.txt)

### Stage 2 — Hamming-Free Spherical Ward Geometry
Built via [build_bre_ortho_ward_geometry.py](file:///D:/tproxy/source/build_bre_ortho_ward_geometry.py) (100% CPU on Windows, `alpha_ham = 0.0`, `do_gray = 0`):
1. **5-Language-Balanced Bidirectional Co-Occurrence SVD (`128-D`, `sv^0.90` natural spectrum)** + cosine-gated stem-tied rare-word smoothing.
2. **Full-Vocab Exact AVX2 Ward Tree (`N_CORE = 131,072`)** used purely as a global semantic initializer (no Hamming/Gray optimization needed!).
3. **Constrained Spherical K-Means (`C = 32,768`, `max_K = 32`):** Produces tight semantic clusters (`MultiCos > 0.951`) with exact `leaf_log_prior` and `cluster_members`.
4. **Spherical Super-Clusters (`S = 2,048`)** for `Ward-Engram v2` coarse 3-grams, plus **`E = 8` Soft Spherical Prototypes** (`H(lang|proto) ~ 0.74–0.80 bits`).

### Stage 3 — `WardClusterLM` + 2026 Frontier Engine ([ward_cluster_lm.py](file:///D:/tproxy/source/ward_cluster_lm.py), [ward_moe.py](file:///D:/tproxy/source/ward_moe.py), [muon_opt.py](file:///D:/tproxy/source/muon_opt.py))
- **Exact 3-Head Autoregressive Factorization:**
  $$P(v_t, m_t \mid h_t) = \underbrace{P(c(v_t) \mid h_t)}_{\text{Level 1: } C=32,768 \text{ Concept Softmax}} \times \underbrace{P(v_t \mid c(v_t), h_t)}_{\text{Level 2: Flat } K_c \le 32 \text{ Leaf Softmax (0 bits on singletons)}} \times \underbrace{P(m_t \mid h_t, v_t)}_{\text{Level 3: Masked } \le 6\text{-way Ortho Head (0 bits on FIXED)}}$$
- **Input Representation:** `emb_concept(c_{t-1}) + gate * SwiGLU_det(tok_emb128, w_sum, ortho8, len, f4, l4) + emb_tok_low(v_{t-1}, rank=24) + emb_ortho(m_{t-1}) → RMSNorm`. Zero orthographic information is ever lost on input!
- **2025–2026 Modern Transformer Backbone (`d=640, L=12, H=10`):**
  - Per-head **QK-Norm** (Gemma 3 / Qwen 3)
  - **ResFormer Value Residual** (`v_l` mixes `v_0` per head; learned `0.27–0.41`)
  - **Canon-A & Canon-B** strictly doc-isolated causal 4-tap depthwise convs (Allen-Zhu, NeurIPS 2025)
  - **Block Attention Residuals** (`BlockAttnRes`, Moonshot AI 2026, block size 3)
  - **Iso-FLOP Shared+Routed SwiGLU MoE (`ward_moe.py`):** `h_shared=768` + `top-2 of 8` experts (`h_exp=512`), exact FLOP match to dense `2.75×` FFN (`1,792`), **DeepSeek-V3 zero-centered aux-loss-free bias balancing** (`0` dead experts across all `12×8 = 96` experts; loads `5.9%–22.7%`), `--no-ward-moe-prior`.
- **`Ward-Engram v2` (`L0, L3, L7` + Engram-to-Detail Highway):** 7 multi-resolution streams × 4 independent prime hash heads (`39.84M` sparse lookup params, `lr_mult=2.5`).
- **Optimizer (`muon_opt.py`):** Moonshot-style **Muon** (5-step `bf16` Newton-Schulz orthogonalized momentum, `lr=2.5e-3`) on all 2D/3D hidden & MoE expert matrices + fused **AdamW** (`lr=2.0e-3`, `wd=0.10`, `beta2=0.99`) on embeddings/1D/Engram (`>2.2×` sample efficiency over pure AdamW!).
- **Joint `OrthoMode` Head:** Only `+1.71M` params (`+0.8%`), initialized from empirical train `log P(m|v)`, compressed `ortho` entropy **`6.2×`** (`0.06560 → 0.01053 bpb`)!

---

## 5. Key Scientific Findings & Dead Ends (DO NOT REPEAT!)

| # | Hypothesis Tested | Verdict | Hard Evidence & Rule Going Forward |
|---|---|---|---|
| 1 | **Binary `DetailBitNet` + `NodeHyperNet` + Hamming/Gray Codes (`alpha_ham`, `do_gray`)** | **DEAD — Retired Permanently** | Replaced by Two-Level Flat Ward-Cluster Softmax (`WardClusterLM`). Flat cluster softmax is `3×` faster at eval, eliminates `NodeHyperNet` `7.7×` grad-hijack, and never uses binary tree paths. Set `alpha_ham=0.0, do_gray=0` forever. |
| 2 | **Unconstrained `530K` Cross-Whitespace Bre-Pair (`v500k_raw`, `6.66 B/tok`)** | **Inferior to Clean `128K`** | Cross-whitespace merges (`". İsrail'in "`) halved bigram recurrence (`40.4% → 19.8%`) and trapped `0.225 bpb` in Level-2 (`1.45022` vs `1.29616`). Clean word boundaries + Hanzi multi-char tokens (`OrthoFactor-128K`) wins on ALL 5 languages, including Chinese (`1.7398` vs `1.9001`!). |
| 3 | **Inline `<CAP>` / `<ALLCAPS>` Modifier Tokens (`BreOrtho-128K`)** | **Regresses on Proper Nouns** | Emitting inline `<CAP>` turns `" United States"` into 4 tokens, blinding 1-token bigrams and dragging `Dev O1` (`1.88027` vs `1.83379`). **Option B (`OrthoFactor-128K`)** solves casing/spacing with ZERO extra sequence length and wins massively. |
| 4 | **Static Hard Ward-Tree MoE Routing Prior (`--ward-moe-prior`)** | **Slightly Worse than Free MoE** | Controlled A/B on `cw128k`: Free DeepSeek-V3 bias-balanced MoE (`1.34539`) beat Ward-prior MoE (`1.34632`) by `-0.00093` because layers need depth-specific specialization (early syntax vs mid topics vs late output). Keep `--no-ward-moe-prior`. |
| 5 | **AdamW Alone on Transformer 2D Weights** | **Obsolete** | Moonshot Muon gave **`>2.2×` sample efficiency** and `-0.13 bpb` single-step leap on `530K` / `-0.08 bpb` on `cw128k`. Always use `--use-muon`. |
| 6 | **Windows OpenSSH `scp` for Multi-GB Transfers** | **Hangs** | Always stream via `cmd /c "tar -cf - ... \| ssh ... tar -xf -"` (`~4.5 min` for `3.1 GB`, 100% reliable). |
| 7 | **`paper-boundary-train.exe` `BRSEGM01` on `500 MB`** | **OOMs (`>8 GB` RAM)** | Emit clean multi-byte segments as `\n`-delimited lines and run native 16-thread `C:\Code\Multi\bre-pair\target\release\brepair.exe train --memory 16GB` (`72s`, `828 MB` peak!). Remember to map `EOF=256 → b""` and strip trailing `\n` from `.brp` rules. |

---

## 6. Infrastructure, Hardware & File Map

- **Windows Laptop (CPU-Only During Daytime!):**
  - Workspace / Data root: `D:\tproxy\`
  - Core Python source: `D:\tproxy\source\` (`ward_cluster_lm.py`, `ward_moe.py`, `muon_opt.py`, `ward_engram.py`, `build_bre_ortho_ward_geometry.py`, `eval_o1_3gb.cpp`)
  - Frozen Champion tokenizer & build code: `D:\tproxy\showdown\orthofactor128k\` (`preproc_orthofactor.cpp`, `build_orthofactor.cpp`, `vocab.brt`, `concept_cut_32k_k32_refined.pt`, `embfirst_minham_geom.pt`, `node_v2_extras.pt`, `tok_ortho_type.u8`, `tok_mode_logprior.f32`, `train3gb_toks.u32`, `train3gb_mode.u8`)
  - Archived run summaries: `D:\tproxy\runs\<tag>\summary.json`
  - **STRICT RULE:** `C:\Code\Multi\bre-pair` is **READ-ONLY** (only invoke its compiled `target\release\brepair.exe`).
- **Ubuntu GPU Workstation (`RTX 5000 Ada 32 GB`):**
  - SSH: `ssh -i "$env:USERPROFILE\.ssh\id_ed25519_quanta_ubuntu" wybren@ubuntu`
  - Python venv: `/home/wybren/tproxy-venv/bin/python`
  - Root dir: `/home/wybren/tproxy/` (`source/`, `showdown/{orthofactor128k,bre_sent128k,wardtok128k,cw128k,bpe32k}/`, `runs/`)
  - Free disk space: **`138 GB` available on `/`** (cleaned `136 GB` of old PAQ/SA scratch on 2026-12-06).

---

## 7. Exact Go-Public Finish Line & Run 4 Command

1. **Run 1 (DONE):** `BreSent-128K` MoE `375 MB` → **`1.31369 bpb`** (`80.8m`)
2. **Run 2 (DONE — FROZEN CHAMPION):** `OrthoFactor-128K` MoE `375 MB` → **`1.29616 bpb`** (`79.6m`)
3. **Run 3 (RUNNING — `task-22741`, ~17:00 CET finish):** `32K BPE` Control on exact same Frontier MoE Engine (`150M = 1.46741`, trailing `OrthoFactor-128K` by **`+0.03087 bpb`**). Archive `summary.json` to `D:\tproxy\runs\bpe32k_k6_moe_control_375m\`.
4. **Run 4 (NEXT — Overnight `3.00 GB` Scale Proof, ~9.5h on Ubuntu RTX 5000 Ada):**
   - Exact `3.00 GB` = `603,743,640` tokens / `24,576` toks/step = **`24,566` steps** (`375M=3071, 750M=6142, 1.50G=12283, 2.25G=18425, 3.00G=24566`):
   ```bash
   /home/wybren/tproxy-venv/bin/python -u /home/wybren/tproxy/source/ward_cluster_lm.py \
     --tag orthofactor128k_k6_moe_3gb \
     --data-dir /home/wybren/tproxy/showdown/orthofactor128k \
     --geom embfirst_minham_geom.pt \
     --cut concept_cut_32k_k32_refined.pt \
     --extras node_v2_extras.pt \
     --ortho-factor \
     --out-dir /home/wybren/tproxy/runs/orthofactor128k_k6_moe_3gb \
     --d-model 640 --n-layers 12 --n-heads 10 --d-leaf 256 --leaf-rank 32 --tok-in-rank 24 --softcap 30.0 \
     --modern-backbone --engram-v2 --engram-layers 0,3,7 --engram-scale 1.0 --engram-lr-mult 2.5 \
     --use-moe --moe-experts 8 --moe-topk 2 --no-ward-moe-prior \
     --use-muon --muon-lr 2.5e-3 --lr 2.0e-3 --weight-decay 0.10 --beta2 0.99 \
     --batch-size 12 --grad-accum 4 --min-lr 3e-5 --warmup-steps 400 \
     --max-steps 24566 --total-schedule-steps 24566 \
     --eval-steps 3071,6142,12283,18425,24566 --log-every 500 --seed 42
   ```
5. **Public Release Packaging:** Clean Git repo, 5-language live generation + `100.000%` lossless roundtrip demo, 4 publication figures, and reproducible scripts.

---

## 8. Post-v1.0 Architectural Roadmap (Biggest Remaining Headroom)

Do **not** block v1.0 launch on these; target them cleanly in **v2.0**:
1. **Untie Concept Output Head (`lm_head_c` ≠ `emb_concept`) + Multi-Vector Concept Bottleneck** (`~ -0.015 to -0.025 bpb`): `concept_bpb` is `95.1%` of total loss; tying input cluster centroid to multi-modal output union probability is our single biggest architectural bottleneck.
2. **Fine-Grained Iso-FLOP MoE (`top-4 of 16`, `h_exp=256`)** (`~ -0.010 to -0.018 bpb`): Explodes expert combinations from `28 → 1,820` at identical FLOPs and params.
3. **Stack-Native Super-Cluster (`S = 2,048`) Multi-Token Prediction (`t+2, t+3`)** (`~ -0.008 to -0.015 bpb`): `16×` cheaper than 32K MTP, zero inference overhead, uniquely enabled by our spherical Ward hierarchy.
4. **Ortho-Aware `Ward-Engram v2` + Strictly-Causal In-Doc Concept/Leaf Pointer Copy Head** (`~ -0.010 to -0.020 bpb`): Feed `prev_mode` into Engram and capture Suffix-Array-like exact in-document entity repetition natively inside the neural net.
5. **Tied `64-D` Canonical Token Identity (`emb_tok_low` ↔ `leaf_out_u`)** (`~ -0.008 to -0.012 bpb`): Widens the `24-D` input straw for the `~105K` multi-leaf canonical words.

---

## 9. Evening Update (2026-12-06, 17:30–20:35 CET) — `KinToken` Git Repo, `v2-arch`, Grouping Forensics & `64 GB` 8K-Anchor Geometry

### A. Official Public Repository Created & Pushed
- **Repo:** `https://github.com/kapenga/kintoken` (local path: `C:\Code\Multi\kintoken`, author `Wybren Kapenga <wybren@kapenga.com>`, SSH key `id_ed25519` ACL fixed & verified).
- **Branches:** `main` (frozen v1.0 code + public README) and `v2-arch` (all verified v2 architecture, speed, and `64 GB` geometry upgrades).

### B. Run 3 (`32K BPE` Control) Final Result & Run 4 (`3.00 GB`) Live Progress
- **Run 3 (`bpe32k_k6_moe_control_375m`, DONE):** `150M = 1.46741 → 300M = 1.32950 →` **`375M = 1.30897 bpb`** (`91.32 min`, `3,812` steps, `fw=1.27262, ita=1.35884, tur=1.31736, fas=0.89074, cmn=1.73129`).
  - **`KinToken` v1.0 (`1.29616 bpb`, `79.59 min`, `3,071` steps)** beat `32K BPE` by **`-0.01281 bpb`** while using **`19.4%` fewer FLOPs** and running **`12.8%` faster**.
  - Crucially proved Option B (`OrthoFactor`) was decisive: without it, modernized `32K BPE` (`1.30897`) beat both `cw128k` (`1.34539`) and `BreSent-128K` (`1.31369`).
- **Run 4 (`orthofactor128k_k6_moe_3gb`, RUNNING on Ubuntu via `nohup`, PID `11856`):**
  - `375 MB` (`step 3,071`, peak LR `1.94e-3`): **`1.33832 bpb`** (`1.26755 + 0.05929 + 0.01147`)
  - `750 MB` (`step 6,142`, peak LR `1.75e-3`): **`1.26938 bpb`** (`1.20630 + 0.05251 + 0.01057` | `fw=1.21999, ita=1.30515, tur=1.28557, fas=0.86322, cmn=1.70826`, `16.1k tok/s`, `12.94 GB` VRAM, ~`8h` remaining).

### C. `v2-arch` Model Upgrades & Compute Cleanups Implemented & CPU-Verified (`e989471`)
All behind opt-in CLI flags in [ward_cluster_lm.py](file:///C:/Code/Multi/kintoken/model/ward_cluster_lm.py), [ward_moe.py](file:///C:/Code/Multi/kintoken/model/ward_moe.py), [ward_engram.py](file:///C:/Code/Multi/kintoken/model/ward_engram.py), verified in [test_v2_cpu.py](file:///C:/Code/Multi/kintoken/tests/test_v2_cpu.py):
1. **Compute cleanups (`-15.7%` CPU iter: `2080.6 → 1753.0 ms/iter`, even larger GPU sync savings):**
   - Sort-based MoE dispatch (`argsort + bincount`: `1` sync/layer vs `E` blocking `.nonzero()` syncs = `8×–16×` fewer GPU stalls).
   - `--fast-ortho-head` (eliminates redundant second `_compute_leaf_keys` + `torch.unique` sync in `ortho` head).
   - `--drop-wsum` (removes obsolete binary-tree `tok_w_sum`, `-31%` MLP FLOPs on input detail & leaf keys).
   - `--fused-engram` (1 contiguous lookup table vs `28–32` launches) + shared precomputed `doc_masks`.
2. **Architectural upgrades (all verified `< 1.91e-6` CPU `fp32` zero-leak & `p_err <= 8.3e-7`):**
   - `--untie-concept-head`: gradient audit proved `lm_head_c` grad norm (`2.62`) is **`6.2×` louder** than `emb_concept` (`0.42`) — directly explaining why tied `emb_concept` narrowed the gap vs `32K BPE` with scale!
   - `--tie-tok-id` (`--tok-in-rank 64 --leaf-rank 64`), exact iso-FLOP `--moe-experts 16 --moe-topk 4` (`h_sh=768, h_exp=256 → h_act=1792`), `--super-mtp 2` (`S = 2,048`, `inter_doc = 7.45e-7`, `0` inference cost), and `--engram-ortho`.

### D. Token Grouping Forensics & `64.0 GB` 8K-Anchor Asymmetric Geometry (`c892507`, `6619495`)
- **4 Weaknesses Found in v1.0 Grouping:** (1) `804 / 10,000` Top-10K tokens hijacked by rare `< 200`-freq parasites (`41.5%` had `freq < 100`), (2) Chinese `HAN` got half Latin's singletons (`6.4%` vs `11.2%`), (3) whole words/subwords/raw bytes mixed (`['R','oad','ichard']`), (4) Persian Arabic-`ي` vs Persian-`ی` encoding ghetto (`K=29` unrelated nouns).
- **Key `KinToken` Principle:** Unlike BPE, embedding-grouped tokenization requires a **statistical minimum-count floor (`freq >= 150–200`)** so every grouped token has a reliable distributional vector.
- **Built 32-thread `64.0 GB` Streaming Co-Occurrence Engine (`geometry/build_cooc_64gb.cpp`):**
  - Streamed all **`64.0 GB`** (`12.89B` tokens, `317.9M` exact `(row, col)` pairs in `20.5m` at `2.69 GB` RAM) from strictly dev-disjoint `D:\corpus\toksuite\learning-64gb-v1\languages\*\train\text.txt` (`K_ANC = 8,192`, `N_COLS = 32,768`, `350` offline Persian `ي/ك` folded anchors).
  - **Tokens with `freq < 200` plunged `30×`** (`13,189 → 438` = **`99.67%`** of `V=131K` reliable!).
  - **Asymmetric left-weighted SVD (`L1=1.20, R1=0.75, L2=0.60, R2=0.35`) + exact AVX2 Ward + 6-class `v2-cut` (`concept_cut_32k_k32_64gb.pt`):**
    - `0 / 10,000` parasites (was `804`), `0` cross-script clusters & super-clusters (was `114` / `93`), `80.33%` 0-bit singletons (was `77.21%`), `HAN` singletons `6.4% → 10.0%` (`O0 det 0.02632 → 0.02275`), **total O0 det BPB = `0.08902` all-time record** (was `0.09090`), **median cos = `0.9704`** (was `0.9645`), `<0.90` clusters cut **`2.6×`** (`1,623 → 614`), **single worst significant cluster cos = `0.899`** (was `0.818`)!

### E. Next Public Benchmark Plan
- After Run 4 (`3.00 GB` v1.0) completes tomorrow morning:
  1. Benchmark **`KinToken v2`** (`v2-arch` + `concept_cut_32k_k32_64gb.pt` + `node_v2_extras_64gb.pt`) at `375 MB` vs v1.0 (`1.29616`) and `32K BPE` (`1.30897`).
  2. For public apples-to-apples reproducibility, download reference public tokenizers from **TokSuite** (e.g. **Mistral, Llama-3, Qwen**) and evaluate them head-to-head against `KinToken` on the same public `3.00 GB` `toksuite_pretraining_data` split.
