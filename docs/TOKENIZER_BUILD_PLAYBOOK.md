# KinToken-Reason Tokenizer Build Playbook (Reproducible 3-Pillar Pipeline)

> **Purpose:** One permanent, end-to-end, cross-platform (Windows MSVC & Linux `g++` for `4× H200`) recipe for building, verifying, and semantically grouping a **3-Pillar-compliant KinToken-Reason vocabulary** — so we never repeat exploratory tokenizer debugging again.

See **[TOKENIZER_PRINCIPLES.md](TOKENIZER_PRINCIPLES.md)** for the theoretical foundation behind the 3 Pillars (*1. Parsing Stability*, *2. Structural & Semantic Boundary Alignment*, *3. Uniform Information Density & Balanced Support*).

---

## Locked Architectural Rules (Proven Across Cycles 1–4)

1. **Corpus Scale Floor (`≥ 15 GB` Stratified Discovery, `≥ 32–64 GB` Co-Occurrence):**
   - Never build a `>128K` vocabulary from `<8 GB` of text — small local scans overfit dataset boilerplate (`"output pipe"`, `"user submission"`, `"single integer"`).
   - Always scan **`≥ 15 GB` (`3.0 GB × 5 domains`: `math`, `arxiv`, `code`, `reasoning`, `english`)** with per-domain bitmask (`dom_mask`) and chunk-support tracking.
2. **Boundary-Pure Atomic Pre-Segmentation (`--boundary-pure`):**
   - **Universal Leading-Space Attachment:** Every structural atom owns at most its single leading space (`" ("`, `" ="`, `" \\frac"`, `" 0".." 9"`, `" A".." Z"`). Trailing-space thieves (`", "`, `". "`, `" = "`) are strictly forbidden.
   - **Canonical Operators ONLY (`CANON_OPS`):** Allow single-char leading-space ops and canonical multi-char programming/math ops (`==`, `!=`, `<=`, `>=`, `->`, `=>`, `::`, `+=`, `-=`, `*=`, `/=`, `**`, `//`, `/*`, `*/`, `&&`, `||`, `<<`, `>>`, `^{`, `_{`, `\\{`, `\\}`, `\\\\`, `$$`, `...`, ` ``` `). **Strictly forbid** arbitrary overlapping delimiter pairs (`((`, `))`, `)(`, `(-`, `)-`, `),`, `).`, `};`) — those cost `-4%` to `-6%` Hard `DiffLeft` stability on reasoning!
   - **Atomic Newline+Indentation (Even + Odd):** `\r?\n` + `1..16` spaces (`"\n "`..`"\n                "`), `\n\n` + `1..8` spaces, and `\n\t`..`\n\t\t\t\t` are EM-protected atomic tokens! Because the next word steals 1 leading space (`" let"`), 4/8/12/16-space code indentation becomes **odd** runs (`"\n   "`, `"\n       "`, `"\n           "`, `"\n               "`) — explicitly protecting both even and odd runs prevents `\n` + spaces splitting in Python/Rust/JS/C++.
   - **Strict Single-Digit Arithmetic:** `0..9` and `" 0".." 9"` only — never merge multi-digit numbers.
   - **Intact `\LaTeX` Macros + Clean `camelCase`/`PascalCase`/`snake_case` Ortho-Routing (`v3.2`):** Keep `\\[A-Za-z]+` intact, and split mixed-case / `snake_case` code identifiers at case transitions (`[a-z][A-Z]`, `[A-Z]+[A-Z][a-z]`, preserving `APIs`/`URLs`/`PRs`) and `_` so every piece (`applyShiftStrategy` → `(' apply', m=0) + (' shift', m=3) + (' strategy', m=3)`, `TensorFlow` → `(' tensor', m=1) + (' flow', m=3)`, `XMLHttpRequest` → `(' xml', m=5) + (' http', m=3) + (' request', m=3)`) shares its exact canonical semantic token ID with prose!
   - **Unified Bare-Word Option-B Factorization (`v3.2`):** Route *all* standalone bare words (`len >= 2`, including after `{ ( [ . / _` and before `. ( [ : = } /`) through canonical `LATIN_FULL` `mode=2/3/5` (`' word'`), eliminating redundant bare-twin tokens (`ortho_type=3`) so `api`, `/api/`, `api.`, and `(born)` share the exact same token ID, concept cluster, and `InDocCopy` entry!
   - **Clean English Contractions & Single UTF-8 Codepoints:** `'s`, `'t`, `'re`, `'ve`, `'ll`, `'d`, `'m` stay intact; non-ASCII symbols (`—`, `–`, `→`, `≤`, `≥`, `á`, `é`, `ü`) are discovered per-codepoint with optional leading space.
   - **Option-B 6-Mode Factorized Surface Orthography:** Collapses `" word"`, `" Word"`, `"word"`, `"Word"`, `" WORD"`, `"WORD"` onto one canonical ID, boosting Pillar 1 stability *above* BPE.
   - **Train/Dev Encoder Parity Guard:** `boundary_pure` is a mandatory non-default argument in both `build_sci_orthofactor.cpp` and `build_sci_cooc_64gb.cpp` so train, dev, and co-occurrence streams can *never* diverge.
3. **High-PMI Cross-Domain 2-, 3-, and 4-Word Semantic Compounds:**
   - **NEVER** allow arbitrary overlapping 2-word Viterbi merges (`" of the"`, `" the function"`) — they destroy Pillar 1 stability (`-16%` to `-31%`).
   - Admit **only** genuine non-stopword High-PMI semantic entities:
     - **2-word:** `count ≥ 300`, `dom_mask ≥ 2`, `chunks ≥ 25`, `PMI ≥ 8.0`, `max(P(w2|w1), P(w1|w2)) ≥ 0.15` (e.g. `' machine learning'`, `' binary search'`, `' standard deviation'`, `' square root'`, `' united states'`, `' new york'`).
     - **3-word:** `count ≥ 200`, `dom_mask ≥ 3`, `chunks ≥ 20`, `PMI₃ ≥ 14.5`, bidirectional `min(stick_L, stick_R) ≥ 0.15` (e.g. `' degrees of freedom'`, `' numerator and denominator'`, `' loss of generality'`, `' new york city'`).
     - **4-word:** `count ≥ 150`, `dom_mask ≥ 3`, `chunks ≥ 15`, `PMI₄ ≥ 20.0`, bidirectional `min(stick_L, stick_R) ≥ 0.25` (e.g. `' fundamental theorem of calculus'`, `' systems of linear equations'`, `' acceleration due to gravity'`).

---

## One-Command End-to-End Driver (`scripts/build_kintoken_v32.py`)

For full zero-dependency reproducibility on **any** corpus (auto-compiles C++20 tools on Linux or Windows, runs 15 GB discovery with native morphological subwords, 5-stage `--boundary-pure` EM + `100.000%` lossless dev verification, Pillar-1 Suffix-Array Stability Gate, co-occurrence streaming, and script-pure `8K` Core Concept cut `cut_winner.pt`):

```bash
# 5-Domain STEM (128K -> 8K):
python -u scripts/build_kintoken_v32.py \
  --lang-root /data/sci_64gb_v1/languages --win-dir /data/sci_64gb_v1/windows \
  --out-dir /data/showdown/sci_v32_128k --domains math,arxiv,code,reasoning,english \
  --vocab-size 131072 --concepts 8192 --discover-gb-per-dom 3.0 --cooc-gb-per-dom 5.0 --min-comp-ndom 2

# 5-Language TokSuite (128K -> 8K):
python -u scripts/build_kintoken_v32.py \
  --lang-root /data/toksuite/learning-64gb-v1/languages --win-dir /data/toksuite/windows \
  --out-dir /data/showdown/toksuite_v32_128k --domains fw_edu,ita_Latn,tur_Latn,fas_Arab,cmn_Hani \
  --vocab-size 131072 --concepts 8192 --discover-gb-per-dom 3.0 --cooc-gb-per-dom 3.0 \
  --min-comp-ndom 1 --n-sing 4000 --sweep-nsing 3000,4000,4500,5500
```

See **[KINTOKEN_V32_REPORT.md](KINTOKEN_V32_REPORT.md)** for the complete rationale and benchmark results.

---

## Exact 5-Step Reproducible Build Commands

### Step 0 — Compile the 3 Cross-Platform C++20 Binaries
**Linux (`4× H200` / Ubuntu):**
```bash
mkdir -p bin
g++ -O3 -std=c++20 -fopenmp -pthread tokenizer/discover_sci_candidates_15gb.cpp -o bin/discover_sci_candidates_15gb
g++ -O3 -std=c++20 -fopenmp -pthread tokenizer/build_sci_orthofactor.cpp -o bin/build_sci_orthofactor
g++ -O3 -std=c++20 -fopenmp -pthread geometry/build_sci_cooc_64gb.cpp -o bin/build_sci_cooc_64gb
```
**Windows (Visual Studio `vcvars64.bat`):**
```bat
cl /nologo /O2 /EHsc /std:c++20 /openmp tokenizer\discover_sci_candidates_15gb.cpp /Fe:bin\discover_sci_candidates_15gb.exe
cl /nologo /O2 /EHsc /std:c++20 /openmp tokenizer\build_sci_orthofactor.cpp /Fe:bin\build_sci_orthofactor.exe
cl /nologo /O2 /EHsc /std:c++20 /openmp geometry\build_sci_cooc_64gb.cpp /Fe:bin\build_sci_cooc_64gb.exe
```

### Step 1 — 15 GB Stratified Candidate & High-PMI 2/3/4-Word Discovery (`~5 min` on 32 threads)
```bash
# Optional 4th arg seeds pure lowercase morphological subwords from a prior Bre-Pair vocab.brt (or "none")
./bin/discover_sci_candidates_15gb /data/sci_64gb_v1/languages /data/showdown/sci_v3/candidates.brt 3.0 none
```

### Step 2 — 5-Stage Boundary-Pure Option-B EM Pruning + 100.000% Lossless Dev + 3 GB Encoding (`~3 min`)
```bash
# Target V = 262,144 (for C = 32,768) or 393,216 / 458,752 (for C = 65,536 on H200)
./bin/build_sci_orthofactor /data/showdown/sci_v3 /data/sci_64gb_v1/windows 262144 --boundary-pure
```
*Automatically asserts `10,000,000 / 10,000,000` (`100.000%`) byte-exact lossless dev reconstruction and prints per-domain `B/tok` + `DEV-EXACT-O0`.*

### Step 3 — Mandatory Pillar-1 Suffix-Array Stability Release Gate (`~5s`)
```bash
python -u scripts/eval_suffix_stability.py sci_v3
```
**Hard Release Gate (must pass before running co-occurrence or GPU training):**
- `100.000%` byte-exact lossless dev roundtrip
- `LCP ≥ 12 Same(ID+Off)` **≥ In-Domain 32K BPE** (`≥ 87.03%`; target `≥ 88.0%`)
- `Hard DiffLeft Same(ID+Off)` **≥ In-Domain 32K BPE** on all 5 domains (`≥ 62.98%`; target `≥ 67.5%`, reasoning `≥ 72%`)
- `0.0%` cross-boundary Franken-tokens & `≥ 99.5%` active vocabulary in 3 GB
- `B/tok` **≥ In-Domain 32K BPE** (`≥ 3.69` dev / `≥ 3.74` train)

### Step 4 — 32–64 GB Co-Occurrence + 2.0B-Token W2V Stream (`~20–45 min`)
```bash
# 6.4 GB/domain = 32 GB (pass 999 for full 64 GB on H200); dumps 1.5 GB/dom (~2B tokens) W2V stream
./bin/build_sci_cooc_64gb /data/showdown/sci_v3 /data/sci_64gb_v1/languages 1.5 cooc64g 6.4 --boundary-pure
python -c "import torch; torch.save({'V':262144,'N_INT':262143}, '/data/showdown/sci_v3/geom_flat.pt')"
```

### Step 5 — Multi-Algorithm W2V Sphere Grouping & Embedding-Agnostic `O1_TOTAL` Cut Selection (`~15 min` GPU)
```bash
# Runs PPMI-SVD + GloVe + Dir-SGNS + Causal-LM W_out + Hybrid Ensemble + Top-2 Ensemble,
# ranks all 6 on balanced 5-domain O1_TOTAL = O1_concept + O1_leaf, and sweeps n_sing!
python -u geometry/bench_w2v_embeddings.py \
  --dir /data/showdown/sci_v3 \
  --algos ppmi_svd,glove,dir_sgns,causal_lm_wout,hybrid_ensemble \
  --C 32768 --max-k 64 --n-sing 10000 --steps 12000 --glove-epochs 10 \
  --sweep-nsing 8000,10000,14000,18000
```

---

## Verified Reference Benchmark (`KinToken v3.2`, `V = 131,072 → C = 8,192`, `15 GB` Discovery, `25.5 GB` Co-Occ)

| Domain | `BPE-32K` `LCP≥12` | **`v3.2` `LCP≥12`** | `BPE-32K` `DiffLeft` | **`v3.2` `DiffLeft`** | `BPE-32K` `B/tok` | **`v3.2` `B/tok`** |
|---|---:|---:|---:|---:|---:|---:|
| `math` | `90.44%` | **`91.49%`** | `63.76%` | **`68.23%` (+4.47%)** | `3.499` | `3.484` *(1-dig)* |
| `arxiv` | `85.76%` | **`85.82%`** | `61.26%` | **`65.09%` (+3.83%)** | `3.545` | **`3.576`** |
| `code` | `85.81%` | **`87.29%`** | `62.41%` | **`65.69%` (+3.28%)** | `3.842` | **`3.951` (+2.8%, 1-dig!)** |
| `reasoning` | `88.78%` | **`91.00%`** | `62.92%` | **`72.88%` (+9.96%!)** | `3.559` | `3.511` *(1-dig)* |
| `english` | `84.36%` | **`84.57%`** | `64.57%` | **`67.20%` (+2.63%)** | `4.075` | **`4.362` (+7.0%)** |
| **OVERALL** | `87.03%` | **`88.03%` (5/5 WIN)** | `62.98%` | **`67.82%` (5/5 WIN)** | `3.691` | **`3.749` (`3.797` tr)** |

- **8K Core Concept Cut (`PPMI-SVD`, `n_sing = 2,000`):** `O1_TOTAL = 2.24299 bpb` (`c = 2.13723 + l = 0.10577`), `med_cos = 0.8689`, `sing_mass = 83.86%`, **`0` zero-train dev tokens**, `99.987%` active vocab in 3 GB.
