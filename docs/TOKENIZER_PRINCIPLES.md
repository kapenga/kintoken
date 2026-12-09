# KinToken Tokenizer Principles: The 3 Pillars

> **Core Rule:** Raw compression (`bytes/token`) is **NOT** the primary objective of an LLM tokenizer. It is a downstream FLOPs and context-window multiplier that only helps **after** the 3 Pillars below are satisfied. Chasing `B/tok` at the expense of Pillar 1 or Pillar 2 degrades real neural LM BPB.

Every candidate tokenizer built for KinToken must pass automated pre-training verification across all **3 Pillars** before spending GPU hours.

---

## Pillar 1 — Parsing Stability (Context-Invariant Canonicalization) *[Most Important]*

**Principle:** When the same underlying text or concept appears in different contexts, the tokenizer must present the **exact same token ID and boundary offset** to the language model. If identical expressions (`x`, `\section`, `the function`, `uint32_t`) receive different token IDs depending on neighboring characters or words, attention induction heads, `InDocCopy`, and `Engram` fail to recognize that the model has already seen the exact same situation.

**How we measure it (`scripts/eval_suffix_stability.py`):**
1. **Suffix-Array Neighbor Stability (`LCP ≥ 12`):** Sort all byte suffixes of the held-out dev corpus; for adjacent suffixes sharing ≥12 bytes of identical right context, measure the fraction with identical `(token_id, offset_within_token)`.
2. **Cross-Left-Context Stability (`Hard DiffLeft`):** Restrict to pairs where the preceding byte *differs* (`raw[p1 - 1] != raw[p2 - 1]`). This directly exposes boundary-shift domino effects (e.g., overlapping multi-word Viterbi phrases shifting every downstream token boundary).
3. **Append Stability & In-Doc Repeat Rate (`1g_rep` / `2g_rep`):** Measure how consistently repeated tokens and bigrams align inside documents.

**Design rules for Pillar 1:**
- **Factorized Option-B Surface Orthography** *improves* Pillar 1 beyond standard BPE by collapsing surface case/leading-space variants (`The / the / THE / NoSp`) onto one canonical token ID.
- **Universal Leading-Space Attachment:** Every structural atom owns at most its single leading space — **never** a trailing space (which steals the next word's space and flips its token ID).
- **No Unconstrained Overlapping Multi-Word Viterbi:** Allowing both `(A, B)` and `(B, C)` in global Viterbi causes left-context changes (`X B C` vs `A B C`) to cascade shifts across an entire clause. Any multi-word merging MUST be **synchronizing** (e.g., bipartite disjoint-set `LeftSet ∩ RightSet = ∅` so overlaps are mathematically impossible).
- **Release Gate:** Must **match or beat in-domain BPE** on `LCP ≥ 12` and `Hard DiffLeft` stability before GPU training.

---

## Pillar 2 — Structural & Semantic Boundary Alignment (Compositional Purity)

**Principle:** Token cuts must fall on true linguistic, mathematical, and syntactic seams — **never** slicing across UTF-8 characters, `\LaTeX` macro names, or code identifiers, and **never** gluing syntax delimiters onto adjacent letters, variables, or prose words.

**How we measure it:**
1. **0% Cross-Boundary Franken-Tokens:** No token may mix incompatible structural classes (e.g. `\s`+`ection{`, `-x^{`, ` x+`, `)$ is $`, `\t\includegraphics[width=`, `", "`, `". "`).
2. **Strict Single-Digit Arithmetic (`0..9` / ` 0.. 9`):** Never merge multi-digit numbers (`12`, `2024`, `3.14`), preserving digit-by-digit place-value alignment for math & reasoning.
3. **Intact Structural Atoms:** Enforce non-crossing atomic partitioning across:
   - Option-B lowercase prose words (and strictly synchronizing phrases)
   - Intact `\LaTeX` macros (`\\[A-Za-z]+`)
   - Intact code identifiers (`[A-Za-z_][A-Za-z0-9_]*`)
   - Single digits (`0..9` or `" 0".." 9"`)
   - Pure operator / punctuation runs (`==`, `!=`, `<=`, `>=`, `->`, `^{`, `_{`, `$$`)
   - Pure indentation / newline runs (`"  "`, `"    "`, `"\n\n"`, `"\r\n"`)
4. **100.000% Byte-Exact Lossless Roundtrip:** Verified byte-for-byte over the entire held-out dev corpus before any downstream step.

**Why it matters:** Even a stably parsed Franken-token (`-x^{`, `\sqrt{x^`) breaks compositional generalization across equations, proofs, and code.

---

## Pillar 3 — Uniform Information Density & Balanced Support (Rényi Efficiency / Warm Softmax)

**Principle:** Information per token should be smooth and evenly distributed across the active output vocabulary, with **zero cold-tail softmax deadweight** and **high conditional predictability**.

**How we measure it:**
1. **Warm Concept Coverage (`<100×` Cold Tail = `~0.00%`):** Nearly 100% of active concept softmax slots (`C = 32K–64K`) must be frequently observed during training so every output row receives dense gradients. (Contrast flat `131K–152K` vocabularies like Tekken/Qwen3 where `~70%` of softmax rows see `<100×` examples at 375 MB–1 GB!)
2. **Balanced Unigram / Rényi Efficiency & Low Static Leaf Cost (`O0_det`):** Avoid mixing tiny 1-byte fallbacks with hyper-rare 20-byte idioms; keep leaf entropy `O0_det ≈ 0.10–0.12 bpb` and singleton mass `~78–83%`.
3. **Embedding-Agnostic Conditional Predictability (`O1_TOTAL`):** Score candidate `V → C` concept groupings (`PPMI-SVD`, `GloVe`, `Dir-SGNS`, `Causal-LM W_out`, `Hybrid Ensemble`) on balanced held-out `O1_TOTAL = H(c_t | c_{t-1}) + H(v_t | c_t, v_{t-1})`, which cannot be gamed by shifting bits between levels.

**Why KinToken uniquely solves Pillar 3:** Standard flat tokenizers must choose between a tiny `32K` vocabulary (weak Pillar 2 / short context) or a bloated `150K–450K` vocabulary (broken Pillar 3 / cold softmax tail). KinToken's `V → C` distributional semantic grouping keeps `C = 32K–64K` warm while giving the vocabulary `V = 256K–448K` clean capacity for intact words, LaTeX macros, and code identifiers — **provided Pillars 1 and 2 are never violated**.

---

## Empirical Validation (5-Domain STEM Benchmark: `math | arxiv | code | reasoning | english`)

| Tokenizer Variant | Dev `B/tok` | Pillar 1: `LCP ≥ 12` Stability | Pillar 1: Hard `DiffLeft` Stability | Pillar 2: Franken-Tokens | Real `375 MB` LM Result |
|---|---:|---:|---:|---:|---|
| `KinToken v1 (448K, unconstrained multi)` | `5.137` | `63.82%` | `31.78%` | `15.2%` (`18.9%` arXiv) | `1.17068 bpb` (`+0.0377` vs BPE; won English, lost arXiv/reasoning) |
| `KinToken v2.1 (256K, boundary-pure 2w Viterbi)` | `4.187` | `71.15%` | `43.60%` | `0.0%` | Fixed Pillar 2, but overlapping 2-word Viterbi still hurt Pillar 1 |
| `KinToken v2.3 (256K, bipartite sync 2w)` | `3.930` | `78.44%` | `54.34%` | `0.0%` | Eliminated domino shifts, but merging determiner+noun still split every noun into ~10 IDs |
| **`In-Domain 32K BPE` (Control)** | `3.691` | `87.03%` | `62.98%` | `~0%` | `1.13297 bpb` (`375 MB`) / `1.02561 bpb` (`750 MB`) |
| `KinToken v2.4 (192K, 400 MB PMI)` | `3.617` | `88.06%` | `67.85%` | `0.0%` | Skipped: 400 MB scan too small + branch-5 space leak hurt `B/tok` |
| **`KinToken v3-c3 (256K, 15 GB 3-Pillar Champion)`** | **`3.719`** | **`88.15%` (5/5)** | **`67.96%` (5/5)** | **`0.0%`** | **10/10 Pillar-1 wins over BPE (`reasoning DiffLeft 72.98%`, `+10.06%`!), `7,306` cross-domain 2/3/4W High-PMI compounds, beats BPE & Qwen3 `B/tok` with strict single-digit `0..9`!** |

> **Full Reproducible Pipeline:** See **[TOKENIZER_BUILD_PLAYBOOK.md](TOKENIZER_BUILD_PLAYBOOK.md)** for exact Windows & Linux `4× H200` build commands and automated release gates.
