"""Automatic Repeating Sub-Objective Detector & MoE Routing Autopsy on KinToken v3.2.

Scans the entire exact 10.00 MB STEM dev set (2.67M tokens across math, arxiv, code, reasoning, english)
using our trained 0.97774 bpb checkpoint to answer:
  1. Which repeating structural sub-objectives carry the largest BPB & total-bit share?
       - DIGIT_FIRST, DIGIT_CONT (multi-digit carry/number continuation), POST_EQ_NUM (post-'=' numbers!)
       - LATEX_CMD, LATEX_BRACE_OPEN/CLOSE, MATH_OP
       - CODE_INDENT, CODE_BRACKET_OPEN/CLOSE, IDENT_FIRST vs IDENT_REPEAT (in-doc binding!)
       - PROSE_FUNC, PROSE_WORD_FIRST vs PROSE_WORD_REPEAT, PUNCT_OTHER
  2. Does BPB degrade with LaTeX / Code nesting depth (depth 0 vs 1 vs 2 vs 3+)?
  3. Which of the 8 existing homogeneous MoE experts specialize on each sub-objective (and where do they fail)?
  4. Automatic Mining: top repeating (prev_class, tok) & (prev_tok -> tok) high-loss sub-objectives (count >= 50)
     ranked by total bits, showing exact recoverable BPB headroom for specialized micro-NN experts!
"""
import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))

from generate import load_model_from_ckpt, decode_surface_bytes
from utils import load_brt_bytes_u32

DOMS = ["math", "arxiv", "code", "reasoning", "english"]
FUNC_WORDS = {
    b" the", b" of", b" to", b" and", b" in", b" a", b" is", b" that", b" for", b" on",
    b" with", b" as", b" by", b" be", b" are", b" from", b" this", b" an", b" or", b" at",
    b" it", b" we", b" not", b" have", b" can", b" which", b" was", b" were", b" has", b" but",
    b" if", b" then", b" than", b" also", b" into", b" their", b" its", b" all", b" more", b" such",
}
MATH_OPS = set(b"+-*/=<>^_%|&!~")
OPEN_BR = set(b"({[")
CLOSE_BR = set(b")}]")


def classify_vocab_static(tok_bytes: list[bytes]):
    """Pre-classify every token ID into static lexical properties (fast O(V))."""
    V = len(tok_bytes)
    is_digit = np.zeros(V, dtype=np.bool_)
    is_eq = np.zeros(V, dtype=np.bool_)
    is_mathop = np.zeros(V, dtype=np.bool_)
    is_latex_cmd = np.zeros(V, dtype=np.bool_)
    is_lbrace = np.zeros(V, dtype=np.bool_)
    is_rbrace = np.zeros(V, dtype=np.bool_)
    is_dollar = np.zeros(V, dtype=np.bool_)
    is_open_br = np.zeros(V, dtype=np.bool_)
    is_close_br = np.zeros(V, dtype=np.bool_)
    is_indent = np.zeros(V, dtype=np.bool_)
    is_func = np.zeros(V, dtype=np.bool_)
    is_word = np.zeros(V, dtype=np.bool_)
    is_punct = np.zeros(V, dtype=np.bool_)
    delta_brace = np.zeros(V, dtype=np.int8)
    delta_paren = np.zeros(V, dtype=np.int8)

    for tid, b in enumerate(tok_bytes):
        if not b:
            continue
        bs = b.lstrip(b" ")
        if b in FUNC_WORDS:
            is_func[tid] = True
        if b[0] == 10:  # starts with '\n'
            if all(c in (10, 32, 9) for c in b):
                is_indent[tid] = True
        if len(bs) == 1 and 48 <= bs[0] <= 57:
            is_digit[tid] = True
        elif len(bs) >= 1 and all(48 <= c <= 57 for c in bs):
            is_digit[tid] = True
        if bs in (b"=", b"==", b"!=", b":=", b"+=", b"-="):
            is_eq[tid] = True
        if len(bs) >= 2 and bs[0] == 92 and (65 <= bs[1] <= 90 or 97 <= bs[1] <= 122):  # \cmd
            is_latex_cmd[tid] = True
        if bs == b"{":
            is_lbrace[tid] = True
        if bs == b"}":
            is_rbrace[tid] = True
        if bs in (b"$", b"$$"):
            is_dollar[tid] = True
        if len(bs) == 1 and bs[0] in OPEN_BR:
            is_open_br[tid] = True
        if len(bs) == 1 and bs[0] in CLOSE_BR:
            is_close_br[tid] = True
        if len(bs) >= 1 and all(c in MATH_OPS for c in bs):
            is_mathop[tid] = True
        if len(bs) >= 2 and all((65 <= c <= 90 or 97 <= c <= 122 or c in (32, 95)) for c in bs) and any(65 <= c <= 90 or 97 <= c <= 122 for c in bs):
            is_word[tid] = True
        if not (is_digit[tid] or is_word[tid] or is_latex_cmd[tid] or is_indent[tid] or is_mathop[tid] or is_open_br[tid] or is_close_br[tid]):
            is_punct[tid] = True
        delta_brace[tid] = int(b.count(b"{")) - int(b.count(b"}"))
        delta_paren[tid] = int(b.count(b"(")) - int(b.count(b")")) + int(b.count(b"[")) - int(b.count(b"]"))

    return dict(
        is_digit=is_digit, is_eq=is_eq, is_mathop=is_mathop, is_latex_cmd=is_latex_cmd,
        is_lbrace=is_lbrace, is_rbrace=is_rbrace, is_dollar=is_dollar,
        is_open_br=is_open_br, is_close_br=is_close_br, is_indent=is_indent,
        is_func=is_func, is_word=is_word, is_punct=is_punct,
        delta_brace=delta_brace, delta_paren=delta_paren,
    )


CAT_NAMES = [
    "DIGIT_FIRST",        # 0: first digit of a number (not right after '=')
    "DIGIT_CONT",         # 1: 2nd+ digit of a multi-digit number
    "POST_EQ_NUM",        # 2: digit right after '=' / '\approx' / math op
    "LATEX_CMD",          # 3: \frac, \mathbb, \sum, \begin, \end...
    "LATEX_BRACE_OPEN",   # 4: '{' or '$'
    "LATEX_BRACE_CLOSE",  # 5: '}'
    "MATH_OP",            # 6: + - * / = < > ^ _
    "CODE_INDENT",        # 7: '\n' + spaces
    "CODE_BRACKET_OPEN",  # 8: '(' or '['
    "CODE_BRACKET_CLOSE", # 9: ')' or ']'
    "CODE_IDENT_FIRST",   # 10: first mention of a word/ident inside code doc
    "CODE_IDENT_REPEAT",  # 11: repeated mention of a word/ident inside code doc
    "PROSE_FUNC",         # 12: top-40 function/glue words
    "PROSE_WORD_FIRST",   # 13: first mention of content word in non-code doc
    "PROSE_WORD_REPEAT",  # 14: repeated mention of content word in non-code doc
    "PUNCT_OTHER",        # 15: punctuation, quotes, other
]


@torch.no_grad()
def run_autopsy(ckpt_path: Path, data_dir: Path, device: torch.device, batch_size: int = 16, max_chunks: int = 0):
    t0 = time.perf_counter()
    model, ck = load_model_from_ckpt(ckpt_path, data_dir)
    model.eval().to(device)
    _, _, _, tok_bytes = load_brt_bytes_u32(data_dir / "vocab.brt")
    V = len(tok_bytes)
    st = classify_vocab_static(tok_bytes)

    sym_id = np.fromfile(data_dir / "dev_sym_id.u32", dtype=np.uint32)
    sym_mode = np.fromfile(data_dir / "dev_sym_mode.u8", dtype=np.uint8)
    sb = np.fromfile(data_dir / "dev_sym_bytes.u8", dtype=np.uint8)
    dsym = np.fromfile(data_dir / "dev_doc_sym_offs.u64", dtype=np.uint64)
    dlang = np.fromfile(data_dir / "dev_doc_lang.u8", dtype=np.uint8)
    n_docs = len(dsym) - 1
    N_tot = len(sym_id)
    print(f"[AUTOPSY] Loaded step={ck['step']} bpb={ck['bpb']:.5f} | dev docs={n_docs:,} toks={N_tot:,} bytes={int(sb.sum()):,}", flush=True)

    # Precompute causal category, nesting depth, and repeat flag per dev token (fast NumPy pass!)
    tok_cat = np.full(N_tot, 15, dtype=np.uint8)
    tok_depth = np.zeros(N_tot, dtype=np.uint8)  # 0, 1, 2, 3+
    tok_in_math = np.zeros(N_tot, dtype=np.uint8)

    is_digit = st["is_digit"]; is_eq = st["is_eq"]; is_mathop = st["is_mathop"]
    is_latex_cmd = st["is_latex_cmd"]; is_lbrace = st["is_lbrace"]; is_rbrace = st["is_rbrace"]
    is_dollar = st["is_dollar"]; is_open_br = st["is_open_br"]; is_close_br = st["is_close_br"]
    is_indent = st["is_indent"]; is_func = st["is_func"]; is_word = st["is_word"]
    d_br = st["delta_brace"]; d_pa = st["delta_paren"]

    for di in range(n_docs):
        s0, s1 = int(dsym[di]), int(dsym[di + 1])
        lg = int(dlang[di])
        is_code = (lg == 2)
        seen = set()
        depth_b = 0
        depth_p = 0
        in_math = 0
        prev_tid = -1
        for p in range(s0, s1):
            tid = int(sym_id[p])
            cur_d = max(0, depth_b) + max(0, depth_p)
            tok_depth[p] = min(3, cur_d)
            tok_in_math[p] = in_math

            if is_digit[tid]:
                if prev_tid >= 0 and is_digit[prev_tid]:
                    c = 1  # DIGIT_CONT
                elif prev_tid >= 0 and (is_eq[prev_tid] or is_mathop[prev_tid]):
                    c = 2  # POST_EQ_NUM
                else:
                    c = 0  # DIGIT_FIRST
            elif is_latex_cmd[tid]:
                c = 3
            elif is_lbrace[tid] or is_dollar[tid]:
                c = 4
            elif is_rbrace[tid]:
                c = 5
            elif is_mathop[tid]:
                c = 6
            elif is_indent[tid]:
                c = 7
            elif is_open_br[tid]:
                c = 8
            elif is_close_br[tid]:
                c = 9
            elif is_func[tid]:
                c = 12
            elif is_word[tid]:
                was_seen = tid in seen
                if is_code:
                    c = 11 if was_seen else 10
                else:
                    c = 14 if was_seen else 13
            else:
                c = 15
            tok_cat[p] = c
            seen.add(tid)
            depth_b = max(0, depth_b + int(d_br[tid]))
            depth_p = max(0, depth_p + int(d_pa[tid]))
            if is_dollar[tid]:
                in_math ^= 1
            prev_tid = tid

    # Hook MoE routers at layers 0, 5, 11 to record top-1 expert routing per category!
    monitored_layers = (0, 5, 11)
    router_top1 = {}
    hooks = []
    def _make_hook(li):
        def _hk(mod, inp, out):
            # out is router logits [B, S, E]
            disp = out.float() + model.blocks[li].moe.expert_bias.view(1, 1, -1)
            router_top1[li] = disp.argmax(dim=-1).detach()  # [B, S]
        return _hk
    for li in monitored_layers:
        hooks.append(model.blocks[li].moe.router.register_forward_hook(_make_hook(li)))

    # Accumulators
    n_cat = len(CAT_NAMES)
    cat_bits = np.zeros(n_cat, dtype=np.float64)
    cat_cbits = np.zeros(n_cat, dtype=np.float64)
    cat_dbits = np.zeros(n_cat, dtype=np.float64)
    cat_mbits = np.zeros(n_cat, dtype=np.float64)
    cat_bytes = np.zeros(n_cat, dtype=np.int64)
    cat_cnt = np.zeros(n_cat, dtype=np.int64)

    # Per-domain x category
    dom_cat_bits = np.zeros((5, n_cat), dtype=np.float64)
    dom_cat_bytes = np.zeros((5, n_cat), dtype=np.int64)

    # Nesting depth x (math/arxiv vs code)
    depth_bits = np.zeros((5, 4), dtype=np.float64)
    depth_bytes = np.zeros((5, 4), dtype=np.int64)
    depth_cnt = np.zeros((5, 4), dtype=np.int64)

    # Inside $...$ math vs outside (on math & arxiv & reasoning)
    inmath_bits = np.zeros((5, 2), dtype=np.float64)
    inmath_bytes = np.zeros((5, 2), dtype=np.int64)

    # MoE routing counts: [len(monitored), n_cat, E=8]
    moe_cat_exp = np.zeros((len(monitored_layers), n_cat, 8), dtype=np.int64)

    # Auto-mined repeating (prev_cat, target_tok) and (prev_tok, target_tok) high-loss buckets
    tok_bits_tot = np.zeros(V, dtype=np.float64)
    tok_bytes_tot = np.zeros(V, dtype=np.int64)
    tok_cnt_tot = np.zeros(V, dtype=np.int64)
    # Bigram transition (prev_cat -> cur_cat) bits & bytes
    trans_bits = np.zeros((n_cat, n_cat), dtype=np.float64)
    trans_bytes = np.zeros((n_cat, n_cat), dtype=np.int64)
    trans_cnt = np.zeros((n_cat, n_cat), dtype=np.int64)

    # Exact per-token evaluation over all chunks
    inv_ln2 = 1.0 / math.log(2.0)
    W_leaf_all = model.materialize_all_leaf_keys(chunk=131072)
    chunks = []
    for di in range(n_docs):
        s0, s1 = int(dsym[di]), int(dsym[di + 1])
        lg = int(dlang[di])
        p = s0
        while p < s1:
            e = min(s1, p + 1024)
            chunks.append((di, p, e, lg))
            p = e
    if max_chunks > 0:
        chunks = chunks[:max_chunks]

    tot_bits = 0.0
    tot_bytes = 0
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        B = len(batch)
        S = max(e - s for _, s, e, _ in batch)
        toks_t = torch.full((B, S), model.bos_id, device=device, dtype=torch.long)
        modes_t = torch.full((B, S), 6, device=device, dtype=torch.long)
        for bi, (_, s0, s1, _) in enumerate(batch):
            L = s1 - s0
            toks_t[bi, :L] = torch.from_numpy(sym_id[s0:s1].astype(np.int64))
            modes_t[bi, :L] = torch.from_numpy(sym_mode[s0:s1].astype(np.int64))

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h_core, prev_det, e_ngram = model.encode_streams(toks_t, modes=modes_t)

        # Compute per-position exact bits [B, S] for concept, leaf, ortho!
        for bi, (_, s0, s1, lg) in enumerate(batch):
            L = s1 - s0
            t_sub = toks_t[bi:bi + 1, :L]
            m_sub = modes_t[bi:bi + 1, :L]
            h_sub = h_core[bi:bi + 1, :L]
            pd_sub = prev_det[bi:bi + 1, :L]
            en_sub = e_ngram[bi:bi + 1, :L] if e_ngram is not None else None

            # 1. Concept CE per pos
            lc = model.compute_concept_logits(h_sub, toks=t_sub)[0]  # [L, C]
            tgt_c = model.leaf_to_concept[t_sub[0]]
            cb = (F.cross_entropy(lc, tgt_c, reduction="none") * inv_ln2).cpu().numpy()

            # 2. Leaf CE per pos (0 on singletons!)
            db = np.zeros(L, dtype=np.float64)
            kc = model.cluster_size[tgt_c]
            is_mul = kc > 1
            if is_mul.any():
                _, ld = model.compute_cluster_leaf_loss(h_sub, pd_sub, en_sub, t_sub, W_leaf_all=W_leaf_all)
                pos_m = is_mul.nonzero(as_tuple=True)[0]
                tslot = model.leaf_slot[t_sub[0, pos_m]]
                db_m = (F.cross_entropy(ld, tslot, reduction="none") * inv_ln2).cpu().numpy()
                db[pos_m.cpu().numpy()] = db_m

            # 3. Ortho CE per pos (0 on FIXED!)
            mb = np.zeros(L, dtype=np.float64)
            ot_s = model.ortho_types[t_sub[0]]
            is_act = ot_s > 0
            if is_act.any():
                _, lm = model.compute_ortho_loss(h_sub, pd_sub, t_sub, m_sub, W_leaf_all=W_leaf_all)
                pos_a = is_act.nonzero(as_tuple=True)[0]
                mb_a = (F.cross_entropy(lm, m_sub[0, pos_a], reduction="none") * inv_ln2).cpu().numpy()
                mb[pos_a.cpu().numpy()] = mb_a

            tb = cb + db + mb
            cats = tok_cat[s0:s1]
            deps = tok_depth[s0:s1]
            inm = tok_in_math[s0:s1]
            bys = sb[s0:s1].astype(np.int64)
            ids = sym_id[s0:s1]

            tot_bits += float(tb.sum())
            tot_bytes += int(bys.sum())

            np.add.at(cat_bits, cats, tb)
            np.add.at(cat_cbits, cats, cb)
            np.add.at(cat_dbits, cats, db)
            np.add.at(cat_mbits, cats, mb)
            np.add.at(cat_bytes, cats, bys)
            np.add.at(cat_cnt, cats, 1)

            np.add.at(dom_cat_bits[lg], cats, tb)
            np.add.at(dom_cat_bytes[lg], cats, bys)

            np.add.at(depth_bits[lg], deps, tb)
            np.add.at(depth_bytes[lg], deps, bys)
            np.add.at(depth_cnt[lg], deps, 1)

            np.add.at(inmath_bits[lg], inm, tb)
            np.add.at(inmath_bytes[lg], inm, bys)

            np.add.at(tok_bits_tot, ids, tb)
            np.add.at(tok_bytes_tot, ids, bys)
            np.add.at(tok_cnt_tot, ids, 1)

            if L > 1:
                np.add.at(trans_bits, (cats[:-1], cats[1:]), tb[1:])
                np.add.at(trans_bytes, (cats[:-1], cats[1:]), bys[1:])
                np.add.at(trans_cnt, (cats[:-1], cats[1:]), 1)

            for mi, li in enumerate(monitored_layers):
                ex = router_top1[li][bi, :L].cpu().numpy()
                np.add.at(moe_cat_exp[mi], (cats, ex), 1)

        if (i // batch_size) % 25 == 0:
            print(f"  chunk {i}/{len(chunks)} ({100.0*i/len(chunks):.1f}%) | running BPB={tot_bits/max(1,tot_bytes):.5f} | el={time.perf_counter()-t0:.1f}s", flush=True)

    for h in hooks:
        h.remove()

    overall_bpb = tot_bits / max(1, tot_bytes)
    print(f"\n==========================================================================================")
    print(f"OVERALL VERIFIED DEV BPB = {overall_bpb:.5f} ({tot_bytes:,} bytes in {time.perf_counter()-t0:.1f}s)")
    print(f"==========================================================================================")

    print(f"\n### 1. SUB-OBJECTIVE BPB & TOTAL-BIT BUDGET (sorted by Total Bits Share)")
    print(f"{'Sub-Objective':20s} | {'Toks':>9s} | {'Byte%':>6s} | {'Bit%':>6s} | {'BPB':>7s} | {'vsAvg':>7s} | {'B/tok':>5s} | {'C / L / O':>17s} | {'L11 TopExp%':>11s}")
    print("-" * 108)
    order = np.argsort(-cat_bits)
    cat_summary = []
    for ci in order:
        if cat_cnt[ci] == 0:
            continue
        bpb = cat_bits[ci] / max(1, cat_bytes[ci])
        bsh = 100.0 * cat_bytes[ci] / max(1, tot_bytes)
        tsh = 100.0 * cat_bits[ci] / max(1e-9, tot_bits)
        bpt = cat_bytes[ci] / max(1, cat_cnt[ci])
        cb_p = cat_cbits[ci] / max(1, cat_bytes[ci])
        db_p = cat_dbits[ci] / max(1, cat_bytes[ci])
        mb_p = cat_mbits[ci] / max(1, cat_bytes[ci])
        # MoE specialization at L11 (max expert share & normalized entropy)
        ec = moe_cat_exp[2, ci].astype(np.float64)
        ep = ec / max(1.0, ec.sum())
        top_e = int(ep.argmax())
        top_sh = 100.0 * ep[top_e]
        print(f"{CAT_NAMES[ci]:20s} | {cat_cnt[ci]:9,d} | {bsh:5.2f}% | {tsh:5.2f}% | {bpb:7.4f} | {bpb-overall_bpb:+7.4f} | {bpt:5.2f} | {cb_p:.2f}/{db_p:.2f}/{mb_p:.2f} | E{top_e}:{top_sh:4.1f}%")
        cat_summary.append(dict(
            name=CAT_NAMES[ci], toks=int(cat_cnt[ci]), byte_pct=round(bsh, 3), bit_pct=round(tsh, 3),
            bpb=round(bpb, 5), delta_bpb=round(bpb - overall_bpb, 5), b_per_tok=round(bpt, 2),
            l11_top_expert=top_e, l11_top_pct=round(top_sh, 1),
        ))

    print(f"\n### 2. NESTING DEPTH DEGRADATION (BPB by Brace+Paren Depth 0 / 1 / 2 / 3+)")
    print(f"{'Domain':12s} | {'Depth 0':>16s} | {'Depth 1':>16s} | {'Depth 2':>16s} | {'Depth 3+':>16s} | {'Outside $':>12s} | {'Inside $':>12s}")
    print("-" * 112)
    for lg in range(5):
        cols = []
        for d in range(4):
            if depth_bytes[lg, d] > 0:
                cols.append(f"{depth_bits[lg,d]/depth_bytes[lg,d]:.4f} ({100*depth_bytes[lg,d]/max(1,depth_bytes[lg].sum()):4.1f}%)")
            else:
                cols.append("   -   ")
        out_m = f"{inmath_bits[lg,0]/max(1,inmath_bytes[lg,0]):.4f}" if inmath_bytes[lg, 0] > 0 else "-"
        in_m = f"{inmath_bits[lg,1]/max(1,inmath_bytes[lg,1]):.4f}" if inmath_bytes[lg, 1] > 0 else "-"
        print(f"{DOMS[lg]:12s} | {cols[0]:>16s} | {cols[1]:>16s} | {cols[2]:>16s} | {cols[3]:>16s} | {out_m:>12s} | {in_m:>12s}")

    print(f"\n### 3. TOP 15 REPEATING STRUCTURAL TRANSITIONS (PrevCat -> CurCat) WITH EXCESS BPB > +0.10 (count >= 1000)")
    print(f"{'Transition':36s} | {'Count':>9s} | {'BPB':>7s} | {'Excess':>7s} | {'ExcessBitsShare':>15s} | {'Save@25% (bpb)':>14s}")
    print("-" * 102)
    t_rows = []
    for a in range(n_cat):
        for b in range(n_cat):
            if trans_cnt[a, b] < 1000 or trans_bytes[a, b] == 0:
                continue
            bpb = trans_bits[a, b] / trans_bytes[a, b]
            ex = bpb - overall_bpb
            if ex > 0.10:
                ex_bits = ex * trans_bytes[a, b]
                save25 = 0.25 * trans_bits[a, b] / tot_bytes
                t_rows.append((ex_bits, f"{CAT_NAMES[a]} -> {CAT_NAMES[b]}", int(trans_cnt[a, b]), bpb, ex, 100.0 * ex_bits / tot_bits, save25))
    t_rows.sort(reverse=True)
    for _, nm, cnt, bpb, ex, exsh, s25 in t_rows[:15]:
        print(f"{nm:36s} | {cnt:9,d} | {bpb:7.4f} | {ex:+7.4f} | {exsh:14.2f}% | {-s25:+14.5f}")

    print(f"\n### 4. TOP 20 HIGH-LOSS REPEATING TOKENS (count >= 200, sorted by Excess Bits above overall BPB)")
    print(f"{'Token':24s} | {'Count':>8s} | {'BPB':>7s} | {'Bits/Tok':>8s} | {'ExcessBits':>11s} | {'TotalBit%':>9s}")
    print("-" * 80)
    tok_rows = []
    for tid in range(V):
        if tok_cnt_tot[tid] < 200 or tok_bytes_tot[tid] == 0:
            continue
        bpb = tok_bits_tot[tid] / tok_bytes_tot[tid]
        ex_bits = (bpb - overall_bpb) * tok_bytes_tot[tid]
        if ex_bits > 0:
            tok_rows.append((ex_bits, tid, int(tok_cnt_tot[tid]), bpb, tok_bits_tot[tid] / tok_cnt_tot[tid], 100.0 * tok_bits_tot[tid] / tot_bits))
    tok_rows.sort(reverse=True)
    for ex_b, tid, cnt, bpb, bpt, tsh in tok_rows[:20]:
        s = repr(tok_bytes[tid].decode("utf-8", errors="replace"))[:22]
        print(f"{s:24s} | {cnt:8,d} | {bpb:7.4f} | {bpt:8.3f} | {ex_b:11.0f} | {tsh:8.3f}%")

    print(f"\n### 5. MoE EXPERT SPECIALIZATION HEATMAP (L0 / L5 / L11 normalized entropy H/log(8); 1.00 = zero specialization!)")
    for ci in order:
        if cat_cnt[ci] < 5000:
            continue
        ents = []
        tops = []
        for mi, li in enumerate(monitored_layers):
            ec = moe_cat_exp[mi, ci].astype(np.float64)
            ep = ec / max(1.0, ec.sum())
            H = -(ep * np.log(np.clip(ep, 1e-12, 1.0))).sum() / math.log(8.0)
            te = int(ep.argmax())
            ents.append(f"L{li}:H={H:.2f}(E{te}:{100*ep[te]:4.1f}%)")
        print(f"  {CAT_NAMES[ci]:20s} | " + " | ".join(ents))

    out_json = data_dir / "subobjective_autopsy.json"
    out_json.write_text(json.dumps({"overall_bpb": overall_bpb, "categories": cat_summary}, indent=2))
    print(f"\n[SAVED] {out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-chunks", type=int, default=0)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_autopsy(args.ckpt, args.data_dir, device, batch_size=args.batch_size, max_chunks=args.max_chunks)


if __name__ == "__main__":
    main()
