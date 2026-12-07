// build_orthofactor.cpp
// Option B: End-to-End Factorized (canonical_id, ortho_mode) Tokenizer + Exact Viterbi EM + 3GB Corpus + Co-Occ!
//
// Token Ortho Types (deterministic from token bytes alone!):
//   0 = FIXED        (1 mode:  {0})             -> bytes 0..255, Hanzi, punct, digits, mixed-case ("iPhone"), Turkish İ
//   1 = SPACE_ONLY   (2 modes: {0:" w", 1:"w"}) -> Arabic/Persian " word" or dotless-ı Latin " word"
//   2 = LATIN_FULL   (6 modes: {0:" w", 1:" W", 2:"w", 3:"W", 4:" WW", 5:"WW"}) -> canonical " " + >=2 bijective lower Latin
//   3 = SUBWORD_CASE (3 modes: {0:"w", 1:"W", 2:"WW"}) -> continuation subword (no space, >=2 bijective lower Latin)
//
// Zero extra sequence length! Zero case/space duplicate slots! 100.000% byte-exact lossless roundtrip verified!
// Exact lossless factorization: P(raw_tok | h) = P(c | h) * P(v | c, h) * P(mode | h, v)  [sums to exact 1.000000!]
//
// Compile: cl /nologo /O2 /arch:AVX2 /EHsc /openmp /std:c++20 build_orthofactor.cpp /Fe:build_orthofactor.exe
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <string>
#include <vector>

static inline int utf8_dec(const uint8_t* p, size_t n, uint32_t& cp) {
    uint8_t b0 = p[0];
    if (b0 < 0x80) { cp = b0; return 1; }
    if ((b0 & 0xE0) == 0xC0 && n >= 2 && (p[1] & 0xC0) == 0x80) {
        cp = ((uint32_t)(b0 & 0x1F) << 6) | (uint32_t)(p[1] & 0x3F);
        return (cp >= 0x80) ? 2 : 0;
    }
    if ((b0 & 0xF0) == 0xE0 && n >= 3 && (p[1] & 0xC0) == 0x80 && (p[2] & 0xC0) == 0x80) {
        cp = ((uint32_t)(b0 & 0x0F) << 12) | ((uint32_t)(p[1] & 0x3F) << 6) | (uint32_t)(p[2] & 0x3F);
        return (cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) ? 3 : 0;
    }
    if ((b0 & 0xF8) == 0xF0 && n >= 4 && (p[1] & 0xC0) == 0x80 && (p[2] & 0xC0) == 0x80 && (p[3] & 0xC0) == 0x80) {
        cp = ((uint32_t)(b0 & 0x07) << 18) | ((uint32_t)(p[1] & 0x3F) << 12) |
             ((uint32_t)(p[2] & 0x3F) << 6) | (uint32_t)(p[3] & 0x3F);
        return (cp >= 0x10000 && cp <= 0x10FFFF) ? 4 : 0;
    }
    return 0;
}
static inline void utf8_enc(uint32_t cp, std::vector<uint8_t>& out) {
    if (cp < 0x80) out.push_back((uint8_t)cp);
    else if (cp < 0x800) { out.push_back((uint8_t)(0xC0 | (cp >> 6))); out.push_back((uint8_t)(0x80 | (cp & 0x3F))); }
    else if (cp < 0x10000) {
        out.push_back((uint8_t)(0xE0 | (cp >> 12)));
        out.push_back((uint8_t)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((uint8_t)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((uint8_t)(0xF0 | (cp >> 18)));
        out.push_back((uint8_t)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((uint8_t)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((uint8_t)(0x80 | (cp & 0x3F)));
    }
}
static inline bool is_bij_up(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') || (cp >= 0xC0 && cp <= 0xD6) || (cp >= 0xD8 && cp <= 0xDE) || cp == 0x011E || cp == 0x015E;
}
static inline bool is_bij_lo(uint32_t cp) {
    return (cp >= 'a' && cp <= 'z') || (cp >= 0xE0 && cp <= 0xF6) || (cp >= 0xF8 && cp <= 0xFE) || cp == 0x011F || cp == 0x015F;
}
static inline uint32_t to_lo(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 0xC0 && cp <= 0xD6) || (cp >= 0xD8 && cp <= 0xDE)) return cp + 32;
    if (cp == 0x011E) return 0x011F; if (cp == 0x015E) return 0x015F; return cp;
}
static inline uint32_t to_up(uint32_t cp) {
    if ((cp >= 'a' && cp <= 'z') || (cp >= 0xE0 && cp <= 0xF6) || (cp >= 0xF8 && cp <= 0xFE)) return cp - 32;
    if (cp == 0x011F) return 0x011E; if (cp == 0x015F) return 0x015E; return cp;
}
static inline bool is_lat(uint32_t cp) { return is_bij_up(cp) || is_bij_lo(cp) || cp == 0x0130 || cp == 0x0131; }
static inline bool is_arb(uint32_t cp) { return (cp >= 0x0621 && cp <= 0x064A) || (cp >= 0x0671 && cp <= 0x06D5) || cp == 0x200C; }
static inline bool is_word_ch(uint32_t cp) { return is_lat(cp) || is_arb(cp); }

static uint8_t classify_ortho_type(uint32_t tid, const std::vector<uint8_t>& b) {
    if (tid < 256 || b.size() < 2) return 0;
    bool has_sp = (b[0] == ' ');
    size_t p = has_sp ? 1 : 0;
    if (p >= b.size()) return 0;
    uint32_t n_ch = 0;
    bool all_bij_lo = true, all_arb = true, all_lo_or_dotless = true;
    while (p < b.size()) {
        uint32_t cp = 0;
        int cl = utf8_dec(b.data() + p, b.size() - p, cp);
        if (cl <= 0) return 0;
        if (!is_bij_lo(cp)) all_bij_lo = false;
        if (!(is_bij_lo(cp) || cp == 0x0131)) all_lo_or_dotless = false;
        if (!is_arb(cp)) all_arb = false;
        n_ch++;
        p += (size_t)cl;
    }
    if (n_ch < 2) return 0;
    if (has_sp) {
        if (all_bij_lo) return 2;        // LATIN_FULL: 6 modes
        if (all_arb || all_lo_or_dotless) return 1; // SPACE_ONLY: 2 modes
        return 0;
    } else {
        if (all_bij_lo) return 3;        // SUBWORD_CASE: 3 modes
        return 0;
    }
}

static void decode_token_mode(const std::vector<uint8_t>& b, uint8_t otype, uint8_t mode, std::vector<uint8_t>& out) {
    if (otype == 0 || mode == 0) {
        out.insert(out.end(), b.begin(), b.end());
        return;
    }
    if (otype == 1) {
        // mode==1 -> strip leading space
        out.insert(out.end(), b.begin() + 1, b.end());
        return;
    }
    if (otype == 2) {
        bool keep_sp = (mode == 0 || mode == 1 || mode == 4);
        bool title = (mode == 1 || mode == 3);
        bool upper = (mode == 4 || mode == 5);
        if (keep_sp) out.push_back(' ');
        size_t p = 1; bool first = true;
        while (p < b.size()) {
            uint32_t cp = 0; int cl = utf8_dec(b.data() + p, b.size() - p, cp);
            if (upper || (title && first)) utf8_enc(to_up(cp), out);
            else utf8_enc(cp, out);
            first = false; p += (size_t)cl;
        }
        return;
    }
    if (otype == 3) {
        bool title = (mode == 1), upper = (mode == 2);
        size_t p = 0; bool first = true;
        while (p < b.size()) {
            uint32_t cp = 0; int cl = utf8_dec(b.data() + p, b.size() - p, cp);
            if (upper || (title && first)) utf8_enc(to_up(cp), out);
            else utf8_enc(cp, out);
            first = false; p += (size_t)cl;
        }
        return;
    }
}

struct Token { std::vector<uint8_t> bytes; bool ends_field = false; };
static std::vector<Token> load_brt(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "Cannot open " << path << "\n"; std::exit(1); }
    char magic[8]; f.read(magic, 8);
    uint32_t n = 0; f.read((char*)&n, 4);
    std::vector<Token> toks(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t ln = 0; uint8_t ef = 0; f.read((char*)&ln, 4); f.read((char*)&ef, 1);
        toks[i].bytes.resize(ln); if (ln > 0) f.read((char*)toks[i].bytes.data(), ln);
        toks[i].ends_field = (ef != 0);
    }
    return toks;
}
static void save_brt(const std::string& path, const std::vector<Token>& toks) {
    std::ofstream f(path, std::ios::binary); f.write("BRTOKN01", 8);
    uint32_t n = (uint32_t)toks.size(); f.write((const char*)&n, 4);
    for (const auto& t : toks) {
        uint32_t ln = (uint32_t)t.bytes.size(); uint8_t ef = t.ends_field ? 1 : 0;
        f.write((const char*)&ln, 4); f.write((const char*)&ef, 1);
        if (ln > 0) f.write((const char*)t.bytes.data(), ln);
    }
}
template <typename T> static std::vector<T> load_vec(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) { std::cerr << "Cannot open " << p << "\n"; std::exit(3); }
    size_t sz = (size_t)f.tellg(); f.seekg(0);
    std::vector<T> v(sz / sizeof(T)); if (sz > 0) f.read((char*)v.data(), sz); return v;
}
template <typename T> static void save_vec(const std::string& p, const std::vector<T>& v) {
    std::ofstream f(p, std::ios::binary); if (!v.empty()) f.write((const char*)v.data(), v.size() * sizeof(T));
}
struct DocSpan { uint64_t byte_off; uint32_t byte_len; uint8_t lang; };
static std::vector<DocSpan> group_windows_to_docs(const std::vector<uint32_t>& lens, const std::vector<uint8_t>& langs) {
    std::vector<DocSpan> docs; uint64_t off = 0; size_t w = 0, nw = lens.size();
    while (w < nw) {
        uint64_t bo = off; uint32_t bl = 0; uint8_t lg = langs[w]; int slots = 0;
        while (w < nw && slots < 8) {
            uint32_t L = lens[w]; bl += L; off += L; slots++;
            bool cont = (w + 1 < nw) && (L == 1024) && (langs[w + 1] == lg);
            w++; if (!cont) break;
        }
        docs.push_back({bo, bl, lg});
    }
    return docs;
}

struct FastTrie {
    struct Node { int32_t tok = -1; uint32_t edge_off = 0; uint16_t edge_cnt = 0; };
    std::vector<Node> nodes; std::vector<uint8_t> edge_b; std::vector<int32_t> edge_to; int32_t root_child[256];
    void build(const std::vector<Token>& toks) {
        struct BN { int32_t tok = -1; std::vector<std::pair<uint8_t, int32_t>> ch; };
        std::vector<BN> bn(1); bn.reserve(toks.size() * 2);
        for (uint32_t tid = 0; tid < (uint32_t)toks.size(); ++tid) {
            if (toks[tid].ends_field || toks[tid].bytes.empty()) continue;
            int32_t cur = 0;
            for (uint8_t b : toks[tid].bytes) {
                int32_t nxt = -1;
                for (auto& kv : bn[cur].ch) if (kv.first == b) { nxt = kv.second; break; }
                if (nxt < 0) { nxt = (int32_t)bn.size(); bn[cur].ch.push_back({b, nxt}); bn.emplace_back(); }
                cur = nxt;
            }
            bn[cur].tok = (int32_t)tid;
        }
        nodes.resize(bn.size()); edge_b.clear(); edge_to.clear();
        for (int i = 0; i < 256; ++i) root_child[i] = -1;
        for (auto& kv : bn[0].ch) root_child[kv.first] = kv.second;
        for (size_t i = 0; i < bn.size(); ++i) {
            nodes[i].tok = bn[i].tok; nodes[i].edge_off = (uint32_t)edge_b.size();
            nodes[i].edge_cnt = (uint16_t)bn[i].ch.size();
            std::sort(bn[i].ch.begin(), bn[i].ch.end());
            for (auto& kv : bn[i].ch) { edge_b.push_back(kv.first); edge_to.push_back(kv.second); }
        }
    }
    inline int32_t step(int32_t u, uint8_t b) const {
        uint32_t off = nodes[u].edge_off; uint16_t cnt = nodes[u].edge_cnt;
        if (cnt <= 8) { for (uint16_t k = 0; k < cnt; ++k) if (edge_b[off + k] == b) return edge_to[off + k]; return -1; }
        uint16_t lo = 0, hi = cnt;
        while (lo < hi) {
            uint16_t mid = (lo + hi) >> 1; uint8_t mb = edge_b[off + mid];
            if (mb == b) return edge_to[off + mid];
            if (mb < b) lo = mid + 1; else hi = mid;
        }
        return -1;
    }
    float encode_viterbi(const uint8_t* ptr, size_t len, const std::vector<float>& cost,
                         std::vector<uint32_t>& out, std::vector<float>& dp,
                         std::vector<uint32_t>& prev_pos, std::vector<uint32_t>& prev_tok, int32_t skip_tok = -1) const {
        dp.assign(len + 1, 1e30f); prev_pos.resize(len + 1); prev_tok.resize(len + 1); dp[0] = 0.0f;
        for (size_t p = 0; p < len; ++p) {
            float base = dp[p]; if (base >= 1e29f) continue;
            uint8_t b0 = ptr[p]; float c1 = base + cost[b0];
            if (c1 < dp[p + 1]) { dp[p + 1] = c1; prev_pos[p + 1] = (uint32_t)p; prev_tok[p + 1] = (uint32_t)b0; }
            int32_t cur = root_child[b0]; size_t j = p + 1, lim = std::min(len, p + 48);
            while (cur >= 0) {
                int32_t tid = nodes[cur].tok;
                if (tid >= 256 && tid != skip_tok) {
                    float nc = base + cost[tid];
                    if (nc < dp[j]) { dp[j] = nc; prev_pos[j] = (uint32_t)p; prev_tok[j] = (uint32_t)tid; }
                }
                if (j >= lim) break;
                cur = step(cur, ptr[j++]);
            }
        }
        out.clear(); size_t pos = len;
        while (pos > 0) { out.push_back(prev_tok[pos]); pos = prev_pos[pos]; }
        std::reverse(out.begin(), out.end());
        return dp[len];
    }
};

struct Scratch {
    std::vector<uint32_t> cps, sub_out, raw_out, pp, pt;
    std::vector<float> dp;
    std::vector<uint8_t> canon, tmp_dec;
};

// Exact deterministic Option-B encoder: maps raw bytes -> aligned (tok_ids, tok_modes) with ZERO extra tokens!
static void encode_doc_factorized(
    const uint8_t* data, size_t len, const FastTrie& trie, const std::vector<float>& cost,
    const std::vector<uint8_t>& otypes, const std::vector<Token>& toks,
    std::vector<uint32_t>& ids_out, std::vector<uint8_t>& modes_out, Scratch& sc
) {
    ids_out.clear(); modes_out.clear();
    size_t i = 0;
    size_t raw_start = 0;

    auto flush_raw = [&](size_t end) {
        if (end <= raw_start) return;
        trie.encode_viterbi(data + raw_start, end - raw_start, cost, sc.raw_out, sc.dp, sc.pp, sc.pt);
        for (uint32_t s : sc.raw_out) { ids_out.push_back(s); modes_out.push_back(0); }
        raw_start = end;
    };

    while (i < len) {
        bool has_sp = (data[i] == ' ');
        size_t ws = has_sp ? (i + 1) : i;
        if (ws < len) {
            uint32_t cp0 = 0; int cl0 = utf8_dec(data + ws, len - ws, cp0);
            if (cl0 > 0 && is_word_ch(cp0)) {
                bool lat = is_lat(cp0);
                sc.cps.clear();
                size_t p = ws;
                while (p < len) {
                    uint32_t c = 0; int cl = utf8_dec(data + p, len - p, c);
                    if (cl <= 0) break;
                    if (lat ? is_lat(c) : is_arb(c)) { sc.cps.push_back(c); p += (size_t)cl; }
                    else break;
                }
                size_t n_ch = sc.cps.size();
                if (n_ch >= 2) {
                    bool all_bij_lo = true, all_bij_up = true, title = true, has_dotless = false, has_I_dot = false;
                    if (lat) {
                        for (size_t k = 0; k < n_ch; ++k) {
                            uint32_t c = sc.cps[k];
                            if (c == 0x0130) has_I_dot = true;
                            if (c == 0x0131) has_dotless = true;
                            if (!is_bij_lo(c)) all_bij_lo = false;
                            if (!is_bij_up(c)) all_bij_up = false;
                            if (k == 0) { if (!is_bij_up(c)) title = false; } else { if (!is_bij_lo(c)) title = false; }
                        }
                    }

                    // Case A: Clean Bijective Latin word (6-way factorizable!)
                    if (lat && !has_I_dot && !has_dotless && (all_bij_lo || title || all_bij_up)) {
                        uint8_t wm = 0;
                        if (has_sp) wm = all_bij_lo ? 0 : (title ? 1 : 4);
                        else        wm = all_bij_lo ? 2 : (title ? 3 : 5);
                        sc.canon.clear(); sc.canon.push_back(' ');
                        for (uint32_t c : sc.cps) utf8_enc(to_lo(c), sc.canon);
                        trie.encode_viterbi(sc.canon.data(), sc.canon.size(), cost, sc.sub_out, sc.dp, sc.pp, sc.pt);
                        bool ok = !sc.sub_out.empty() && (otypes[sc.sub_out[0]] == 2);
                        if (ok && wm >= 4) {
                            for (size_t j = 1; j < sc.sub_out.size(); ++j)
                                if (otypes[sc.sub_out[j]] != 3) { ok = false; break; }
                        }
                        if (ok) {
                            flush_raw(i);
                            ids_out.push_back(sc.sub_out[0]); modes_out.push_back(wm);
                            for (size_t j = 1; j < sc.sub_out.size(); ++j) {
                                ids_out.push_back(sc.sub_out[j]);
                                modes_out.push_back(wm >= 4 ? 2 : 0);
                            }
                            raw_start = p; i = p; continue;
                        }
                    }
                    // Case B: Arabic/Persian OR dotless-ı lowercase Latin (2-way space factorizable!)
                    else if (!lat || (!has_I_dot && has_dotless && !all_bij_up && !title)) {
                        bool valid_low = true;
                        if (lat) {
                            for (uint32_t c : sc.cps) if (!(is_bij_lo(c) || c == 0x0131)) valid_low = false;
                        }
                        if (valid_low) {
                            uint8_t wm = has_sp ? 0 : 1;
                            sc.canon.clear(); sc.canon.push_back(' ');
                            for (uint32_t c : sc.cps) utf8_enc(c, sc.canon);
                            trie.encode_viterbi(sc.canon.data(), sc.canon.size(), cost, sc.sub_out, sc.dp, sc.pp, sc.pt);
                            if (!sc.sub_out.empty() && otypes[sc.sub_out[0]] == 1) {
                                flush_raw(i);
                                ids_out.push_back(sc.sub_out[0]); modes_out.push_back(wm);
                                for (size_t j = 1; j < sc.sub_out.size(); ++j) {
                                    ids_out.push_back(sc.sub_out[j]); modes_out.push_back(0);
                                }
                                raw_start = p; i = p; continue;
                            }
                        }
                    }
                }
                i = p; continue;
            }
        }
        uint32_t cp = 0; int cl = utf8_dec(data + i, len - i, cp);
        i += (cl > 0) ? (size_t)cl : 1;
    }
    flush_raw(len);
}

int main(int argc, char** argv) {
    auto t0 = std::chrono::steady_clock::now();
    std::string dir = (argc >= 2) ? argv[1] : "D:/tproxy/showdown/orthofactor128k";
    uint32_t target_V = (argc >= 3) ? (uint32_t)std::stoul(argv[2]) : 131072u;
    std::string win_dir = "D:/tproxy/windows";

    auto toks = load_brt(dir + "/candidates.brt");
    std::cout << "[ORTHOFACTOR-EM] Loaded " << toks.size() << " clean canonical candidates -> pruning to V=" << target_V << "\n" << std::flush;

    auto tr_lens = load_vec<uint32_t>(win_dir + "/train_lengths.u32");
    auto tr_langs = load_vec<uint8_t>(win_dir + "/train_langs.u8");
    auto tr_docs = group_windows_to_docs(tr_lens, tr_langs);
    auto tr_raw = load_vec<uint8_t>(win_dir + "/train_windows.bin");

    // Balanced 5-lang 125 MB EM panel
    std::vector<uint32_t> panel_docs;
    uint64_t lb[5] = {}; const uint64_t CAP = 25ULL * 1024ULL * 1024ULL;
    for (size_t stride = 0; stride < 7; ++stride)
        for (size_t di = stride; di < tr_docs.size(); di += 7) {
            uint8_t lg = tr_docs[di].lang;
            if (lg < 5 && lb[lg] < CAP) { panel_docs.push_back((uint32_t)di); lb[lg] += tr_docs[di].byte_len; }
        }
    uint64_t panel_raw_tot = 0; for (int k = 0; k < 5; ++k) panel_raw_tot += lb[k];

    std::vector<float> cost(toks.size(), 15.0f);
    for (size_t v = 0; v < 256; ++v) cost[v] = 16.0f;
    for (size_t v = 256; v < toks.size(); ++v) cost[v] = 13.0f;
    std::vector<uint32_t> stages;
    if ((uint32_t)toks.size() > target_V) {
        uint32_t diff = (uint32_t)toks.size() - target_V;
        uint32_t mid1 = target_V + (diff * 2) / 3;
        uint32_t mid2 = target_V + diff / 3;
        if (mid1 > target_V) stages.push_back(mid1);
        if (mid2 > target_V && mid2 < mid1) stages.push_back(mid2);
    }
    stages.push_back(target_V);
    stages.push_back(target_V);
    stages.push_back(target_V);
    FastTrie trie; int n_threads = omp_get_max_threads();

    for (size_t st = 0; st < stages.size(); ++st) {
        uint32_t next_V = std::min<uint32_t>((uint32_t)toks.size(), stages[st]);
        trie.build(toks); size_t V = toks.size();
        std::vector<uint8_t> otypes(V);
        for (size_t v = 0; v < V; ++v) otypes[v] = classify_ortho_type((uint32_t)v, toks[v].bytes);

        std::vector<std::vector<uint64_t>> t_cnt(n_threads, std::vector<uint64_t>(V, 0));
        uint64_t tot_toks = 0;
        #pragma omp parallel reduction(+:tot_toks)
        {
            int tid = omp_get_thread_num(); auto& lc = t_cnt[tid];
            Scratch sc; std::vector<uint32_t> ids; std::vector<uint8_t> modes;
            #pragma omp for schedule(dynamic, 64)
            for (int64_t pi = 0; pi < (int64_t)panel_docs.size(); ++pi) {
                const auto& d = tr_docs[panel_docs[pi]];
                encode_doc_factorized(tr_raw.data() + d.byte_off, d.byte_len, trie, cost, otypes, toks, ids, modes, sc);
                tot_toks += ids.size();
                for (uint32_t sym : ids) lc[sym]++;
            }
        }
        std::vector<uint64_t> cnt(V, 0);
        for (int t = 0; t < n_threads; ++t) for (size_t v = 0; v < V; ++v) cnt[v] += t_cnt[t][v];
        double denom = (double)tot_toks + 0.5 * (double)V;
        for (size_t v = 0; v < V; ++v) cost[v] = (float)(-std::log2(((double)cnt[v] + 0.5) / denom));
        double em_bits = 0.0; uint32_t n_used = 0;
        for (size_t v = 0; v < V; ++v) if (cnt[v] > 0) { em_bits += (double)cnt[v] * (double)cost[v]; n_used++; }
        std::cout << "[EM STAGE " << (st + 1) << "/" << stages.size() << "] V=" << V << " used=" << n_used
                  << " raw_B/tok=" << std::fixed << std::setprecision(4) << ((double)panel_raw_tot / (double)tot_toks)
                  << " Panel_stem_O0=" << (em_bits / (double)panel_raw_tot) << " bpb\n" << std::flush;

        if (next_V < V) {
            std::vector<std::pair<double, uint32_t>> scored(V - 256);
            #pragma omp parallel
            {
                std::vector<uint32_t> out, pp, pt; std::vector<float> dp;
                #pragma omp for schedule(dynamic, 256)
                for (int64_t v = 256; v < (int64_t)V; ++v) {
                    if (cnt[v] == 0) scored[v - 256] = {-1.0, (uint32_t)v};
                    else {
                        float alt = trie.encode_viterbi(toks[v].bytes.data(), toks[v].bytes.size(), cost, out, dp, pp, pt, (int32_t)v);
                        scored[v - 256] = {(double)cnt[v] * std::max(0.0, (double)alt - (double)cost[v]), (uint32_t)v};
                    }
                }
            }
            std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            std::vector<Token> nt; std::vector<float> nc; nt.reserve(next_V); nc.reserve(next_V);
            for (uint32_t v = 0; v < 256; ++v) { nt.push_back(toks[v]); nc.push_back(cost[v]); }
            for (uint32_t k = 0; k < next_V - 256; ++k) { uint32_t ov = scored[k].second; nt.push_back(std::move(toks[ov])); nc.push_back(cost[ov]); }
            toks = std::move(nt); cost = std::move(nc);
        }
    }

    size_t V = toks.size();
    trie.build(toks);
    std::vector<uint8_t> otypes(V);
    uint32_t ot_cnt[4] = {};
    for (size_t v = 0; v < V; ++v) { otypes[v] = classify_ortho_type((uint32_t)v, toks[v].bytes); ot_cnt[otypes[v]]++; }
    save_brt(dir + "/vocab.brt", toks);
    save_vec(dir + "/unigram_cost.f32", cost);
    save_vec(dir + "/tok_ortho_type.u8", otypes);
    std::cout << "[OTYPES] FIXED=" << ot_cnt[0] << " SPACE_ONLY=" << ot_cnt[1]
              << " LATIN_FULL=" << ot_cnt[2] << " SUBWORD_CASE=" << ot_cnt[3] << "\n" << std::flush;

    // 1. Tokenize dev_windows.bin (10,003,047 raw bytes) & VERIFY 100.000% EXACT ROUNDTRIP from (id, mode)!
    {
        auto dev_raw = load_vec<uint8_t>(win_dir + "/dev_windows.bin");
        auto dev_lens = load_vec<uint32_t>(win_dir + "/dev_lengths.u32");
        auto dev_langs = load_vec<uint8_t>(win_dir + "/dev_langs.u8");
        auto docs = group_windows_to_docs(dev_lens, dev_langs);
        std::vector<uint32_t> sym_id; std::vector<uint8_t> sym_mode, sym_bytes;
        std::vector<uint64_t> doc_offs(docs.size() + 1, 0); std::vector<uint8_t> doc_lang(docs.size(), 0);
        Scratch sc; std::vector<uint32_t> ids; std::vector<uint8_t> modes, recon;
        uint64_t l_bytes[5] = {}, l_toks[5] = {}, mode_hist[6] = {};

        for (size_t di = 0; di < docs.size(); ++di) {
            doc_lang[di] = docs[di].lang;
            encode_doc_factorized(dev_raw.data() + docs[di].byte_off, docs[di].byte_len, trie, cost, otypes, toks, ids, modes, sc);
            recon.clear();
            for (size_t k = 0; k < ids.size(); ++k) {
                decode_token_mode(toks[ids[k]].bytes, otypes[ids[k]], modes[k], recon);
                mode_hist[modes[k]]++;
            }
            if (recon.size() != docs[di].byte_len || std::memcmp(recon.data(), dev_raw.data() + docs[di].byte_off, docs[di].byte_len) != 0) {
                std::cerr << "DEV ORTHOFACTOR ROUNDTRIP MISMATCH at doc " << di << " orig_len=" << docs[di].byte_len << " recon_len=" << recon.size() << "!\n";
                size_t mm = 0;
                while (mm < recon.size() && mm < docs[di].byte_len && recon[mm] == dev_raw[docs[di].byte_off + mm]) mm++;
                std::cerr << "  first diff at byte " << mm << "\n  orig: [";
                for (size_t z = (mm > 20 ? mm - 20 : 0); z < std::min<size_t>(docs[di].byte_len, mm + 30); ++z) std::cerr << (char)dev_raw[docs[di].byte_off + z];
                std::cerr << "]\n  reco: [";
                for (size_t z = (mm > 20 ? mm - 20 : 0); z < std::min<size_t>(recon.size(), mm + 30); ++z) std::cerr << (char)recon[z];
                std::cerr << "]\n";
                std::exit(9);
            }
            uint32_t L = (uint32_t)ids.size(), q = docs[di].byte_len / L, r = docs[di].byte_len % L;
            for (uint32_t ti = 0; ti < L; ++ti) {
                sym_id.push_back(ids[ti]); sym_mode.push_back(modes[ti]);
                sym_bytes.push_back((uint8_t)(q + (ti < r ? 1 : 0)));
            }
            l_bytes[docs[di].lang] += docs[di].byte_len; l_toks[docs[di].lang] += L;
            doc_offs[di + 1] = sym_id.size();
        }
        save_vec(dir + "/dev_sym_id.u32", sym_id);
        save_vec(dir + "/dev_sym_mode.u8", sym_mode);
        save_vec(dir + "/dev_sym_bytes.u8", sym_bytes);
        save_vec(dir + "/dev_doc_sym_offs.u64", doc_offs);
        save_vec(dir + "/dev_doc_lang.u8", doc_lang);
        const char* lnms[5] = {"fw_edu", "ita_Latn", "tur_Latn", "fas_Arab", "cmn_Hani"};
        std::cout << "[DEV-ORTHOFACTOR-100%-EXACT] " << dev_raw.size() << " raw bytes exact match! toks=" << sym_id.size()
                  << " raw_B/tok=" << ((double)dev_raw.size() / (double)sym_id.size()) << "\n";
        for (int k = 0; k < 5; ++k) std::cout << "  " << lnms[k] << ": raw_B/tok=" << ((double)l_bytes[k] / (double)l_toks[k]) << "\n";
        std::cout << "  dev_modes: m0=" << mode_hist[0] << " m1(Title)=" << mode_hist[1] << " m2(NoSp)=" << mode_hist[2]
                  << " m3(NoSpTitle)=" << mode_hist[3] << " m4(ALLCAPS)=" << mode_hist[4] << " m5(NoSpCAPS)=" << mode_hist[5] << "\n" << std::flush;
    }

    // 2. Tokenize full 3.00 GB train_windows.bin in parallel -> (train3gb_toks.u32, train3gb_mode.u8)!
    size_t n_docs = tr_docs.size();
    std::vector<std::vector<uint32_t>> doc_toks(n_docs);
    std::vector<std::vector<uint8_t>> doc_modes(n_docs);
    std::vector<uint8_t> tr_doc_lang(n_docs, 0);
    #pragma omp parallel
    {
        Scratch sc;
        #pragma omp for schedule(dynamic, 256)
        for (int64_t di = 0; di < (int64_t)n_docs; ++di) {
            tr_doc_lang[di] = tr_docs[di].lang;
            encode_doc_factorized(tr_raw.data() + tr_docs[di].byte_off, tr_docs[di].byte_len, trie, cost, otypes, toks, doc_toks[di], doc_modes[di], sc);
        }
    }
    size_t tr_raw_bytes = tr_raw.size(); std::vector<uint8_t>().swap(tr_raw);
    std::vector<uint64_t> tr_doffs(n_docs + 1, 0), tr_freq(V, 0);
    std::vector<uint64_t> mode_cnt(V * 6, 0);
    std::vector<std::vector<uint64_t>> lang_freq(5, std::vector<uint64_t>(V, 0));
    for (size_t di = 0; di < n_docs; ++di) {
        tr_doffs[di + 1] = tr_doffs[di] + doc_toks[di].size();
        uint8_t lg = tr_doc_lang[di];
        for (size_t k = 0; k < doc_toks[di].size(); ++k) {
            uint32_t sym = doc_toks[di][k]; uint8_t md = doc_modes[di][k];
            tr_freq[sym]++; mode_cnt[(size_t)sym * 6 + md]++;
            if (lg < 5) lang_freq[lg][sym]++;
        }
    }
    uint64_t tot_tr = tr_doffs[n_docs];
    std::vector<uint32_t> all_toks(tot_tr);
    std::vector<uint8_t> all_modes(tot_tr);
    #pragma omp parallel for schedule(static)
    for (int64_t di = 0; di < (int64_t)n_docs; ++di) {
        std::memcpy(all_toks.data() + tr_doffs[di], doc_toks[di].data(), doc_toks[di].size() * sizeof(uint32_t));
        std::memcpy(all_modes.data() + tr_doffs[di], doc_modes[di].data(), doc_modes[di].size());
        std::vector<uint32_t>().swap(doc_toks[di]); std::vector<uint8_t>().swap(doc_modes[di]);
    }
    save_vec(dir + "/train3gb_toks.u32", all_toks);
    save_vec(dir + "/train3gb_mode.u8", all_modes);
    save_vec(dir + "/train3gb_doc_offs.u64", tr_doffs);
    save_vec(dir + "/train3gb_doc_lang.u8", tr_doc_lang);
    save_vec(dir + "/train3gb_freq.u64", tr_freq);

    // Save exact smoothed empirical train log-prior log P(mode | v) [V, 6] (natural log for PyTorch logits!)
    std::vector<float> mode_lp(V * 6, -30.0f);
    static const int valid_m[4] = {1, 2, 6, 3};
    for (size_t v = 0; v < V; ++v) {
        int nm = valid_m[otypes[v]];
        double tot = 0.0;
        for (int m = 0; m < nm; ++m) tot += (double)mode_cnt[v * 6 + m] + 0.5;
        for (int m = 0; m < nm; ++m) mode_lp[v * 6 + m] = (float)std::log(((double)mode_cnt[v * 6 + m] + 0.5) / tot);
    }
    save_vec(dir + "/tok_mode_logprior.f32", mode_lp);

    // Exact dev O0 audit (stem_O0 + mode_O0 = total exact lossless O0 BPB!)
    {
        auto dt = load_vec<uint32_t>(dir + "/dev_sym_id.u32");
        auto dm = load_vec<uint8_t>(dir + "/dev_sym_mode.u8");
        double tot_u = 0.0; for (size_t v = 0; v < V; ++v) tot_u += (double)tr_freq[v];
        double stem_bits = 0.0, mode_bits = 0.0;
        const double inv_ln2 = 1.0 / std::log(2.0);
        for (size_t k = 0; k < dt.size(); ++k) {
            uint32_t v = dt[k]; uint8_t md = dm[k];
            double p0 = ((double)tr_freq[v] + 0.5) / (tot_u + 0.5 * (double)V);
            stem_bits += -std::log2(p0);
            if (otypes[v] > 0) mode_bits += -(double)mode_lp[(size_t)v * 6 + md] * inv_ln2;
        }
        std::cout << "[DEV-EXACT-O0] TOTAL=" << std::setprecision(5) << ((stem_bits + mode_bits) / 10003047.0)
                  << " bpb = stem(" << (stem_bits / 10003047.0) << ") + mode_prior(" << (mode_bits / 10003047.0) << ")\n" << std::flush;
    }

    uint32_t zero_tr = 0; for (size_t v = 0; v < V; ++v) if (tr_freq[v] == 0) zero_tr++;
    std::cout << "[TRAIN-3GB-DONE] toks=" << tot_tr << " raw_B/tok=" << ((double)tr_raw_bytes / (double)tot_tr)
              << " zero_in_3gb=" << zero_tr << " elapsed="
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s\n" << std::flush;

    // 3. 5-Language-Balanced-Anchor Bidirectional Co-Occurrence Matrix (unified across ALL 6 surface modes!)
    const uint32_t K_ANC = 2048, N_COLS = 4 * K_ANC;
    std::vector<int32_t> anc_id(V, -1); std::vector<uint32_t> anc_list; anc_list.reserve(K_ANC);
    std::vector<std::vector<uint32_t>> l_ord(5);
    for (int lg = 0; lg < 5; ++lg) {
        l_ord[lg].resize(V); std::iota(l_ord[lg].begin(), l_ord[lg].end(), 0);
        std::partial_sort(l_ord[lg].begin(), l_ord[lg].begin() + 1000, l_ord[lg].end(),
                          [&](uint32_t a, uint32_t b) { return lang_freq[lg][a] > lang_freq[lg][b]; });
    }
    size_t l_ptr[5] = {};
    while (anc_list.size() < K_ANC) {
        bool prog = false;
        for (int lg = 0; lg < 5 && anc_list.size() < K_ANC; ++lg) {
            while (l_ptr[lg] < 1000 && anc_id[l_ord[lg][l_ptr[lg]]] >= 0) l_ptr[lg]++;
            if (l_ptr[lg] < 1000) { uint32_t v = l_ord[lg][l_ptr[lg]++]; anc_id[v] = (int32_t)anc_list.size(); anc_list.push_back(v); prog = true; }
        }
        if (!prog) break;
    }
    const int N_PASSES = 4; const uint32_t N_BUCKETS = (uint32_t)(N_PASSES * n_threads);
    std::vector<std::vector<uint16_t>> row_cols(V); std::vector<std::vector<uint32_t>> row_vals(V);
    std::vector<uint64_t> col_tot(N_COLS, 0);
    for (int pass = 0; pass < N_PASSES; ++pass) {
        std::vector<std::vector<uint64_t>> t_ct(n_threads, std::vector<uint64_t>(N_COLS, 0));
        #pragma omp parallel
        {
            int tid = omp_get_thread_num(); uint32_t my_b = (uint32_t)(pass * n_threads + tid);
            uint32_t n_loc = (uint32_t)((V > my_b) ? ((V - 1 - my_b) / N_BUCKETS + 1) : 0);
            std::vector<uint32_t> dense((size_t)n_loc * N_COLS, 0); auto& lct = t_ct[tid];
            for (size_t di = 0; di < n_docs; ++di) {
                uint64_t s0 = tr_doffs[di], s1 = tr_doffs[di + 1];
                for (uint64_t p = s0; p < s1; ++p) {
                    uint32_t u = all_toks[p]; if ((u % N_BUCKETS) != my_b) continue;
                    size_t base = (size_t)(u / N_BUCKETS) * N_COLS;
                    if (p + 1 < s1) { int32_t a = anc_id[all_toks[p + 1]]; if (a >= 0) { dense[base + (uint32_t)a]++; lct[(uint32_t)a]++; } }
                    if (p > s0)     { int32_t a = anc_id[all_toks[p - 1]]; if (a >= 0) { uint32_t c = K_ANC + (uint32_t)a; dense[base + c]++; lct[c]++; } }
                    if (p + 2 < s1) { int32_t a = anc_id[all_toks[p + 2]]; if (a >= 0) { uint32_t c = 2 * K_ANC + (uint32_t)a; dense[base + c]++; lct[c]++; } }
                    if (p >= s0 + 2){ int32_t a = anc_id[all_toks[p - 2]]; if (a >= 0) { uint32_t c = 3 * K_ANC + (uint32_t)a; dense[base + c]++; lct[c]++; } }
                }
            }
            for (uint32_t lr = 0; lr < n_loc; ++lr) {
                uint32_t u = lr * N_BUCKETS + my_b; size_t base = (size_t)lr * N_COLS;
                auto& rc = row_cols[u]; auto& rv = row_vals[u];
                for (uint32_t c = 0; c < N_COLS; ++c) { uint32_t val = dense[base + c]; if (val > 0) { rc.push_back((uint16_t)c); rv.push_back(val); } }
            }
        }
        for (int t = 0; t < n_threads; ++t) for (uint32_t c = 0; c < N_COLS; ++c) col_tot[c] += t_ct[t][c];
    }
    std::vector<uint64_t> indptr(V + 1, 0);
    for (size_t u = 0; u < V; ++u) indptr[u + 1] = indptr[u] + row_cols[u].size();
    std::vector<uint16_t> col_out; col_out.reserve(indptr[V]);
    std::vector<uint32_t> val_out; val_out.reserve(indptr[V]);
    for (size_t u = 0; u < V; ++u) {
        col_out.insert(col_out.end(), row_cols[u].begin(), row_cols[u].end());
        val_out.insert(val_out.end(), row_vals[u].begin(), row_vals[u].end());
        std::vector<uint16_t>().swap(row_cols[u]); std::vector<uint32_t>().swap(row_vals[u]);
    }
    save_vec(dir + "/cooc_indptr.u64", indptr); save_vec(dir + "/cooc_col.u16", col_out);
    save_vec(dir + "/cooc_val.u32", val_out); save_vec(dir + "/cooc_col_tot.u64", col_tot);
    std::cout << "[5LANG-BAL-COOC-DONE] nnz=" << val_out.size() << " total_elapsed="
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s\n" << std::flush;
    return 0;
}
