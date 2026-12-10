// build_sci_cooc_64gb.cpp
// Cross-platform (Linux g++ / Windows MSVC) 32-Thread Streaming 64GB Co-Occurrence + 16GB Token Streamer
// for KinToken-Reason (V = 524,288 Multi-Word STEM/Math/Code Option-B OrthoFactor)!
//
// Streams 64.0 GB of strictly dev-disjoint 5-domain text ({math, arxiv, code, reasoning, english}/train/text.txt):
//   1. Exact 5-domain-balanced K_ANC = 8,192 anchors -> N_COLS = 32,768 (R1, L1, R2, L2).
//   2. Lock-free sharded streaming row-merge (< 5 GB RAM even for V = 524,288!).
//   3. Saves freq_64gb.u64 + cooc64g_{indptr,col,val,col_tot} (for PPMI-SVD & GPU GloVe!).
//   4. Also optionally dumps first <dump_gb_per_domain> GB/domain (default 2.0 GB x 5 = 10 GB -> ~1.7B tokens!)
//      to w2v_stream_toks.u32 so GPU Directional SGNS & Causal-LM W_out can train directly on exact tokens!
//
// Compile Windows: cl /nologo /O2 /arch:AVX2 /EHsc /openmp /std:c++20 build_sci_cooc_64gb.cpp /Fe:build_sci_cooc_64gb.exe
// Compile Linux:   g++ -O3 -march=native -fopenmp -std=c++20 build_sci_cooc_64gb.cpp -o build_sci_cooc_64gb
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

static constexpr uint32_t PROTECTED_V = 320;
static inline bool is_ascii_up(uint8_t c) { return c >= 'A' && c <= 'Z'; }
static inline bool is_ascii_lo(uint8_t c) { return c >= 'a' && c <= 'z'; }
static inline bool is_ascii_alpha(uint8_t c) { return is_ascii_up(c) || is_ascii_lo(c); }
static inline bool is_ascii_digit(uint8_t c) { return c >= '0' && c <= '9'; }

static inline size_t utf8_cp_len(uint8_t b) {
    if (b < 0x80) return 1;
    if ((b & 0xE0) == 0xC0) return 2;
    if ((b & 0xF0) == 0xE0) return 3;
    if ((b & 0xF8) == 0xF0) return 4;
    return 1;
}
static inline int utf8_nonascii_class(const uint8_t* data, size_t len, size_t pos) {
    uint8_t b0 = data[pos];
    if (b0 >= 0xC3 && b0 <= 0xC9) return 1;
    if (b0 >= 0xCC && b0 <= 0xDF) return 2;
    if (b0 == 0xE2 && pos + 2 < len && data[pos + 1] == 0x80 && data[pos + 2] == 0x8C) return 2;
    if (b0 >= 0xE4 && b0 <= 0xE9) return 3;
    return 0;
}
static inline bool prev_is_latin_ext(const uint8_t* data, size_t pos) {
    return (pos >= 2 && (data[pos - 1] & 0xC0) == 0x80 && data[pos - 2] >= 0xC3 && data[pos - 2] <= 0xC9);
}
static std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        std::string tok = (j == std::string::npos) ? s.substr(i) : s.substr(i, j - i);
        if (!tok.empty()) out.push_back(tok);
        if (j == std::string::npos) break;
        i = j + 1;
    }
    return out;
}

struct Token { std::vector<uint8_t> bytes; uint8_t flags = 0; };

static std::vector<Token> load_brt(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "Cannot open " << path << "\n"; std::exit(1); }
    char magic[8]; f.read(magic, 8);
    if (std::memcmp(magic, "BRTOKN01", 8) != 0) { std::cerr << "Bad BRTOKN01\n"; std::exit(1); }
    uint32_t n = 0; f.read((char*)&n, 4);
    std::vector<Token> out(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t len = 0; uint8_t fl = 0;
        f.read((char*)&len, 4); f.read((char*)&fl, 1);
        out[i].flags = fl; out[i].bytes.resize(len);
        if (len) f.read((char*)out[i].bytes.data(), len);
    }
    return out;
}
template <typename T> static std::vector<T> load_vec(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) { std::cerr << "Cannot open " << p << "\n"; std::exit(1); }
    size_t sz = (size_t)f.tellg(); f.seekg(0);
    std::vector<T> v(sz / sizeof(T)); if (sz > 0) f.read((char*)v.data(), sz); return v;
}
template <typename T> static void save_vec(const std::string& p, const std::vector<T>& v) {
    std::ofstream f(p, std::ios::binary);
    if (!v.empty()) f.write((const char*)v.data(), v.size() * sizeof(T));
}

struct FastTrie {
    struct Node { int32_t tok = -1; int32_t head = -1; };
    struct Edge { uint8_t b; int32_t child; int32_t next; };
    std::vector<Node> nodes;
    std::vector<Edge> edges;
    int32_t root_child[256];

    void build(const std::vector<Token>& toks) {
        nodes.clear(); edges.clear();
        nodes.reserve(toks.size() * 4); edges.reserve(toks.size() * 4);
        nodes.push_back({-1, -1});
        for (int i = 0; i < 256; ++i) root_child[i] = -1;
        for (uint32_t id = 0; id < (uint32_t)toks.size(); ++id) {
            if (id >= 256 && id < PROTECTED_V) continue;
            const auto& bs = toks[id].bytes;
            if (bs.empty()) continue;
            int32_t cur = 0;
            for (size_t k = 0; k < bs.size(); ++k) {
                uint8_t b = bs[k];
                int32_t nxt = -1;
                if (cur == 0) {
                    nxt = root_child[b];
                    if (nxt < 0) { nxt = (int32_t)nodes.size(); nodes.push_back({-1, -1}); root_child[b] = nxt; }
                } else {
                    for (int32_t e = nodes[cur].head; e >= 0; e = edges[e].next)
                        if (edges[e].b == b) { nxt = edges[e].child; break; }
                    if (nxt < 0) {
                        nxt = (int32_t)nodes.size(); nodes.push_back({-1, -1});
                        edges.push_back({b, nxt, nodes[cur].head});
                        nodes[cur].head = (int32_t)edges.size() - 1;
                    }
                }
                cur = nxt;
            }
            nodes[cur].tok = (int32_t)id;
        }
    }

    inline void encode_viterbi(
        const uint8_t* data, size_t len, const std::vector<float>& cost,
        std::vector<uint32_t>& out, std::vector<float>& dp,
        std::vector<uint32_t>& prev_pos, std::vector<uint32_t>& prev_tok
    ) const {
        out.clear(); if (len == 0) return;
        if (dp.size() <= len) { dp.resize(len + 1); prev_pos.resize(len + 1); prev_tok.resize(len + 1); }
        std::fill(dp.begin(), dp.begin() + len + 1, 1e30f);
        dp[0] = 0.0f;
        for (size_t i = 0; i < len; ++i) {
            float base = dp[i]; if (base >= 1e29f) continue;
            int32_t cur = root_child[data[i]];
            size_t j = i;
            while (cur >= 0) {
                int32_t tid = nodes[cur].tok;
                if (tid >= 0) {
                    float nc = base + cost[tid];
                    if (nc < dp[j + 1]) { dp[j + 1] = nc; prev_pos[j + 1] = (uint32_t)i; prev_tok[j + 1] = (uint32_t)tid; }
                }
                j++; if (j >= len) break;
                uint8_t nb = data[j]; int32_t nxt = -1;
                for (int32_t e = nodes[cur].head; e >= 0; e = edges[e].next)
                    if (edges[e].b == nb) { nxt = edges[e].child; break; }
                cur = nxt;
            }
        }
        size_t pos = len;
        while (pos > 0) { out.push_back(prev_tok[pos]); pos = prev_pos[pos]; }
        std::reverse(out.begin(), out.end());
    }
};

struct Scratch {
    std::vector<uint8_t> canon;
    std::vector<uint32_t> sub_out, raw_out, pp, pt;
    std::vector<float> dp;
};

struct WordInfo { size_t start, ws, we; bool has_sp, all_lo, all_up, title; };

static inline bool scan_clean_ascii_word(const uint8_t* data, size_t len, size_t i, WordInfo& w, bool boundary_pure) {
    bool has_sp = (data[i] == ' ');
    size_t ws = has_sp ? (i + 1) : i;
    if (ws >= len || !is_ascii_alpha(data[ws])) return false;
    if (!boundary_pure) {
        if (!has_sp && i > 0 && (is_ascii_alpha(data[i - 1]) || is_ascii_digit(data[i - 1]) || data[i - 1] == '_' || data[i - 1] == '\\')) return false;
        size_t p = ws;
        bool all_lo = true, all_up = true, title = true;
        while (p < len && is_ascii_alpha(data[p])) {
            uint8_t ch = data[p];
            bool up = is_ascii_up(ch);
            if (up) all_lo = false; else all_up = false;
            if (p == ws) { if (!up) title = false; } else { if (up) title = false; }
            p++;
        }
        if (p < len && (data[p] == '_' || is_ascii_digit(data[p]))) return false;
        w = {i, ws, p, has_sp, all_lo, all_up, title};
        return true;
    }
    if (!has_sp && i > 0 && (data[i - 1] == '\\' || prev_is_latin_ext(data, i))) return false;
    if (!has_sp && i > 0 && is_ascii_lo(data[ws]) && is_ascii_alpha(data[i - 1])) return false;
    size_t p = ws + 1;
    bool all_lo = false, all_up = false, title = false;
    if (is_ascii_lo(data[ws])) {
        while (p < len && is_ascii_lo(data[p])) p++;
        all_lo = true;
    } else if (p < len && is_ascii_lo(data[p])) {
        while (p < len && is_ascii_lo(data[p])) p++;
        title = true;
    } else {
        while (p < len && is_ascii_up(data[p])) p++;
        if ((p - ws) >= 3 && p < len && is_ascii_lo(data[p])) {
            bool is_plural_s = (data[p] == 's' && (p + 1 >= len || !is_ascii_lo(data[p + 1])));
            if (!is_plural_s) p--;
        }
        all_up = true;
    }
    if (p < len && data[p] >= 128 && utf8_nonascii_class(data, len, p) == 1) return false;
    w = {i, ws, p, has_sp, all_lo, all_up, title};
    return true;
}

static void encode_raw_boundary_pure_ids(
    const uint8_t* data, size_t a, size_t b, const FastTrie& trie, const std::vector<float>& cost,
    std::vector<uint32_t>& ids_out, Scratch& sc
) {
    auto emit_span = [&](size_t s, size_t e) {
        if (e <= s) return;
        if (e - s == 1) { ids_out.push_back((uint32_t)data[s]); return; }
        trie.encode_viterbi(data + s, e - s, cost, sc.raw_out, sc.dp, sc.pp, sc.pt);
        ids_out.insert(ids_out.end(), sc.raw_out.begin(), sc.raw_out.end());
    };
    size_t p = a;
    while (p < b) {
        uint8_t c = data[p];
        bool has_sp = (c == ' ' && p + 1 < b && data[p + 1] != ' ' && data[p + 1] != '\t' && data[p + 1] != '\n' && data[p + 1] != '\r');
        size_t s = has_sp ? (p + 1) : p;
        uint8_t sc0 = data[s];
        if (is_ascii_digit(sc0)) { emit_span(p, s + 1); p = s + 1; continue; }
        if (sc0 == '\\' && s + 1 < b && is_ascii_alpha(data[s + 1])) {
            size_t q = s + 2; while (q < b && is_ascii_alpha(data[q])) q++;
            emit_span(p, q); p = q; continue;
        }
        if (has_sp && is_ascii_lo(sc0)) {
            size_t q = p; int nw = 0;
            while (q < b && data[q] == ' ' && q + 1 < b && is_ascii_lo(data[q + 1]) && nw < 24) {
                size_t r = q + 1; while (r < b && is_ascii_lo(data[r])) r++;
                if (r < b && (is_ascii_up(data[r]) || is_ascii_digit(data[r]) || data[r] == '_' || (data[r] >= 128 && utf8_nonascii_class(data, b, r) == 1))) break;
                q = r; nw++;
            }
            if (q > p) { emit_span(p, q); p = q; continue; }
        }
        if (is_ascii_alpha(sc0) || (sc0 >= 128 && utf8_nonascii_class(data, b, s) == 1)) {
            bool has_lat_ext = (sc0 >= 128);
            size_t q = s;
            if (!has_lat_ext) {
                q = s + 1;
                if (is_ascii_lo(sc0)) {
                    while (q < b && is_ascii_lo(data[q])) q++;
                } else if (q < b && is_ascii_lo(data[q])) {
                    while (q < b && is_ascii_lo(data[q])) q++;
                } else {
                    while (q < b && is_ascii_up(data[q])) q++;
                    if ((q - s) >= 3 && q < b && is_ascii_lo(data[q])) {
                        bool is_plural_s = (data[q] == 's' && (q + 1 >= b || !is_ascii_lo(data[q + 1])));
                        if (!is_plural_s) q--;
                    }
                }
                if (q < b && data[q] >= 128 && utf8_nonascii_class(data, b, q) == 1) has_lat_ext = true;
            }
            if (has_lat_ext) {
                q = s;
                while (q < b) {
                    if (is_ascii_alpha(data[q])) { q++; continue; }
                    if (data[q] >= 128 && utf8_nonascii_class(data, b, q) == 1) { q = std::min(b, q + utf8_cp_len(data[q])); continue; }
                    break;
                }
            }
            emit_span(p, q); p = q; continue;
        }
        if (!has_sp && (c == ' ' || c == '\t')) {
            size_t q = p + 1;
            while (q < b && data[q] == c) {
                if (c == ' ' && q + 1 < b && data[q + 1] != ' ' && data[q + 1] != '\t' && data[q + 1] != '\n' && data[q + 1] != '\r') break;
                q++;
            }
            emit_span(p, q); p = q; continue;
        }
        if (c == '\n' || c == '\r') {
            size_t q = p + 1; while (q < b && (data[q] == '\n' || data[q] == '\r')) q++;
            if (q - p <= 2 && q < b && (data[q] == ' ' || data[q] == '\t')) {
                uint8_t ic = data[q]; size_t max_ind = (q - p == 1) ? 16 : 8; size_t r = q;
                while (r < b && data[r] == ic && (r - q) < max_ind) {
                    if (ic == ' ' && r + 1 < b && data[r + 1] != ' ' && data[r + 1] != '\t' && data[r + 1] != '\n' && data[r + 1] != '\r') break;
                    r++;
                }
                if (r > q) q = r;
            }
            emit_span(p, q); p = q; continue;
        }
        if (!has_sp && c == '\'' && p + 1 < b && is_ascii_lo(data[p + 1])) {
            size_t q = p + 2;
            if (q < b && is_ascii_lo(data[q]) && ((data[p + 1] == 'r' && data[q] == 'e') || (data[p + 1] == 'v' && data[q] == 'e') || (data[p + 1] == 'l' && data[q] == 'l'))) q++;
            if (q == p + 3 || data[p + 1] == 's' || data[p + 1] == 't' || data[p + 1] == 'd' || data[p + 1] == 'm') {
                if (q >= b || !is_ascii_alpha(data[q])) { emit_span(p, q); p = q; continue; }
            }
        }
        if (sc0 >= 128) {
            int cls = utf8_nonascii_class(data, b, s);
            if (cls == 2) {
                size_t q = s;
                while (q < b && data[q] >= 128 && utf8_nonascii_class(data, b, q) == 2 && (q - s) < 48) {
                    q = std::min(b, q + utf8_cp_len(data[q]));
                }
                emit_span(p, q); p = q; continue;
            } else if (cls == 3) {
                size_t q = s; int nc = 0;
                while (q < b && data[q] >= 128 && utf8_nonascii_class(data, b, q) == 3 && nc < 32) {
                    q = std::min(b, q + utf8_cp_len(data[q]));
                    nc++;
                }
                emit_span(p, q); p = q; continue;
            }
            size_t q = std::min(b, s + utf8_cp_len(sc0));
            emit_span(p, q); p = q; continue;
        }
        size_t q = s + 1;
        while (q < b) {
            uint8_t nc = data[q];
            if (nc >= 128 || is_ascii_alpha(nc) || is_ascii_digit(nc) || nc == ' ' || nc == '\t' || nc == '\n' || nc == '\r') break;
            if (nc == '_' && !(q + 1 < b && (data[q + 1] == '{' || data[q + 1] == '_')) && !(q > s && data[q - 1] == '_')) break;
            if (nc == '\\' && q + 1 < b && is_ascii_alpha(data[q + 1])) break;
            q++;
        }
        emit_span(p, q); p = q;
    }
}

static void encode_sci_ids_only(
    const uint8_t* data, size_t len, const FastTrie& trie, const std::vector<float>& cost,
    const std::vector<uint8_t>& otypes, std::vector<uint32_t>& ids_out, Scratch& sc,
    bool boundary_pure
) {
    ids_out.clear();
    size_t raw_start = 0;
    auto flush_raw = [&](size_t raw_end) {
        if (raw_end > raw_start) {
            if (boundary_pure) {
                encode_raw_boundary_pure_ids(data, raw_start, raw_end, trie, cost, ids_out, sc);
            } else {
                trie.encode_viterbi(data + raw_start, raw_end - raw_start, cost, sc.raw_out, sc.dp, sc.pp, sc.pt);
                ids_out.insert(ids_out.end(), sc.raw_out.begin(), sc.raw_out.end());
            }
        }
    };
    size_t i = 0;
    while (i < len) {
        WordInfo w0;
        if (scan_clean_ascii_word(data, len, i, w0, boundary_pure)) {
            size_t w0_len = w0.we - w0.ws;
            bool is_code_lhs = (w0.we < len) && (data[w0.we] == '.' || data[w0.we] == '(' || data[w0.we] == '[' || data[w0.we] == ':' || data[w0.we] == '=' || data[w0.we] == '}');
            bool needs_ortho = boundary_pure
                ? ((w0.title && w0_len >= 2) || (w0.all_up && w0_len >= 2) || (!w0.has_sp && w0.all_lo && w0_len >= 2))
                : ((w0.title && w0_len >= 2) || (w0.all_up && w0_len >= 2) || (!w0.has_sp && w0.all_lo && w0_len >= 2 && !is_code_lhs));
            if (needs_ortho) {
                bool is_caps_run = w0.all_up && (w0_len >= 2);
                size_t run_end = w0.we;
                sc.canon.clear(); sc.canon.push_back(' ');
                for (size_t k = w0.ws; k < w0.we; ++k) {
                    uint8_t ch = data[k];
                    sc.canon.push_back(is_ascii_up(ch) ? (uint8_t)(ch + 32) : ch);
                }
                int n_words = 1;
                while (run_end < len && n_words < 16 && sc.canon.size() < 120) {
                    if (data[run_end] != ' ') break;
                    WordInfo wn;
                    if (!scan_clean_ascii_word(data, len, run_end, wn, boundary_pure) || !wn.has_sp) break;
                    if (!(is_caps_run ? wn.all_up : wn.all_lo)) break;
                    if (boundary_pure && wn.we < len && (is_ascii_alpha(data[wn.we]) || is_ascii_digit(data[wn.we]) || data[wn.we] == '_')) break;
                    sc.canon.push_back(' ');
                    for (size_t k = wn.ws; k < wn.we; ++k) {
                        uint8_t ch = data[k];
                        sc.canon.push_back(is_ascii_up(ch) ? (uint8_t)(ch + 32) : ch);
                    }
                    run_end = wn.we; n_words++;
                }
                if (sc.canon.size() >= 3) {
                    trie.encode_viterbi(sc.canon.data(), sc.canon.size(), cost, sc.sub_out, sc.dp, sc.pp, sc.pt);
                    bool ok = !sc.sub_out.empty() && (otypes[sc.sub_out[0]] == 2);
                    if (ok && is_caps_run) {
                        for (size_t j = 1; j < sc.sub_out.size(); ++j)
                            if (otypes[sc.sub_out[j]] != 2 && otypes[sc.sub_out[j]] != 3) { ok = false; break; }
                    }
                    if (ok) {
                        flush_raw(i);
                        ids_out.insert(ids_out.end(), sc.sub_out.begin(), sc.sub_out.end());
                        raw_start = run_end; i = run_end; continue;
                    }
                }
            }
            i = w0.we; continue;
        }
        i++;
    }
    flush_raw(len);
}

struct CompactMap {
    static constexpr uint16_t EMPTY = 0xFFFFu;
    struct Entry { uint16_t k; uint32_t v; };
    std::vector<Entry> tab;
    size_t n_used = 0;

    void grow(size_t new_cap) {
        std::vector<Entry> nt(new_cap, {EMPTY, 0});
        size_t mask = new_cap - 1;
        for (const auto& e : tab) {
            if (e.k == EMPTY) continue;
            size_t slot = ((size_t)e.k * 2654435761u) & mask;
            while (nt[slot].k != EMPTY) slot = (slot + 1) & mask;
            nt[slot] = e;
        }
        tab.swap(nt);
    }
    inline void add(uint16_t k, uint32_t dv) {
        if (tab.empty()) grow(16);
        else if ((n_used + 1) * 10 >= tab.size() * 7) grow(tab.size() * 2);
        size_t mask = tab.size() - 1;
        size_t slot = ((size_t)k * 2654435761u) & mask;
        while (true) {
            if (tab[slot].k == k) {
                uint64_t nv = (uint64_t)tab[slot].v + dv;
                tab[slot].v = (nv > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (uint32_t)nv;
                return;
            }
            if (tab[slot].k == EMPTY) { tab[slot] = {k, dv}; n_used++; return; }
            slot = (slot + 1) & mask;
        }
    }
};

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: build_sci_cooc_64gb <tok_dir> <lang_dir> [dump_gb_per_domain=2.0] [prefix=cooc64g] [max_gb_per_dom=999] [--boundary-pure] [--domains d0,d1,...]\n";
        return 1;
    }
    std::string dir = argv[1];
    std::string lang_root = argv[2];
    double dump_gb_dom = (argc >= 4 && argv[3][0] != '-') ? std::atof(argv[3]) : 2.0;
    std::string prefix = (argc >= 5 && argv[4][0] != '-') ? argv[4] : "cooc64g";
    double max_gb_dom = (argc >= 6 && argv[5][0] != '-') ? std::atof(argv[5]) : 999.0;
    bool boundary_pure = false;
    std::vector<std::string> domains = {"math", "arxiv", "code", "reasoning", "english"};
    for (int ai = 3; ai < argc; ++ai) {
        std::string arg = argv[ai];
        if (arg == "--boundary-pure") boundary_pure = true;
        else if (arg == "--domains" && ai + 1 < argc) domains = split_csv(argv[++ai]);
    }
    const size_t n_dom = std::max<size_t>(1, domains.size());

    auto t0 = std::chrono::steady_clock::now();
    int n_threads = omp_get_max_threads();
    std::cout << "[SCI-COOC-64GB] threads=" << n_threads << " dir=" << dir << " domains=" << n_dom
              << " dump_gb_dom=" << dump_gb_dom << " max_gb_dom=" << max_gb_dom
              << " boundary_pure=" << (boundary_pure ? "ON" : "OFF") << "\n" << std::flush;

    auto toks = load_brt(dir + "/vocab.brt");
    auto cost = load_vec<float>(dir + "/unigram_cost.f32");
    auto otypes = load_vec<uint8_t>(dir + "/tok_ortho_type.u8");
    const uint32_t V = (uint32_t)toks.size();
    FastTrie trie; trie.build(toks);

    // 1. Build N-domain-balanced K_ANC = 8,192 anchors from train3gb_toks.u32 + train3gb_doc_lang.u8
    const uint32_t K_ANC = 8192;
    const uint32_t N_COLS = 4 * K_ANC; // 32,768 (exact uint16_t)
    std::vector<int32_t> anc_id(V, -1);
    {
        auto tr_toks = load_vec<uint32_t>(dir + "/train3gb_toks.u32");
        auto tr_doffs = load_vec<uint64_t>(dir + "/train3gb_doc_offs.u64");
        auto tr_dlang = load_vec<uint8_t>(dir + "/train3gb_doc_lang.u8");
        std::vector<std::vector<uint64_t>> lf(n_dom, std::vector<uint64_t>(V, 0));
        for (size_t di = 0; di < tr_dlang.size(); ++di) {
            uint8_t lg = tr_dlang[di]; if (lg >= n_dom) continue;
            uint64_t s0 = tr_doffs[di], s1 = tr_doffs[di + 1];
            auto& f_lg = lf[lg];
            for (uint64_t p = s0; p < s1; ++p) f_lg[tr_toks[p]]++;
        }
        std::vector<std::vector<uint32_t>> l_ord(n_dom);
        uint32_t k_top = std::min<uint32_t>(V, 4096u);
        for (size_t lg = 0; lg < n_dom; ++lg) {
            l_ord[lg].resize(V); std::iota(l_ord[lg].begin(), l_ord[lg].end(), 0);
            std::partial_sort(l_ord[lg].begin(), l_ord[lg].begin() + k_top, l_ord[lg].end(),
                              [&](uint32_t a, uint32_t b) { return lf[lg][a] > lf[lg][b]; });
        }
        std::vector<size_t> ptr(n_dom, 0); uint32_t n_anc = 0;
        while (n_anc < K_ANC) {
            bool prog = false;
            for (size_t lg = 0; lg < n_dom && n_anc < K_ANC; ++lg) {
                while (ptr[lg] < k_top && anc_id[l_ord[lg][ptr[lg]]] >= 0) ptr[lg]++;
                if (ptr[lg] < k_top) { anc_id[l_ord[lg][ptr[lg]++]] = (int32_t)(n_anc++); prog = true; }
            }
            if (!prog) break;
        }
        std::cout << "[ANCHORS] K_ANC=" << n_anc << " N_COLS=" << N_COLS << " V=" << V << "\n" << std::flush;
    }

    // 2. Sharded streaming co-occurrence across all N domains/languages!
    const int N_SHARDS = 32;
    std::vector<CompactMap> rows(V);
    std::vector<uint64_t> freq64(V, 0);
    std::vector<uint64_t> col_tot(N_COLS, 0);
    struct PairRec { uint32_t u; uint16_t c; };

    std::ofstream f_dump;
    if (dump_gb_dom > 0.0) {
        f_dump.open(dir + "/w2v_stream_toks.u32", std::ios::binary);
    }
    uint64_t dump_toks_tot = 0;

    const size_t CHUNK_BYTES = 128ULL * 1024ULL * 1024ULL; // 128 MB blocks
    std::vector<uint8_t> raw_buf(CHUNK_BYTES);
    uint64_t tot_bytes = 0, tot_toks = 0;

    for (size_t d_idx = 0; d_idx < n_dom; ++d_idx) {
        std::string path = lang_root + "/" + domains[d_idx] + "/train/text.txt";
        std::ifstream fin(path, std::ios::binary);
        if (!fin) { std::cerr << "[WARN] Missing " << path << "\n"; continue; }
        uint64_t dom_bytes = 0;
        uint64_t dump_cap = (uint64_t)(dump_gb_dom * 1e9);
        uint64_t max_dom_cap = (uint64_t)(max_gb_dom * 1e9);
        auto td0 = std::chrono::steady_clock::now();

        while (fin && dom_bytes < max_dom_cap) {
            fin.read((char*)raw_buf.data(), (std::streamsize)CHUNK_BYTES);
            size_t got = (size_t)fin.gcount();
            if (got == 0) break;

            // Split chunk on newlines into ~256 slices for OpenMP balance
            const int N_SL = std::max(n_threads * 4, 64);
            std::vector<size_t> off(N_SL + 1, 0);
            off[N_SL] = got;
            for (int s = 1; s < N_SL; ++s) {
                size_t pos = (got * (size_t)s) / (size_t)N_SL;
                while (pos < got && raw_buf[pos] != '\n') pos++;
                if (pos < got) pos++;
                off[s] = pos;
            }

            std::vector<std::vector<std::vector<PairRec>>> t_sh(n_threads, std::vector<std::vector<PairRec>>(N_SHARDS));
            std::vector<std::vector<uint64_t>> t_fq(n_threads, std::vector<uint64_t>(V, 0));
            std::vector<std::vector<uint64_t>> t_ct(n_threads, std::vector<uint64_t>(N_COLS, 0));
            bool do_dump = (dump_gb_dom > 0.0 && dom_bytes < dump_cap);
            std::vector<std::vector<uint32_t>> sl_toks(do_dump ? N_SL : 0);
            uint64_t chunk_toks = 0;

            #pragma omp parallel reduction(+:chunk_toks)
            {
                int tid = omp_get_thread_num();
                auto& lsh = t_sh[tid]; auto& lfq = t_fq[tid]; auto& lct = t_ct[tid];
                Scratch sc; std::vector<uint32_t> ids;

                #pragma omp for schedule(dynamic, 1)
                for (int s = 0; s < N_SL; ++s) {
                    size_t a = off[s], b = off[s + 1];
                    if (b <= a) continue;
                    // Process doc-by-doc (separated by \n\n or max 8KB chunks) to keep Viterbi fast & doc-clean
                    size_t p = a;
                    while (p < b) {
                        size_t e = std::min(b, p + 4096);
                        if (e < b) {
                            size_t nl = e;
                            while (nl > p + 512 && raw_buf[nl - 1] != '\n') nl--;
                            if (nl > p + 512) e = nl;
                        }
                        encode_sci_ids_only(raw_buf.data() + p, e - p, trie, cost, otypes, ids, sc, boundary_pure);
                        size_t L = ids.size();
                        chunk_toks += L;
                        if (do_dump) {
                            sl_toks[s].insert(sl_toks[s].end(), ids.begin(), ids.end());
                            sl_toks[s].push_back(256u); // <|endoftext|> separator
                        }
                        for (size_t k = 0; k < L; ++k) {
                            uint32_t u = ids[k];
                            lfq[u]++;
                            uint32_t sh = u & (N_SHARDS - 1);
                            auto& vec = lsh[sh];
                            if (k + 1 < L) { int32_t a1 = anc_id[ids[k + 1]]; if (a1 >= 0) { uint16_t c = (uint16_t)a1; vec.push_back({u, c}); lct[c]++; } }
                            if (k > 0)     { int32_t a1 = anc_id[ids[k - 1]]; if (a1 >= 0) { uint16_t c = (uint16_t)(K_ANC + a1); vec.push_back({u, c}); lct[c]++; } }
                            if (k + 2 < L) { int32_t a2 = anc_id[ids[k + 2]]; if (a2 >= 0) { uint16_t c = (uint16_t)(2 * K_ANC + a2); vec.push_back({u, c}); lct[c]++; } }
                            if (k >= 2)    { int32_t a2 = anc_id[ids[k - 2]]; if (a2 >= 0) { uint16_t c = (uint16_t)(3 * K_ANC + a2); vec.push_back({u, c}); lct[c]++; } }
                        }
                        p = e;
                    }
                }
            }

            if (do_dump) {
                for (int s = 0; s < N_SL; ++s) {
                    if (!sl_toks[s].empty()) {
                        f_dump.write((const char*)sl_toks[s].data(), sl_toks[s].size() * sizeof(uint32_t));
                        dump_toks_tot += sl_toks[s].size();
                    }
                }
            }

            // Lock-free parallel shard merge!
            #pragma omp parallel for schedule(dynamic, 1)
            for (int sh = 0; sh < N_SHARDS; ++sh) {
                for (int t = 0; t < n_threads; ++t) {
                    for (const auto& pr : t_sh[t][sh]) rows[pr.u].add(pr.c, 1u);
                    std::vector<PairRec>().swap(t_sh[t][sh]);
                }
            }
            for (int t = 0; t < n_threads; ++t) {
                for (uint32_t v = 0; v < V; ++v) freq64[v] += t_fq[t][v];
                for (uint32_t c = 0; c < N_COLS; ++c) col_tot[c] += t_ct[t][c];
            }
            dom_bytes += got; tot_bytes += got; tot_toks += chunk_toks;
        }
        double el_d = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
        std::cout << "  [" << domains[d_idx] << "] " << std::fixed << std::setprecision(2)
                  << (dom_bytes / 1e9) << " GB done in " << el_d << "s (" << (dom_bytes / 1e6 / std::max(el_d, 1e-3))
                  << " MB/s) | cum_GB=" << (tot_bytes / 1e9) << "\n" << std::flush;
    }
    if (f_dump.is_open()) f_dump.close();

    uint32_t z0 = 0, lt100 = 0, lt200 = 0;
    for (uint32_t v = PROTECTED_V; v < V; ++v) {
        if (freq64[v] == 0) z0++;
        if (freq64[v] < 100) lt100++;
        if (freq64[v] < 200) lt200++;
    }
    std::cout << "[64GB-FREQ] tot_bytes=" << tot_bytes << " tot_toks=" << tot_toks
              << " B/tok=" << ((double)tot_bytes / std::max<double>((double)tot_toks, 1.0))
              << " | learned_zero=" << z0 << " <100=" << lt100 << " <200=" << lt200
              << " | w2v_dump_toks=" << dump_toks_tot << "\n" << std::flush;

    save_vec(dir + "/freq_64gb.u64", freq64);
    std::vector<uint64_t> indptr(V + 1, 0);
    for (uint32_t v = 0; v < V; ++v) indptr[v + 1] = indptr[v] + rows[v].n_used;
    std::vector<uint16_t> col_out; col_out.reserve(indptr[V]);
    std::vector<uint32_t> val_out; val_out.reserve(indptr[V]);
    std::vector<std::pair<uint16_t, uint32_t>> tmp;
    for (uint32_t v = 0; v < V; ++v) {
        tmp.clear(); tmp.reserve(rows[v].n_used);
        for (const auto& e : rows[v].tab) if (e.k != CompactMap::EMPTY) tmp.push_back({e.k, e.v});
        std::sort(tmp.begin(), tmp.end());
        for (const auto& kv : tmp) { col_out.push_back(kv.first); val_out.push_back(kv.second); }
        std::vector<CompactMap::Entry>().swap(rows[v].tab);
    }
    save_vec(dir + "/" + prefix + "_indptr.u64", indptr);
    save_vec(dir + "/" + prefix + "_col.u16", col_out);
    save_vec(dir + "/" + prefix + "_val.u32", val_out);
    save_vec(dir + "/" + prefix + "_col_tot.u64", col_tot);
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[SAVED " << prefix << "] nnz=" << val_out.size() << " total_elapsed=" << el << "s!\n" << std::flush;
    return 0;
}
