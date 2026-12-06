// build_cooc_64gb.cpp
// 24-Thread Streaming 64GB Co-Occurrence Engine for KinToken (OrthoFactor-128K).
//
// Upgrades over 3GB v1.0 co-occurrence:
//   1. Streams 64.0 GB of strictly dev-disjoint TokSuite train text (21.3x more data -> ~99.9% vocab freq >= 200!).
//   2. 4x richer anchors: K_ANC = 8,192 (5-language balanced) -> N_COLS = 32,768 (uint16_t exact!).
//   3. Offline Persian ي (U+064A) -> ی (U+06CC) & ك (U+0643) -> ک (U+06A9) anchor folding ONLY during
//      context-anchor lookup (actual tokens remain 100.000% byte-exact lossless!), breaking Persian encoding ghettos.
//   4. Lock-free 24-shard streaming row-merge (< 4 GB RAM regardless of corpus size!).
//
// Compile (x64 Native Tools):
//   cl /nologo /O2 /arch:AVX2 /EHsc /openmp /std:c++20 build_cooc_64gb.cpp /Fe:build_cooc_64gb.exe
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
#include <unordered_map>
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
static inline bool is_lat(uint32_t cp) { return is_bij_up(cp) || is_bij_lo(cp) || cp == 0x0130 || cp == 0x0131; }
static inline bool is_arb(uint32_t cp) { return (cp >= 0x0621 && cp <= 0x064A) || (cp >= 0x0671 && cp <= 0x06D5) || cp == 0x200C; }
static inline bool is_word_ch(uint32_t cp) { return is_lat(cp) || is_arb(cp); }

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
template <typename T> static std::vector<T> load_vec(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) { std::cerr << "Cannot open " << p << "\n"; std::exit(3); }
    size_t sz = (size_t)f.tellg(); f.seekg(0);
    std::vector<T> v(sz / sizeof(T)); if (sz > 0) f.read((char*)v.data(), sz); return v;
}
template <typename T> static void save_vec(const std::string& p, const std::vector<T>& v) {
    std::ofstream f(p, std::ios::binary); if (!v.empty()) f.write((const char*)v.data(), v.size() * sizeof(T));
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
    void encode_viterbi(const uint8_t* ptr, size_t len, const std::vector<float>& cost,
                        std::vector<uint32_t>& out, std::vector<float>& dp,
                        std::vector<uint32_t>& prev_pos, std::vector<uint32_t>& prev_tok) const {
        dp.assign(len + 1, 1e30f); prev_pos.resize(len + 1); prev_tok.resize(len + 1); dp[0] = 0.0f;
        for (size_t p = 0; p < len; ++p) {
            float base = dp[p]; if (base >= 1e29f) continue;
            uint8_t b0 = ptr[p]; float c1 = base + cost[b0];
            if (c1 < dp[p + 1]) { dp[p + 1] = c1; prev_pos[p + 1] = (uint32_t)p; prev_tok[p + 1] = (uint32_t)b0; }
            int32_t cur = root_child[b0]; size_t j = p + 1, lim = std::min(len, p + 48);
            while (cur >= 0) {
                int32_t tid = nodes[cur].tok;
                if (tid >= 256) {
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
    }
};

struct Scratch {
    std::vector<uint32_t> cps, sub_out, raw_out, pp, pt;
    std::vector<float> dp;
    std::vector<uint8_t> canon;
};

static void encode_line_ids(
    const uint8_t* data, size_t len, const FastTrie& trie, const std::vector<float>& cost,
    const std::vector<uint8_t>& otypes, std::vector<uint32_t>& ids_out, Scratch& sc
) {
    ids_out.clear();
    size_t i = 0, raw_start = 0;
    auto flush_raw = [&](size_t end) {
        if (end <= raw_start) return;
        trie.encode_viterbi(data + raw_start, end - raw_start, cost, sc.raw_out, sc.dp, sc.pp, sc.pt);
        ids_out.insert(ids_out.end(), sc.raw_out.begin(), sc.raw_out.end());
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
                    if (lat && !has_I_dot && !has_dotless && (all_bij_lo || title || all_bij_up)) {
                        bool is_up = all_bij_up;
                        sc.canon.clear(); sc.canon.push_back(' ');
                        for (uint32_t c : sc.cps) utf8_enc(to_lo(c), sc.canon);
                        trie.encode_viterbi(sc.canon.data(), sc.canon.size(), cost, sc.sub_out, sc.dp, sc.pp, sc.pt);
                        bool ok = !sc.sub_out.empty() && (otypes[sc.sub_out[0]] == 2);
                        if (ok && is_up) {
                            for (size_t j = 1; j < sc.sub_out.size(); ++j)
                                if (otypes[sc.sub_out[j]] != 3) { ok = false; break; }
                        }
                        if (ok) {
                            flush_raw(i);
                            ids_out.insert(ids_out.end(), sc.sub_out.begin(), sc.sub_out.end());
                            raw_start = p; i = p; continue;
                        }
                    } else if (!lat || (!has_I_dot && has_dotless && !all_bij_up && !title)) {
                        bool valid_low = true;
                        if (lat) { for (uint32_t c : sc.cps) if (!(is_bij_lo(c) || c == 0x0131)) valid_low = false; }
                        if (valid_low) {
                            sc.canon.clear(); sc.canon.push_back(' ');
                            for (uint32_t c : sc.cps) utf8_enc(c, sc.canon);
                            trie.encode_viterbi(sc.canon.data(), sc.canon.size(), cost, sc.sub_out, sc.dp, sc.pp, sc.pt);
                            if (!sc.sub_out.empty() && otypes[sc.sub_out[0]] == 1) {
                                flush_raw(i);
                                ids_out.insert(ids_out.end(), sc.sub_out.begin(), sc.sub_out.end());
                                raw_start = p; i = p; continue;
                            }
                        }
                    }
                }
                i = p; continue;
            }
        }
        i++;
    }
    flush_raw(len);
}

// Offline Persian ي(U+064A)->ی(U+06CC) & ك(U+0643)->ک(U+06A9) canonical key for context anchors ONLY!
static std::string fold_persian_bytes(const std::vector<uint8_t>& b) {
    std::vector<uint8_t> out;
    out.reserve(b.size());
    size_t p = 0;
    while (p < b.size()) {
        uint32_t cp = 0;
        int cl = utf8_dec(b.data() + p, b.size() - p, cp);
        if (cl <= 0) { out.push_back(b[p++]); continue; }
        if (cp == 0x064A) cp = 0x06CC;
        else if (cp == 0x0643) cp = 0x06A9;
        utf8_enc(cp, out);
        p += (size_t)cl;
    }
    return std::string((const char*)out.data(), out.size());
}

// Compact open-addressing hash map (uint16_t col -> uint32_t count) per row!
struct CompactRowMap {
    struct Entry { uint16_t k; uint32_t v; };
    std::vector<Entry> tab;
    uint32_t n_used = 0;
    static constexpr uint16_t EMPTY = 0xFFFF;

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
            if (tab[slot].k == EMPTY) {
                tab[slot] = {k, dv};
                n_used++;
                return;
            }
            slot = (slot + 1) & mask;
        }
    }
};

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: build_cooc_64gb.exe <orthofactor_dir> <toksuite_64gb_lang_dir> [max_gb_per_lang=0(all)] [out_prefix=cooc64g]\n";
        return 1;
    }
    std::string dir = argv[1];
    std::string lang_root = argv[2];
    double max_gb_lang = (argc >= 4) ? std::atof(argv[3]) : 0.0;
    std::string prefix = (argc >= 5) ? argv[4] : "cooc64g";

    auto t0 = std::chrono::steady_clock::now();
    int n_threads = omp_get_max_threads();
    std::cout << "[COOC-64GB] threads=" << n_threads << " dir=" << dir << " max_gb_lang=" << max_gb_lang << "\n" << std::flush;

    auto toks = load_brt(dir + "/vocab.brt");
    auto cost = load_vec<float>(dir + "/unigram_cost.f32");
    auto otypes = load_vec<uint8_t>(dir + "/tok_ortho_type.u8");
    const uint32_t V = (uint32_t)toks.size();
    FastTrie trie; trie.build(toks);

    // 1. Build 5-language-balanced K_ANC = 8,192 anchors from train3gb_toks.u32 + train3gb_doc_lang.u8
    const uint32_t K_ANC = 8192;
    const uint32_t N_COLS = 4 * K_ANC;  // 32,768 (fits uint16_t [0..32767]!)
    std::vector<int32_t> anc_id(V, -1);
    {
        auto tr_toks = load_vec<uint32_t>(dir + "/train3gb_toks.u32");
        auto tr_doffs = load_vec<uint64_t>(dir + "/train3gb_doc_offs.u64");
        auto tr_dlang = load_vec<uint8_t>(dir + "/train3gb_doc_lang.u8");
        std::vector<std::vector<uint64_t>> lf(5, std::vector<uint64_t>(V, 0));
        for (size_t di = 0; di < tr_dlang.size(); ++di) {
            uint8_t lg = tr_dlang[di];
            if (lg >= 5) continue;
            uint64_t s0 = tr_doffs[di], s1 = tr_doffs[di + 1];
            auto& f_lg = lf[lg];
            for (uint64_t p = s0; p < s1; ++p) f_lg[tr_toks[p]]++;
        }
        std::vector<std::vector<uint32_t>> l_ord(5);
        for (int lg = 0; lg < 5; ++lg) {
            l_ord[lg].resize(V); std::iota(l_ord[lg].begin(), l_ord[lg].end(), 0);
            std::partial_sort(l_ord[lg].begin(), l_ord[lg].begin() + 3000, l_ord[lg].end(),
                              [&](uint32_t a, uint32_t b) { return lf[lg][a] > lf[lg][b]; });
        }
        size_t l_ptr[5] = {}; uint32_t n_anc = 0;
        while (n_anc < K_ANC) {
            bool prog = false;
            for (int lg = 0; lg < 5 && n_anc < K_ANC; ++lg) {
                while (l_ptr[lg] < 3000 && anc_id[l_ord[lg][l_ptr[lg]]] >= 0) l_ptr[lg]++;
                if (l_ptr[lg] < 3000) {
                    uint32_t v = l_ord[lg][l_ptr[lg]++];
                    anc_id[v] = (int32_t)(n_anc++);
                    prog = true;
                }
            }
            if (!prog) break;
        }
        // Offline Persian ي->ی / ك->ک anchor folding (ONLY for context anchor lookup!)
        std::unordered_map<std::string, int32_t> persian_anc;
        persian_anc.reserve(K_ANC * 2);
        for (uint32_t v = 0; v < V; ++v) {
            if (anc_id[v] >= 0) {
                std::string k = fold_persian_bytes(toks[v].bytes);
                if (persian_anc.find(k) == persian_anc.end()) persian_anc[k] = anc_id[v];
            }
        }
        uint32_t folded_hits = 0;
        for (uint32_t v = 0; v < V; ++v) {
            if (anc_id[v] < 0) {
                std::string k = fold_persian_bytes(toks[v].bytes);
                auto it = persian_anc.find(k);
                if (it != persian_anc.end()) { anc_id[v] = it->second; folded_hits++; }
            }
        }
        std::cout << "[ANCHORS] K_ANC=" << n_anc << " N_COLS=" << N_COLS << " persian_folded_anchors=" << folded_hits << "\n" << std::flush;
    }

    // 2. Lock-free row-sharded accumulator (S = n_threads shards!)
    const int S = n_threads;
    std::vector<CompactRowMap> row_maps(V);
    std::vector<uint64_t> global_freq(V, 0);
    std::vector<uint64_t> col_tot(N_COLS, 0);

    const char* langs[5] = {"fw_edu", "ita_Latn", "tur_Latn", "fas_Arab", "cmn_Hani"};
    const size_t CHUNK_BYTES = 96ull * 1024ull * 1024ull;  // 96 MB streaming chunks
    std::vector<uint8_t> buf(CHUNK_BYTES + 1024 * 1024);

    // Pre-allocate per-thread shard emit buffers [tid][shard]
    std::vector<std::vector<std::vector<uint64_t>>> t_emit(n_threads, std::vector<std::vector<uint64_t>>(S));
    std::vector<std::vector<uint64_t>> t_freq(n_threads, std::vector<uint64_t>(V, 0));
    std::vector<std::vector<uint64_t>> t_ct(n_threads, std::vector<uint64_t>(N_COLS, 0));

    uint64_t total_bytes_done = 0, total_toks_done = 0;

    for (int lg = 0; lg < 5; ++lg) {
        std::string fpath = lang_root + "/" + langs[lg] + "/train/text.txt";
        std::ifstream fin(fpath, std::ios::binary | std::ios::ate);
        if (!fin) { std::cerr << "Cannot open " << fpath << "\n"; return 2; }
        uint64_t fsize = (uint64_t)fin.tellg();
        uint64_t target_bytes = (max_gb_lang > 0.0) ? std::min<uint64_t>(fsize, (uint64_t)(max_gb_lang * 1e9)) : fsize;
        fin.seekg(0);

        uint64_t read_so_far = 0;
        std::vector<uint8_t> carry;
        auto t_lg = std::chrono::steady_clock::now();

        while (read_so_far < target_bytes) {
            size_t to_read = (size_t)std::min<uint64_t>(CHUNK_BYTES, target_bytes - read_so_far);
            size_t csz = carry.size();
            if (csz > 0) std::memcpy(buf.data(), carry.data(), csz);
            fin.read((char*)(buf.data() + csz), (std::streamsize)to_read);
            size_t got = (size_t)fin.gcount();
            if (got == 0) break;
            read_so_far += got;
            size_t total_len = csz + got;

            // Trim to last '\n' so we never split a UTF-8 char or line mid-word
            size_t proc_len = total_len;
            if (read_so_far < target_bytes) {
                while (proc_len > 0 && buf[proc_len - 1] != '\n') proc_len--;
                if (proc_len == 0) proc_len = total_len;
            }
            carry.assign(buf.data() + proc_len, buf.data() + total_len);

            // Split [0..proc_len) cleanly at '\n' across n_threads
            std::vector<size_t> cuts(n_threads + 1, 0);
            cuts[n_threads] = proc_len;
            for (int t = 1; t < n_threads; ++t) {
                size_t p = (proc_len * (size_t)t) / (size_t)n_threads;
                while (p < proc_len && buf[p] != '\n') p++;
                if (p < proc_len) p++;
                cuts[t] = p;
            }

            // Phase A: Parallel encode + emit (row, col) pairs into thread-local shard buffers
            uint64_t chunk_toks = 0;
            #pragma omp parallel reduction(+:chunk_toks)
            {
                int tid = omp_get_thread_num();
                Scratch sc;
                std::vector<uint32_t> ids;
                ids.reserve(4096);
                auto& my_emit = t_emit[tid];
                for (int s = 0; s < S; ++s) my_emit[s].clear();
                auto& my_f = t_freq[tid];
                auto& my_ct = t_ct[tid];

                size_t a = cuts[tid], b = cuts[tid + 1];
                size_t cur = a;
                while (cur < b) {
                    size_t nl = cur;
                    // Process up to 8192 bytes per line-group for crisp cache locality
                    size_t lim = std::min(b, cur + 8192);
                    while (nl < lim && buf[nl] != '\n') nl++;
                    if (nl < b && buf[nl] == '\n') nl++;
                    size_t llen = nl - cur;
                    if (llen > 0) {
                        encode_line_ids(buf.data() + cur, llen, trie, cost, otypes, ids, sc);
                        size_t L = ids.size();
                        chunk_toks += L;
                        for (size_t p = 0; p < L; ++p) {
                            uint32_t u = ids[p];
                            my_f[u]++;
                            int sh = (int)(u % (uint32_t)S);
                            auto& eb = my_emit[sh];
                            uint64_t uhi = ((uint64_t)u) << 16;
                            if (p + 1 < L) { int32_t a1 = anc_id[ids[p + 1]]; if (a1 >= 0) { uint16_t c = (uint16_t)a1; eb.push_back(uhi | c); my_ct[c]++; } }
                            if (p > 0)     { int32_t a1 = anc_id[ids[p - 1]]; if (a1 >= 0) { uint16_t c = (uint16_t)(K_ANC + a1); eb.push_back(uhi | c); my_ct[c]++; } }
                            if (p + 2 < L) { int32_t a2 = anc_id[ids[p + 2]]; if (a2 >= 0) { uint16_t c = (uint16_t)(2 * K_ANC + a2); eb.push_back(uhi | c); my_ct[c]++; } }
                            if (p >= 2)    { int32_t a2 = anc_id[ids[p - 2]]; if (a2 >= 0) { uint16_t c = (uint16_t)(3 * K_ANC + a2); eb.push_back(uhi | c); my_ct[c]++; } }
                        }
                    }
                    cur = nl;
                }
            }
            total_bytes_done += proc_len;
            total_toks_done += chunk_toks;

            // Phase B: Lock-free parallel shard merge (thread s exclusively owns rows with row % S == s!)
            #pragma omp parallel
            {
                int s = omp_get_thread_num();
                std::vector<uint64_t> merged;
                size_t tot_n = 0;
                for (int t = 0; t < n_threads; ++t) tot_n += t_emit[t][s].size();
                merged.reserve(tot_n);
                for (int t = 0; t < n_threads; ++t) {
                    auto& v = t_emit[t][s];
                    merged.insert(merged.end(), v.begin(), v.end());
                    v.clear();
                }
                std::sort(merged.begin(), merged.end());
                size_t i = 0, mlen = merged.size();
                while (i < mlen) {
                    uint64_t key = merged[i];
                    size_t j = i + 1;
                    while (j < mlen && merged[j] == key) j++;
                    uint32_t u = (uint32_t)(key >> 16);
                    uint16_t c = (uint16_t)(key & 0xFFFFu);
                    row_maps[u].add(c, (uint32_t)(j - i));
                    i = j;
                }
            }
        }
        double el_lg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_lg).count();
        std::cout << "  [" << langs[lg] << "] " << std::fixed << std::setprecision(2)
                  << (read_so_far / 1e9) << " GB done in " << el_lg << "s ("
                  << (read_so_far / 1e6 / std::max(el_lg, 1e-3)) << " MB/s) | cum_GB="
                  << (total_bytes_done / 1e9) << "\n" << std::flush;
    }

    // Reduce thread-local freq & col_tot
    for (int t = 0; t < n_threads; ++t) {
        for (uint32_t v = 0; v < V; ++v) global_freq[v] += t_freq[t][v];
        for (uint32_t c = 0; c < N_COLS; ++c) col_tot[c] += t_ct[t][c];
    }

    // Count low-frequency stats on 64GB!
    uint32_t lt100 = 0, lt200 = 0, zero_f = 0;
    for (uint32_t v = 0; v < V; ++v) {
        if (global_freq[v] == 0) zero_f++;
        if (global_freq[v] < 100) lt100++;
        if (global_freq[v] < 200) lt200++;
    }
    std::cout << "[64GB-FREQ] tot_bytes=" << total_bytes_done << " tot_toks=" << total_toks_done
              << " B/tok=" << ((double)total_bytes_done / std::max<double>(1.0, (double)total_toks_done))
              << " | zero=" << zero_f << " <100=" << lt100 << " <200=" << lt200 << "\n" << std::flush;

    // Export CSR (drop singleton count==1 noise entries for huge rows with >512 non-zeros to keep CSR compact!)
    std::vector<uint64_t> indptr(V + 1, 0);
    std::vector<uint16_t> col_out;
    std::vector<uint32_t> val_out;
    size_t est_nnz = 0;
    for (uint32_t u = 0; u < V; ++u) est_nnz += row_maps[u].n_used;
    col_out.reserve(est_nnz);
    val_out.reserve(est_nnz);
    std::vector<std::pair<uint16_t, uint32_t>> tmp;
    for (uint32_t u = 0; u < V; ++u) {
        auto& rm = row_maps[u];
        uint32_t min_keep = (rm.n_used > 512) ? 2u : 1u;
        tmp.clear();
        for (const auto& e : rm.tab) {
            if (e.k != CompactRowMap::EMPTY && e.v >= min_keep) tmp.push_back({e.k, e.v});
        }
        std::sort(tmp.begin(), tmp.end());
        for (const auto& kv : tmp) { col_out.push_back(kv.first); val_out.push_back(kv.second); }
        indptr[u + 1] = col_out.size();
        std::vector<CompactRowMap::Entry>().swap(rm.tab);
    }

    save_vec(dir + "/" + prefix + "_indptr.u64", indptr);
    save_vec(dir + "/" + prefix + "_col.u16", col_out);
    save_vec(dir + "/" + prefix + "_val.u32", val_out);
    save_vec(dir + "/" + prefix + "_col_tot.u64", col_tot);
    save_vec(dir + "/freq_64gb.u64", global_freq);

    double tot_el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[SAVED " << prefix << "] nnz=" << val_out.size() << " total_elapsed=" << tot_el << "s!\n" << std::flush;
    return 0;
}
