// build_sci_orthofactor.cpp
// Cross-platform (Linux g++ / Windows MSVC) C++20 Multi-Word STEM/Math/Code Option-B OrthoFactor Tokenizer!
//
// Upgrades over v1 build_orthofactor.cpp:
//   1. 64 Reserved Special Tokens at IDs 256..319 (<|endoftext|>, <|bos|>, <|eos|>, <|pad|>,
//      <|im_start|>, <|im_end|>, <|think|>, </|think|>, <|lookup|>, </|lookup|>, <|evidence|>,
//      </|evidence|>, <|code|>, </|code|>, <|output|>, </|output|>, <|reserved_0..47|>),
//      permanently protected from pruning (always FIXED ortho mode 0, always K=1 singletons!).
//   2. Multi-word English/STEM Option-B Orthography: canonical multi-word tokens (" of the",
//      " such that", " gradient descent") support all 6 bijective modes:
//        0: " of the" | 1: " Of the" | 2: "of the" | 3: "Of the" | 4: " OF THE" | 5: "OF THE"
//      Splitting clauses right before mid-clause Title/ALLCAPS words guarantees 100.000% exact
//      byte-for-byte lossless roundtrip across English, LaTeX, Math, and Code!
//   3. Zero hardcoded paths or byte counts (works on both Windows & Linux H200!).
//
// Compile Windows: cl /nologo /O2 /arch:AVX2 /EHsc /openmp /std:c++20 build_sci_orthofactor.cpp /Fe:build_sci_orthofactor.exe
// Compile Linux:   g++ -O3 -march=native -fopenmp -std=c++20 build_sci_orthofactor.cpp -o build_sci_orthofactor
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
#include <unordered_set>
#include <vector>

static constexpr uint32_t N_SPECIAL = 64;
static constexpr uint32_t PROTECTED_V = 256 + N_SPECIAL; // 0..255 bytes + 256..319 special tokens

static std::vector<std::string> get_special_tokens() {
    std::vector<std::string> sp = {
        "<|endoftext|>", "<|bos|>", "<|eos|>", "<|pad|>",
        "<|im_start|>", "<|im_end|>",
        "<|think|>", "</|think|>",
        "<|lookup|>", "</|lookup|>",
        "<|evidence|>", "</|evidence|>",
        "<|code|>", "</|code|>",
        "<|output|>", "</|output|>",
    };
    for (uint32_t i = 0; sp.size() < N_SPECIAL; ++i) {
        sp.push_back("<|reserved_" + std::to_string(i) + "|>");
    }
    return sp;
}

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
    if (b0 >= 0xC3 && b0 <= 0xC9) return 1; // Latin-extended (Italian/Turkish/French/German)
    if (b0 >= 0xCC && b0 <= 0xDF) return 2; // Arabic/Persian/Greek/Cyrillic
    if (b0 == 0xE2 && pos + 2 < len && data[pos + 1] == 0x80 && data[pos + 2] == 0x8C) return 2; // Persian ZWNJ
    if (b0 >= 0xE4 && b0 <= 0xE9) return 3; // CJK Unified Ideographs
    return 0; // Atomic symbol/punctuation
}
static inline bool prev_is_latin_ext(const uint8_t* data, size_t pos) {
    if (pos >= 2 && (data[pos - 1] & 0xC0) == 0x80 && data[pos - 2] >= 0xC3 && data[pos - 2] <= 0xC9) return true;
    return false;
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

// Classify deterministic ortho type from token bytes alone!
//   0 = FIXED        (1 mode: {0}) -> bytes 0..255, specials 256..319, code idents, LaTeX, punct, indent, digits
//   2 = LATIN_FULL   (6 modes)     -> " " + >=2 ASCII lowercase letters/internal single spaces (1..4 words!)
//   3 = SUBWORD_CASE (3 modes)     -> no space, >=2 ASCII lowercase letters (continuation subword)
static uint8_t classify_sci_ortho(uint32_t tid, const std::vector<uint8_t>& b) {
    if (tid < PROTECTED_V || b.size() < 2) return 0;
    bool has_sp = (b[0] == ' ');
    size_t p = has_sp ? 1 : 0;
    if (p >= b.size()) return 0;
    if (!is_ascii_lo(b[p])) return 0; // first char after optional space must be lowercase letter
    if (!is_ascii_lo(b.back())) return 0; // no trailing space
    uint32_t n_letters = 0;
    bool prev_sp = false;
    for (size_t k = p; k < b.size(); ++k) {
        uint8_t c = b[k];
        if (is_ascii_lo(c)) {
            n_letters++;
            prev_sp = false;
        } else if (has_sp && c == ' ' && !prev_sp) {
            prev_sp = true; // internal single space allowed in multi-word LATIN_FULL phrases!
        } else {
            return 0;
        }
    }
    if (n_letters < 2) return 0;
    return has_sp ? 2 : 3;
}

static void decode_sci_mode(const std::vector<uint8_t>& b, uint8_t otype, uint8_t mode, std::vector<uint8_t>& out) {
    if (otype == 0 || mode == 0) {
        out.insert(out.end(), b.begin(), b.end());
        return;
    }
    if (otype == 2) {
        // LATIN_FULL: 0:" w", 1:" W", 2:"w", 3:"W", 4:" WW", 5:"WW"
        bool keep_sp = (mode == 0 || mode == 1 || mode == 4);
        bool title   = (mode == 1 || mode == 3);
        bool upper   = (mode == 4 || mode == 5);
        if (keep_sp) out.push_back(' ');
        for (size_t k = 1; k < b.size(); ++k) {
            uint8_t c = b[k];
            if (is_ascii_lo(c) && (upper || (title && k == 1))) out.push_back((uint8_t)(c - 32));
            else out.push_back(c);
        }
        return;
    }
    if (otype == 3) {
        // SUBWORD_CASE: 0:"w", 1:"W", 2:"WW"
        bool title = (mode == 1);
        bool upper = (mode == 2);
        for (size_t k = 0; k < b.size(); ++k) {
            uint8_t c = b[k];
            if (is_ascii_lo(c) && (upper || (title && k == 0))) out.push_back((uint8_t)(c - 32));
            else out.push_back(c);
        }
        return;
    }
    out.insert(out.end(), b.begin(), b.end());
}

struct Token { std::vector<uint8_t> bytes; uint8_t flags = 0; };

static std::vector<Token> load_brt(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "Cannot open " << path << "\n"; std::exit(1); }
    char magic[8]; f.read(magic, 8);
    if (std::memcmp(magic, "BRTOKN01", 8) != 0) { std::cerr << "Bad BRTOKN01: " << path << "\n"; std::exit(1); }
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

static void save_brt(const std::string& path, const std::vector<Token>& toks) {
    std::ofstream f(path, std::ios::binary);
    f.write("BRTOKN01", 8);
    uint32_t n = (uint32_t)toks.size(); f.write((char*)&n, 4);
    for (const auto& t : toks) {
        uint32_t len = (uint32_t)t.bytes.size();
        f.write((char*)&len, 4); f.write((char*)&t.flags, 1);
        if (len) f.write((char*)t.bytes.data(), len);
    }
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
            // Special tokens (256..319) are NOT inserted into the raw-byte Viterbi trie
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
                    for (int32_t e = nodes[cur].head; e >= 0; e = edges[e].next) {
                        if (edges[e].b == b) { nxt = edges[e].child; break; }
                    }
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

    float encode_viterbi(
        const uint8_t* data, size_t len, const std::vector<float>& cost,
        std::vector<uint32_t>& out, std::vector<float>& dp,
        std::vector<uint32_t>& prev_pos, std::vector<uint32_t>& prev_tok,
        int32_t forbid_id = -1
    ) const {
        out.clear(); if (len == 0) return 0.0f;
        if (dp.size() <= len) { dp.resize(len + 1); prev_pos.resize(len + 1); prev_tok.resize(len + 1); }
        std::fill(dp.begin(), dp.begin() + len + 1, 1e30f);
        dp[0] = 0.0f;
        for (size_t i = 0; i < len; ++i) {
            float base = dp[i]; if (base >= 1e29f) continue;
            int32_t cur = root_child[data[i]];
            size_t j = i;
            while (cur >= 0) {
                int32_t tid = nodes[cur].tok;
                if (tid >= 0 && tid != forbid_id) {
                    float nc = base + cost[tid];
                    if (nc < dp[j + 1]) { dp[j + 1] = nc; prev_pos[j + 1] = (uint32_t)i; prev_tok[j + 1] = (uint32_t)tid; }
                }
                j++; if (j >= len) break;
                uint8_t nb = data[j]; int32_t nxt = -1;
                for (int32_t e = nodes[cur].head; e >= 0; e = edges[e].next) {
                    if (edges[e].b == nb) { nxt = edges[e].child; break; }
                }
                cur = nxt;
            }
        }
        size_t pos = len;
        while (pos > 0) { out.push_back(prev_tok[pos]); pos = prev_pos[pos]; }
        std::reverse(out.begin(), out.end());
        return dp[len];
    }
};

struct Scratch {
    std::vector<uint8_t> canon;
    std::vector<uint32_t> sub_out, raw_out, pp, pt;
    std::vector<float> dp;
};

// Check if byte span [ws..we) is a pure ASCII alphabetic word (no digits/underscores attached!)
struct WordInfo {
    size_t start; // includes optional leading space
    size_t ws;    // start of letters
    size_t we;    // end of letters
    bool has_sp;
    bool all_lo;
    bool all_up;
    bool title;
};

static bool scan_clean_ascii_word(const uint8_t* data, size_t len, size_t i, WordInfo& w, bool boundary_pure) {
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
    // Boundary-pure v3.2: keep \LaTeX macros & accented Latin-ext words intact; split camelCase/PascalCase/snake_case cleanly!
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
    if (p < len && data[p] >= 128 && utf8_nonascii_class(data, len, p) == 1) return false; // Leave accented Latin-ext words whole!
    w = {i, ws, p, has_sp, all_lo, all_up, title};
    return true;
}

static void encode_raw_boundary_pure(
    const uint8_t* data, size_t a, size_t b, const FastTrie& trie, const std::vector<float>& cost,
    std::vector<uint32_t>& ids_out, std::vector<uint8_t>& modes_out, Scratch& sc
) {
    auto emit_span = [&](size_t s, size_t e) {
        if (e <= s) return;
        if (e - s == 1) { ids_out.push_back((uint32_t)data[s]); modes_out.push_back(0); return; }
        trie.encode_viterbi(data + s, e - s, cost, sc.raw_out, sc.dp, sc.pp, sc.pt);
        for (uint32_t sym : sc.raw_out) { ids_out.push_back(sym); modes_out.push_back(0); }
    };
    size_t p = a;
    while (p < b) {
        uint8_t c = data[p];
        // Leading single space attaches cleanly to the FOLLOWING structural atom (ZERO wasted standalone ' '!)
        bool has_sp = (c == ' ' && p + 1 < b && data[p + 1] != ' ' && data[p + 1] != '\t' && data[p + 1] != '\n' && data[p + 1] != '\r');
        size_t s = has_sp ? (p + 1) : p;
        uint8_t sc0 = data[s];

        // 1. Single digit 0..9 (or " 0".." 9") — strict single-digit arithmetic with ZERO wasted leading space!
        if (is_ascii_digit(sc0)) {
            emit_span(p, s + 1);
            p = s + 1; continue;
        }
        // 2. Intact LaTeX macro: \[A-Za-z]+ (or " \[A-Za-z]+")
        if (sc0 == '\\' && s + 1 < b && is_ascii_alpha(data[s + 1])) {
            size_t q = s + 2;
            while (q < b && is_ascii_alpha(data[q])) q++;
            emit_span(p, q);
            p = q; continue;
        }
        // 3. Clean leading-space lowercase prose clause: (" [a-z]+")+
        if (has_sp && is_ascii_lo(sc0)) {
            size_t q = p;
            int nw = 0;
            while (q < b && data[q] == ' ' && q + 1 < b && is_ascii_lo(data[q + 1]) && nw < 24) {
                size_t r = q + 1;
                while (r < b && is_ascii_lo(data[r])) r++;
                if (r < b && (is_ascii_up(data[r]) || is_ascii_digit(data[r]) || data[r] == '_' || (data[r] >= 128 && utf8_nonascii_class(data, b, r) == 1))) break;
                q = r; nw++;
            }
            if (q > p) {
                emit_span(p, q);
                p = q; continue;
            }
        }
        // 4. Case-pure alphabetic atom OR Latin-extended accented word (perché, città, Türkiye, Schrödinger)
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
            emit_span(p, q);
            p = q; continue;
        }
        // 5. Pure multi-space / tab indentation or trailing space ONLY when NOT a single space before a non-ws atom!
        if (!has_sp && (c == ' ' || c == '\t')) {
            size_t q = p + 1;
            while (q < b && data[q] == c) {
                if (c == ' ' && q + 1 < b && data[q + 1] != ' ' && data[q + 1] != '\t' && data[q + 1] != '\n' && data[q + 1] != '\r') break;
                q++;
            }
            emit_span(p, q);
            p = q; continue;
        }
        // 6. Pure newline + following indentation run (\r?\n + [ \t]*, stopping before single space of next atom!)
        if (c == '\n' || c == '\r') {
            size_t q = p + 1;
            while (q < b && (data[q] == '\n' || data[q] == '\r')) q++;
            // Attach pure indentation immediately after 1 or 2 newlines (e.g. "\n   ", "\n       ", "\n\t")
            if (q - p <= 2 && q < b && (data[q] == ' ' || data[q] == '\t')) {
                uint8_t ic = data[q];
                size_t max_ind = (q - p == 1) ? 16 : 8;
                size_t r = q;
                while (r < b && data[r] == ic && (r - q) < max_ind) {
                    if (ic == ' ' && r + 1 < b && data[r + 1] != ' ' && data[r + 1] != '\t' && data[r + 1] != '\n' && data[r + 1] != '\r') break;
                    r++;
                }
                if (r > q) q = r;
            }
            emit_span(p, q);
            p = q; continue;
        }
        // 7. Clean English apostrophe contraction ('s, 't, 're, 've, 'll, 'd, 'm)
        if (!has_sp && c == '\'' && p + 1 < b && is_ascii_lo(data[p + 1])) {
            size_t q = p + 2;
            if (q < b && is_ascii_lo(data[q]) && ((data[p + 1] == 'r' && data[q] == 'e') || (data[p + 1] == 'v' && data[q] == 'e') || (data[p + 1] == 'l' && data[q] == 'l'))) q++;
            if (q == p + 3 || data[p + 1] == 's' || data[p + 1] == 't' || data[p + 1] == 'd' || data[p + 1] == 'm') {
                if (q >= b || !is_ascii_alpha(data[q])) {
                    emit_span(p, q);
                    p = q; continue;
                }
            }
        }
        // 8. Script-aware UTF-8 (Arabic/Persian word, CJK run, or atomic 1-codepoint symbol/punct!)
        if (sc0 >= 128) {
            int cls = utf8_nonascii_class(data, b, s);
            if (cls == 2) {
                size_t q = s;
                while (q < b && data[q] >= 128 && utf8_nonascii_class(data, b, q) == 2 && (q - s) < 48) {
                    q = std::min(b, q + utf8_cp_len(data[q]));
                }
                emit_span(p, q);
                p = q; continue;
            } else if (cls == 3) {
                size_t q = s; int nc = 0;
                while (q < b && data[q] >= 128 && utf8_nonascii_class(data, b, q) == 3 && nc < 32) {
                    q = std::min(b, q + utf8_cp_len(data[q]));
                    nc++;
                }
                emit_span(p, q);
                p = q; continue;
            }
            size_t q = std::min(b, s + utf8_cp_len(sc0));
            emit_span(p, q);
            p = q; continue;
        }
        // 9. Pure ASCII punctuation/operator run (with optional leading space, excluding backslash before alpha)
        size_t q = s + 1;
        while (q < b) {
            uint8_t nc = data[q];
            if (nc >= 128 || is_ascii_alpha(nc) || is_ascii_digit(nc) || nc == ' ' || nc == '\t' || nc == '\n' || nc == '\r') break;
            if (nc == '_' && !(q + 1 < b && (data[q + 1] == '{' || data[q + 1] == '_')) && !(q > s && data[q - 1] == '_')) break;
            if (nc == '\\' && q + 1 < b && is_ascii_alpha(data[q + 1])) break;
            q++;
        }
        emit_span(p, q);
        p = q;
    }
}

static void encode_sci_factorized(
    const uint8_t* data, size_t len, const FastTrie& trie, const std::vector<float>& cost,
    const std::vector<uint8_t>& otypes, const std::vector<Token>& toks,
    std::vector<uint32_t>& ids_out, std::vector<uint8_t>& modes_out, Scratch& sc,
    bool boundary_pure
) {
    ids_out.clear(); modes_out.clear();
    size_t raw_start = 0;

    auto flush_raw = [&](size_t raw_end) {
        if (raw_end > raw_start) {
            if (boundary_pure) {
                encode_raw_boundary_pure(data, raw_start, raw_end, trie, cost, ids_out, modes_out, sc);
            } else {
                trie.encode_viterbi(data + raw_start, raw_end - raw_start, cost, sc.raw_out, sc.dp, sc.pp, sc.pt);
                for (uint32_t sym : sc.raw_out) { ids_out.push_back(sym); modes_out.push_back(0); }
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
                sc.canon.clear();
                sc.canon.push_back(' ');
                for (size_t k = w0.ws; k < w0.we; ++k) {
                    uint8_t ch = data[k];
                    sc.canon.push_back(is_ascii_up(ch) ? (uint8_t)(ch + 32) : ch);
                }
                int n_words = 1;
                while (run_end < len && n_words < 16 && sc.canon.size() < 120) {
                    if (data[run_end] != ' ') break;
                    WordInfo wn;
                    if (!scan_clean_ascii_word(data, len, run_end, wn, boundary_pure) || !wn.has_sp) break;
                    bool ok_next = is_caps_run ? wn.all_up : wn.all_lo;
                    if (!ok_next) break;
                    // In boundary_pure, don't chain into a lowercase prefix of a camelCase/snake_case identifier!
                    if (boundary_pure && wn.we < len && (is_ascii_alpha(data[wn.we]) || is_ascii_digit(data[wn.we]) || data[wn.we] == '_')) break;
                    sc.canon.push_back(' ');
                    for (size_t k = wn.ws; k < wn.we; ++k) {
                        uint8_t ch = data[k];
                        sc.canon.push_back(is_ascii_up(ch) ? (uint8_t)(ch + 32) : ch);
                    }
                    run_end = wn.we;
                    n_words++;
                }

                // Only apply Option-B factorization if it has >=2 letters or multi-word
                if (sc.canon.size() >= 3) {
                    uint8_t wm = 0;
                    if (is_caps_run) wm = w0.has_sp ? 4 : 5;
                    else if (w0.title) wm = w0.has_sp ? 1 : 3;
                    else wm = w0.has_sp ? 0 : 2;

                    trie.encode_viterbi(sc.canon.data(), sc.canon.size(), cost, sc.sub_out, sc.dp, sc.pp, sc.pt);
                    // Verify EVERY piece in sc.sub_out can be encoded bijectively with exact reconstruction!
                    bool ok = !sc.sub_out.empty() && (otypes[sc.sub_out[0]] == 2);
                    if (ok) {
                        for (size_t j = 1; j < sc.sub_out.size(); ++j) {
                            uint8_t ot = otypes[sc.sub_out[j]];
                            if (is_caps_run) {
                                // Every piece in an ALLCAPS run must support UPPER mode (2->mode4, 3->mode2)!
                                if (ot != 2 && ot != 3) { ok = false; break; }
                            } else {
                                // Lowercase tail pieces just emit mode 0 (their exact canonical lowercase bytes!)
                                // Any token works in mode 0!
                            }
                        }
                    }
                    if (ok) {
                        flush_raw(i);
                        ids_out.push_back(sc.sub_out[0]);
                        modes_out.push_back(wm);
                        for (size_t j = 1; j < sc.sub_out.size(); ++j) {
                            uint32_t sym = sc.sub_out[j];
                            ids_out.push_back(sym);
                            if (is_caps_run) {
                                modes_out.push_back((otypes[sym] == 2) ? 4 : 2);
                            } else {
                                modes_out.push_back(0);
                            }
                        }
                        raw_start = run_end;
                        i = run_end;
                        continue;
                    }
                }
            }
            i = w0.we;
            continue;
        }
        i++;
    }
    flush_raw(len);
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: build_sci_orthofactor <out_dir> <win_dir> <target_V> [--boundary-pure] [--domains d0,d1,...]\n";
        return 1;
    }
    auto t0 = std::chrono::steady_clock::now();
    std::string dir = argv[1];
    std::string win_dir = argv[2];
    uint32_t target_V = (uint32_t)std::stoul(argv[3]);
    bool boundary_pure = false;
    std::vector<std::string> dom_names = {"math", "arxiv", "code", "reasoning", "english"};
    for (int ai = 4; ai < argc; ++ai) {
        std::string arg = argv[ai];
        if (arg == "--boundary-pure") boundary_pure = true;
        else if (arg == "--domains" && ai + 1 < argc) dom_names = split_csv(argv[++ai]);
    }
    std::cout << "[CONFIG] dir=" << dir << " target_V=" << target_V << " boundary_pure=" << (boundary_pure ? "ON" : "OFF")
              << " domains=" << dom_names.size() << "\n" << std::flush;

    // Load raw bre-pair candidates, inject 0..255 bytes + 256..319 special tokens, strip newlines & multi-digit numbers!
    auto raw_cands = load_brt(dir + "/candidates.brt");
    std::vector<Token> toks;
    toks.reserve(raw_cands.size() + N_SPECIAL);
    std::unordered_set<std::string> seen;
    seen.reserve(raw_cands.size() * 2);

    for (uint32_t b = 0; b < 256; ++b) {
        Token t; t.bytes = {(uint8_t)b}; t.flags = 0;
        seen.insert(std::string(1, (char)b));
        toks.push_back(std::move(t));
    }
    for (const auto& sp : get_special_tokens()) {
        Token t; t.bytes.assign(sp.begin(), sp.end()); t.flags = 1;
        seen.insert(sp);
        toks.push_back(std::move(t));
    }
    std::vector<std::string> clean_delims = boundary_pure
        ? std::vector<std::string>{
            "\n\n", "\r\n", "\r\n\r\n", "\t\t", "\t\t\t", "\t\t\t\t",
            "\n\t", "\n\t\t", "\n\t\t\t", "\n\t\t\t\t",
            " 0", " 1", " 2", " 3", " 4", " 5", " 6", " 7", " 8", " 9",
            " A", " B", " C", " D", " E", " F", " G", " H", " I", " J", " K", " L", " M",
            " N", " O", " P", " Q", " R", " S", " T", " U", " V", " W", " X", " Y", " Z",
            " a", " b", " c", " d", " e", " f", " g", " h", " i", " j", " k", " l", " m",
            " n", " o", " p", " q", " r", " s", " t", " u", " v", " w", " x", " y", " z",
            "'s", "'t", "'re", "'ve", "'ll", "'d", "'m",
            " (", " [", " {", " $", " =", " +", " -", " *", " /", " <", " >", " |", " &", " \"", " '", " `", " #", " :", " ;", " !", " ?", " ~", " ^", " %", " @", " \\", " _", " )", " ]", " }",
            " ==", " !=", " <=", " >=", " ->", " =>", " $(", " $[", " $$", " +=", " -=", " *=", " /=", " <<", " >>", " &&", " ||", " ::", " ://", " //", " /*", " **", " ..", " ...", " --", " ---", " ===", " !==", " __", " \"\"", " ''", " ``", " ```",
            "^{", "_{", "\\{", "\\}", "\\\\", "$$", "${", "}$", " ${", "\\(", "\\)", "\\[", "\\]", "##", "###", "####",
            "==", "!=", "<=", ">=", "->", "=>", "::", "://", "+=", "-=", "*=", "/=", "**", "//", "/*", "*/", "&&", "||", "<<", ">>", "__", "..", "...", "```", "\"\"\"", "'''",
            "--", "---", "----", "--------", "++", "===", "!==", "====", "========", "***", "~~~", "??", "!!"
        }
        : std::vector<std::string>{
            "\n\n", "\r\n", "\r\n\r\n", "\n  ", "\n    ", "\n      ", "\n        ", "\n\t", "\t\t",
            "  ", "    ", "      ", "        ",
            ", ", ". ", ": ", "; ", "? ", "! ", " (", " [", " {", " $", " =", " +", " -", " *", " /",
            "^{", "_{", "):", ":\n", ",\n", ";\n", "{\n", "}\n", "(\n", ")\n", "]\n", ".\n",
            "\\{", "\\}", "\\\\", "$$", "==", "!=", "<=", ">=", "->", "=>", "::", "+=", "-=", "*=", "**", "//", "/*", "*/", "&&", "||"
        };
    if (boundary_pure) {
        // Explicit atomic even + odd indentation runs (\n + 1..16 spaces, \n\n + 1..8 spaces, 2..16 spaces)!
        for (int nsp = 1; nsp <= 16; ++nsp) clean_delims.push_back("\n" + std::string(nsp, ' '));
        for (int nsp = 1; nsp <= 8; ++nsp)  clean_delims.push_back("\n\n" + std::string(nsp, ' '));
        for (int nsp = 2; nsp <= 16; ++nsp) clean_delims.push_back(std::string(nsp, ' '));
    }
    for (const auto& ds : clean_delims) {
        if (seen.insert(ds).second) {
            Token t; t.bytes.assign(ds.begin(), ds.end()); t.flags = 0;
            toks.push_back(std::move(t));
        }
    }
    const uint32_t em_protect_end = boundary_pure ? (uint32_t)toks.size() : PROTECTED_V;
    for (const auto& rc : raw_cands) {
        // Strip any \n or \r accidentally kept by brepair line mode
        std::vector<uint8_t> b;
        b.reserve(rc.bytes.size());
        for (uint8_t c : rc.bytes) if (c != '\n' && c != '\r' && c != '\0') b.push_back(c);
        if (b.size() < 2 || b.size() > 32) continue;
        // Convert trailing-space pure-lowercase English phrases ("of the ", " the cost ") into clean leading-space canonical form (" of the", " the cost")!
        bool all_sp_tok = std::all_of(b.begin(), b.end(), [](uint8_t c){ return c == ' '; });
        if (!all_sp_tok && b.back() == ' ') {
            bool pure_lo_sp = true;
            for (uint8_t c : b) if (!(is_ascii_lo(c) || c == ' ')) { pure_lo_sp = false; break; }
            if (pure_lo_sp) {
                while (!b.empty() && b.back() == ' ') b.pop_back();
                if (!b.empty() && b[0] != ' ') b.insert(b.begin(), ' ');
                if (b.size() < 2 || b.size() > 32) continue;
            }
        }
        // Strict single-digit rule: forbid multi-digit or digit-glued tokens ("12", " 2024", "3.14"),
        // while allowing clean leading-space single digits (" 0".." 9") in boundary-pure mode!
        bool is_sp_single_dig = (boundary_pure && b.size() == 2 && b[0] == ' ' && is_ascii_digit(b[1]));
        if (!is_sp_single_dig) {
            bool all_dig_sp = true;
            for (uint8_t c : b) if (!(is_ascii_digit(c) || c == ' ')) all_dig_sp = false;
            if (all_dig_sp && std::any_of(b.begin(), b.end(), is_ascii_digit)) continue;
            if (is_ascii_digit(b[0]) || (b[0] == ' ' && b.size() > 1 && is_ascii_digit(b[1]))) continue;
        }
        // Cap internal spaces to <= 3 (max 3-word English/STEM superword!)
        int n_sp = 0;
        for (size_t k = 1; k < b.size(); ++k) if (b[k] == ' ') n_sp++;
        if (n_sp > 3) {
            bool all_sp = std::all_of(b.begin(), b.end(), [](uint8_t c){ return c == ' '; });
            if (!all_sp) continue; // allow pure indentation runs ("    ", "        ")!
        }
        std::string key((const char*)b.data(), b.size());
        if (seen.insert(key).second) {
            Token t; t.bytes = std::move(b); t.flags = 0;
            toks.push_back(std::move(t));
        }
    }

    std::cout << "[SCI-ORTHO-EM] Clean candidates=" << toks.size() << " (incl 256 bytes + 64 specials) -> pruning to V=" << target_V << "\n" << std::flush;

    auto tr_lens = load_vec<uint32_t>(win_dir + "/train_lengths.u32");
    auto tr_langs = load_vec<uint8_t>(win_dir + "/train_langs.u8");
    auto tr_docs = group_windows_to_docs(tr_lens, tr_langs);
    auto tr_raw = load_vec<uint8_t>(win_dir + "/train_windows.bin");

    // Balanced N-domain 200 MB EM panel (equal bytes per domain/language!)
    const size_t n_dom = std::max<size_t>(1, dom_names.size());
    std::vector<uint32_t> panel_docs;
    std::vector<uint64_t> lb(n_dom, 0);
    const uint64_t CAP = (200ULL * 1024ULL * 1024ULL) / (uint64_t)n_dom;
    for (size_t stride = 0; stride < 7; ++stride)
        for (size_t di = stride; di < tr_docs.size(); di += 7) {
            uint8_t lg = tr_docs[di].lang;
            if (lg < n_dom && lb[lg] < CAP) { panel_docs.push_back((uint32_t)di); lb[lg] += tr_docs[di].byte_len; }
        }
    uint64_t panel_raw_tot = 0; for (size_t k = 0; k < n_dom; ++k) panel_raw_tot += lb[k];

    std::vector<float> cost(toks.size(), 15.0f);
    for (size_t v = 0; v < 256; ++v) cost[v] = 16.5f;
    for (size_t v = 256; v < PROTECTED_V; ++v) cost[v] = 20.0f;
    for (size_t v = PROTECTED_V; v < toks.size(); ++v) cost[v] = 13.0f;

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
        for (size_t v = 0; v < V; ++v) otypes[v] = classify_sci_ortho((uint32_t)v, toks[v].bytes);

        std::vector<std::vector<uint64_t>> t_cnt(n_threads, std::vector<uint64_t>(V, 0));
        uint64_t tot_toks = 0;
        #pragma omp parallel reduction(+:tot_toks)
        {
            int tid = omp_get_thread_num(); auto& lc = t_cnt[tid];
            Scratch sc; std::vector<uint32_t> ids; std::vector<uint8_t> modes;
            #pragma omp for schedule(dynamic, 64)
            for (int64_t pi = 0; pi < (int64_t)panel_docs.size(); ++pi) {
                const auto& d = tr_docs[panel_docs[pi]];
                encode_sci_factorized(tr_raw.data() + d.byte_off, d.byte_len, trie, cost, otypes, toks, ids, modes, sc, boundary_pure);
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
            std::vector<std::pair<double, uint32_t>> scored(V - em_protect_end);
            #pragma omp parallel
            {
                std::vector<uint32_t> out, pp, pt; std::vector<float> dp;
                #pragma omp for schedule(dynamic, 256)
                for (int64_t v = em_protect_end; v < (int64_t)V; ++v) {
                    if (cnt[v] == 0) scored[v - em_protect_end] = {-1.0, (uint32_t)v};
                    else {
                        float alt = trie.encode_viterbi(toks[v].bytes.data(), toks[v].bytes.size(), cost, out, dp, pp, pt, (int32_t)v);
                        scored[v - em_protect_end] = {(double)cnt[v] * std::max(0.0, (double)alt - (double)cost[v]), (uint32_t)v};
                    }
                }
            }
            std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            std::vector<Token> nt; std::vector<float> nc; nt.reserve(next_V); nc.reserve(next_V);
            for (uint32_t v = 0; v < em_protect_end; ++v) { nt.push_back(toks[v]); nc.push_back(cost[v]); }
            for (uint32_t k = 0; k < next_V - em_protect_end; ++k) {
                uint32_t ov = scored[k].second; nt.push_back(std::move(toks[ov])); nc.push_back(cost[ov]);
            }
            toks = std::move(nt); cost = std::move(nc);
        }
    }

    size_t V = toks.size();
    trie.build(toks);
    std::vector<uint8_t> otypes(V);
    uint32_t ot_cnt[4] = {};
    for (size_t v = 0; v < V; ++v) { otypes[v] = classify_sci_ortho((uint32_t)v, toks[v].bytes); ot_cnt[otypes[v]]++; }
    save_brt(dir + "/vocab.brt", toks);
    save_vec(dir + "/unigram_cost.f32", cost);
    save_vec(dir + "/tok_ortho_type.u8", otypes);
    std::cout << "[OTYPES] FIXED=" << ot_cnt[0] << " LATIN_FULL=" << ot_cnt[2] << " SUBWORD_CASE=" << ot_cnt[3] << "\n" << std::flush;

    // 1. Exact 100.000% Lossless Dev Encoding & Byte-for-Byte Verification!
    uint64_t dev_tot_bytes = 0;
    {
        auto dev_raw = load_vec<uint8_t>(win_dir + "/dev_windows.bin");
        auto dev_lens = load_vec<uint32_t>(win_dir + "/dev_lengths.u32");
        auto dev_langs = load_vec<uint8_t>(win_dir + "/dev_langs.u8");
        auto dev_docs = group_windows_to_docs(dev_lens, dev_langs);
        dev_tot_bytes = dev_raw.size();

        std::vector<uint32_t> dev_ids; std::vector<uint8_t> dev_modes, dev_sb, dev_dlang;
        std::vector<uint64_t> dev_doffs = {0};
        Scratch sc; std::vector<uint32_t> ids; std::vector<uint8_t> modes, dec;
        std::vector<uint64_t> l_toks(n_dom, 0), l_bytes(n_dom, 0);
        uint64_t mode_hist[6] = {};
        for (size_t di = 0; di < dev_docs.size(); ++di) {
            const auto& d = dev_docs[di];
            encode_sci_factorized(dev_raw.data() + d.byte_off, d.byte_len, trie, cost, otypes, toks, ids, modes, sc, boundary_pure);
            dec.clear();
            for (size_t k = 0; k < ids.size(); ++k) {
                decode_sci_mode(toks[ids[k]].bytes, otypes[ids[k]], modes[k], dec);
                mode_hist[modes[k]]++;
            }
            if (dec.size() != d.byte_len || std::memcmp(dec.data(), dev_raw.data() + d.byte_off, d.byte_len) != 0) {
                std::cerr << "FATAL LOSSLESS MISMATCH on dev doc " << di << " (dec=" << dec.size() << " vs raw=" << d.byte_len << ")\n";
                return 2;
            }
            size_t L = ids.size();
            uint32_t q = (uint32_t)(d.byte_len / L), r = (uint32_t)(d.byte_len % L);
            for (size_t k = 0; k < L; ++k) {
                dev_ids.push_back(ids[k]);
                dev_modes.push_back(modes[k]);
                dev_sb.push_back((uint8_t)(q + (k < r ? 1 : 0)));
            }
            dev_doffs.push_back(dev_ids.size());
            dev_dlang.push_back(d.lang);
            if (d.lang < n_dom) { l_toks[d.lang] += L; l_bytes[d.lang] += d.byte_len; }
        }
        save_vec(dir + "/dev_sym_id.u32", dev_ids);
        save_vec(dir + "/dev_sym_mode.u8", dev_modes);
        save_vec(dir + "/dev_sym_bytes.u8", dev_sb);
        save_vec(dir + "/dev_doc_sym_offs.u64", dev_doffs);
        save_vec(dir + "/dev_doc_lang.u8", dev_dlang);
        std::cout << "[DEV-SCI-100%-EXACT] " << dev_tot_bytes << " raw bytes exact match! toks=" << dev_ids.size()
                  << " raw_B/tok=" << ((double)dev_tot_bytes / (double)dev_ids.size()) << "\n";
        for (size_t k = 0; k < n_dom; ++k)
            if (l_toks[k] > 0) std::cout << "  " << dom_names[k] << ": raw_B/tok=" << ((double)l_bytes[k] / (double)l_toks[k]) << "\n";
        std::cout << "  dev_modes: m0=" << mode_hist[0] << " m1(Title)=" << mode_hist[1] << " m2(NoSp)=" << mode_hist[2]
                  << " m3(NoSpTitle)=" << mode_hist[3] << " m4(ALLCAPS)=" << mode_hist[4] << " m5(NoSpCAPS)=" << mode_hist[5] << "\n" << std::flush;
    }

    // 2. Encode Full 3.00 GB Train Corpus (parallel across OpenMP threads!)
    size_t n_docs = tr_docs.size();
    std::vector<std::vector<uint32_t>> doc_toks(n_docs);
    std::vector<std::vector<uint8_t>> doc_modes(n_docs);
    std::vector<std::vector<uint64_t>> t_freq(n_threads, std::vector<uint64_t>(V, 0));
    std::vector<std::vector<uint64_t>> t_mode(n_threads, std::vector<uint64_t>(V * 6, 0));
    uint64_t tr_raw_bytes = 0;
    for (const auto& d : tr_docs) tr_raw_bytes += d.byte_len;

    #pragma omp parallel
    {
        int tid = omp_get_thread_num(); auto& lf = t_freq[tid]; auto& lm = t_mode[tid];
        Scratch sc; std::vector<uint32_t> ids; std::vector<uint8_t> modes;
        #pragma omp for schedule(dynamic, 128)
        for (int64_t di = 0; di < (int64_t)n_docs; ++di) {
            const auto& d = tr_docs[di];
            encode_sci_factorized(tr_raw.data() + d.byte_off, d.byte_len, trie, cost, otypes, toks, ids, modes, sc, boundary_pure);
            for (size_t k = 0; k < ids.size(); ++k) {
                uint32_t v = ids[k]; uint8_t md = modes[k];
                lf[v]++; lm[(size_t)v * 6 + md]++;
            }
            doc_toks[di] = ids; doc_modes[di] = modes;
        }
    }

    std::vector<uint64_t> tr_freq(V, 0), mode_cnt(V * 6, 0);
    for (int t = 0; t < n_threads; ++t) {
        for (size_t v = 0; v < V; ++v) tr_freq[v] += t_freq[t][v];
        for (size_t k = 0; k < V * 6; ++k) mode_cnt[k] += t_mode[t][k];
    }
    uint64_t tot_tr = 0; for (size_t di = 0; di < n_docs; ++di) tot_tr += doc_toks[di].size();
    std::vector<uint32_t> all_toks; all_toks.reserve(tot_tr);
    std::vector<uint8_t> all_modes; all_modes.reserve(tot_tr);
    std::vector<uint64_t> tr_doffs(n_docs + 1, 0);
    std::vector<uint8_t> tr_doc_lang(n_docs);
    for (size_t di = 0; di < n_docs; ++di) {
        all_toks.insert(all_toks.end(), doc_toks[di].begin(), doc_toks[di].end());
        all_modes.insert(all_modes.end(), doc_modes[di].begin(), doc_modes[di].end());
        tr_doffs[di + 1] = all_toks.size();
        tr_doc_lang[di] = tr_docs[di].lang;
        std::vector<uint32_t>().swap(doc_toks[di]); std::vector<uint8_t>().swap(doc_modes[di]);
    }
    save_vec(dir + "/train3gb_toks.u32", all_toks);
    save_vec(dir + "/train3gb_mode.u8", all_modes);
    save_vec(dir + "/train3gb_doc_offs.u64", tr_doffs);
    save_vec(dir + "/train3gb_doc_lang.u8", tr_doc_lang);
    save_vec(dir + "/train3gb_freq.u64", tr_freq);

    std::vector<float> mode_lp(V * 6, -30.0f);
    static const int valid_m[4] = {1, 2, 6, 3};
    for (size_t v = 0; v < V; ++v) {
        int nm = valid_m[otypes[v]];
        double tot = 0.0;
        for (int m = 0; m < nm; ++m) tot += (double)mode_cnt[v * 6 + m] + 0.5;
        for (int m = 0; m < nm; ++m) mode_lp[v * 6 + m] = (float)std::log(((double)mode_cnt[v * 6 + m] + 0.5) / tot);
    }
    save_vec(dir + "/tok_mode_logprior.f32", mode_lp);

    // Exact dev O0 audit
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
        std::cout << "[DEV-EXACT-O0] TOTAL=" << std::setprecision(5) << ((stem_bits + mode_bits) / (double)dev_tot_bytes)
                  << " bpb = stem(" << (stem_bits / (double)dev_tot_bytes) << ") + mode_prior(" << (mode_bits / (double)dev_tot_bytes) << ")\n" << std::flush;
    }

    uint32_t zero_tr = 0; for (size_t v = PROTECTED_V; v < V; ++v) if (tr_freq[v] == 0) zero_tr++;
    std::cout << "[TRAIN-3GB-DONE] bytes=" << tr_raw_bytes << " toks=" << tot_tr
              << " raw_B/tok=" << ((double)tr_raw_bytes / (double)tot_tr)
              << " zero_learned_in_3gb=" << zero_tr << " elapsed="
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s\n" << std::flush;
    return 0;
}
