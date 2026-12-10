// Ultra-fast OpenMP C++20 15+ GB Stratified 5-Domain STEM Candidate & High-PMI 2/3/4-Word Compound Discoverer.
// Scans >= 15 GB (e.g. 3.0 GB x 5 domains: math, arxiv, code, reasoning, english) with exact cross-domain bitmask
// and chunk-support gating so locally odd boilerplate ('output pipe', 'user submission', 'single integer') is rejected
// while genuine cross-domain 2-, 3-, and 4-word semantic entities ('neural network', 'fourier transform',
// 'partial differential equation', 'law of large numbers', 'white house', 'new york') are cleanly discovered!
//
// Compile (Windows MSVC): cl /O2 /EHsc /std:c++20 /openmp discover_sci_candidates_15gb.cpp /Fe:discover_sci_candidates_15gb.exe
// Compile (Linux g++):    g++ -O3 -std=c++20 -fopenmp -pthread discover_sci_candidates_15gb.cpp -o discover_sci_candidates_15gb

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
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <omp.h>

static constexpr uint32_t N_SPECIAL = 64;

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
    while (sp.size() < N_SPECIAL) sp.push_back("<|reserved_" + std::to_string(sp.size()) + "|>");
    return sp;
}

static inline bool is_up(uint8_t c) { return c >= 'A' && c <= 'Z'; }
static inline bool is_lo(uint8_t c) { return c >= 'a' && c <= 'z'; }
static inline bool is_alpha(uint8_t c) { return is_up(c) || is_lo(c); }
static inline bool is_digit(uint8_t c) { return c >= '0' && c <= '9'; }
static inline uint8_t to_lo(uint8_t c) { return is_up(c) ? (uint8_t)(c + 32) : c; }

static inline size_t utf8_cp_len(uint8_t b) {
    if (b < 0x80) return 1;
    if ((b & 0xE0) == 0xC0) return 2;
    if ((b & 0xF0) == 0xE0) return 3;
    if ((b & 0xF8) == 0xF0) return 4;
    return 1;
}
// Universal UTF-8 script classes for non-ASCII lead bytes:
//   1 = Latin-ext (0xC3..0xC9: Italian/Turkish/French/German accented letters)
//   2 = Arabic/Persian/Greek/Cyrillic (0xCC..0xDF + Persian ZWNJ E2 80 8C)
//   3 = CJK Unified Ideographs (0xE4..0xE9)
//   0 = Symbols / Punctuation / Emoji (atomic 1-codepoint symbol)
static inline int utf8_nonascii_class(const uint8_t* data, size_t len, size_t pos) {
    uint8_t b0 = data[pos];
    if (b0 >= 0xC3 && b0 <= 0xC9) return 1;
    if (b0 >= 0xCC && b0 <= 0xDF) return 2;
    if (b0 == 0xE2 && pos + 2 < len && data[pos + 1] == 0x80 && data[pos + 2] == 0x8C) return 2;
    if (b0 >= 0xE4 && b0 <= 0xE9) return 3;
    return 0;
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

static inline int popcount8(uint8_t x) {
    int c = 0; while (x) { c += (x & 1); x >>= 1; } return c;
}

struct Stat {
    uint64_t cnt = 0;
    uint32_t chunks = 0;
    uint8_t dom_mask = 0;
};

static const std::unordered_set<std::string>& get_stopwords() {
    static const std::unordered_set<std::string> sw = {
        "the","a","an","of","in","to","for","with","on","at","by","from","as","into","onto","upon",
        "over","under","through","between","among","within","without","during","before","after",
        "above","below","about","across","against","around","toward","towards","via","per","near",
        "is","are","was","were","be","been","being","am","have","has","had","having","do","does","did",
        "can","could","will","would","shall","should","may","might","must",
        "and","or","but","nor","not","no","if","then","else","when","where","while","since","because",
        "although","though","unless","until","than","that","this","these","those","which","who","whom",
        "whose","what","we","you","they","it","he","she","i","me","us","them","him","my","our","your",
        "their","its","his","her","all","any","each","every","some","both","either","neither","other",
        "another","such","only","also","very","more","most","less","least","much","many","few","so",
        "too","just","now","here","there","how","why","let","get","set","use","used","using","make",
        "made","find","given","hence","thus","therefore","however","moreover","furthermore","otherwise",
        "one","two","three","four","five","six","seven","eight","nine","ten","first","second","third",
        "next","last","same","different","following","consider","suppose","assume","note","since","still",
        "even","well","already","yet","again","always","never","often","sometimes","usually","either",
        "whether","however","instead","indeed","namely","actually","simply","clearly","obviously",
        "final","single","correct","wrong","extra","check","print","read","write","return","true","false",
        "none","null","void","int","str","var","val","def","end","begin","start","stop","step","case",
        "line","lines","output","input","answer","problem","statement","solution","example","examples",
        "test","tests","code","program","user","file","string","number","numbers","integer","integers"
    };
    return sw;
}

// Small closed set of internal linkers permitted strictly INSIDE 3- and 4-word compounds
// (e.g. "moment of inertia", "law of large numbers", "fundamental theorem of calculus", "proof by induction")
static const std::unordered_set<std::string>& get_mid_linkers() {
    static const std::unordered_set<std::string> lk = {"of", "and", "in", "by", "to", "for", "on", "the", "a"};
    return lk;
}

static bool is_valid_op(const std::string& s) {
    if (s.size() < 2 || s.size() > 9) return false;
    size_t p = (s[0] == ' ') ? 1 : 0;
    std::string body = s.substr(p);
    if (body.empty()) return false;
    bool all_asc = true, all_utf = true;
    for (uint8_t c : body) {
        if (c >= 128) all_asc = false; else all_utf = false;
    }
    if (all_utf) return true; // Clean UTF-8 math/arrow/typography symbols (e.g. " →", " ≤", " ≥", " ≠", " —")
    if (!all_asc) return false;
    // Allow single-char leading-space ops (" (", " =", " +", " -", " $", etc.)
    if (body.size() == 1) return (s[0] == ' ');
    // Strict canonical multi-char programming/math operators ONLY (ZERO overlapping delimiter combos like "((", "))", "(-", "),")!
    static const std::unordered_set<std::string> CANON_OPS = {
        "==", "!=", "<=", ">=", "->", "=>", "::", "://", "+=", "-=", "*=", "/=",
        "**", "//", "/*", "*/", "&&", "||", "<<", ">>", "__", "..", "...",
        "^{", "_{", "\\{", "\\}", "\\\\", "$$", "${", "}$", "\\(", "\\)", "\\[", "\\]",
        "##", "###", "####", "```", "\"\"\"", "'''",
        "--", "---", "----", "--------", "++", "===", "!==", "====", "========",
        "***", "~~~", "<<<", ">>>", "??", "!!"
    };
    return CANON_OPS.count(body) > 0;
}

static void load_clean_brepair_subwords(const std::string& brt_path, std::unordered_set<std::string>& out) {
    std::ifstream f(brt_path, std::ios::binary);
    if (!f) return;
    char magic[8]; f.read(magic, 8);
    if (std::memcmp(magic, "BRTOKN01", 8) != 0) return;
    uint32_t n = 0; f.read((char*)&n, 4);
    size_t added = 0;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t len = 0; uint8_t fl = 0;
        f.read((char*)&len, 4); f.read((char*)&fl, 1);
        std::string s(len, '\0');
        if (len) f.read(s.data(), len);
        if (i < 320 || len < 2 || len > 18) continue;
        bool pure_lo = true;
        for (char ch : s) if (!is_lo((uint8_t)ch)) { pure_lo = false; break; }
        if (pure_lo) { out.insert(s); added++; }
    }
    std::cout << "[SEED-SUBWORDS] harvested " << added << " pure lowercase Bre-Pair subwords from " << brt_path << "\n" << std::flush;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: discover_sci_candidates_15gb <lang_root> <out_brt> [gb_per_dom=3.0] [seed_subword_brt=none] [--domains d0,d1,...] [--min-comp-ndom N]\n";
        return 1;
    }
    std::string lang_root = argv[1];
    std::string out_brt = argv[2];
    double gb_per_dom = (argc >= 4 && argv[3][0] != '-') ? std::atof(argv[3]) : 3.0;
    std::string seed_brt = (argc >= 5 && argv[4][0] != '-') ? argv[4] : "";
    std::vector<std::string> domains = {"math", "arxiv", "code", "reasoning", "english"};
    int min_comp_ndom = 2;
    for (int ai = 3; ai < argc; ++ai) {
        std::string arg = argv[ai];
        if (arg == "--domains" && ai + 1 < argc) domains = split_csv(argv[++ai]);
        else if (arg == "--min-comp-ndom" && ai + 1 < argc) min_comp_ndom = std::max(1, std::atoi(argv[++ai]));
    }

    auto t0 = std::chrono::steady_clock::now();
    int n_threads = omp_get_max_threads();
    const auto& STOP = get_stopwords();
    const auto& LINK = get_mid_linkers();

    std::cout << "[DISCOVER-15GB] threads=" << n_threads << " domains=" << domains.size()
              << " gb_per_dom=" << gb_per_dom << " total_GB=" << (gb_per_dom * (double)domains.size())
              << " min_comp_ndom=" << min_comp_ndom << "\n" << std::flush;

    std::unordered_map<std::string, Stat> atom_map;
    std::unordered_map<std::string, uint64_t> word_uni;
    std::unordered_map<std::string, Stat> comp2_map;
    std::unordered_map<std::string, Stat> comp3_map;
    std::unordered_map<std::string, Stat> comp4_map;
    atom_map.reserve(2000000);
    word_uni.reserve(1000000);
    comp2_map.reserve(3000000);
    comp3_map.reserve(2000000);
    comp4_map.reserve(1000000);

    const size_t BLOCK_BYTES = 64ULL * 1024ULL * 1024ULL; // 64 MB blocks
    std::vector<uint8_t> buf(BLOCK_BYTES);
    uint64_t tot_words = 0;

    for (size_t d_idx = 0; d_idx < domains.size(); ++d_idx) {
        std::string path = lang_root + "/" + domains[d_idx] + "/train/text.txt";
        std::ifstream fin(path, std::ios::binary);
        if (!fin) { std::cerr << "[WARN] Missing " << path << "\n"; continue; }
        uint64_t dom_cap = (uint64_t)(gb_per_dom * 1e9);
        uint64_t dom_read = 0;
        uint8_t dbit = (uint8_t)(1u << (d_idx & 7));
        auto td0 = std::chrono::steady_clock::now();

        while (fin && dom_read < dom_cap) {
            size_t want = (size_t)std::min<uint64_t>(BLOCK_BYTES, dom_cap - dom_read);
            fin.read((char*)buf.data(), (std::streamsize)want);
            size_t got = (size_t)fin.gcount();
            if (got == 0) break;
            dom_read += got;

            // Split block into n_threads newline-aligned chunks (each ~2 MB -> acts as independent chunk support!)
            int n_ch = n_threads * 2;
            std::vector<size_t> off(n_ch + 1, 0);
            off[n_ch] = got;
            for (int c = 1; c < n_ch; ++c) {
                size_t p = (got * (size_t)c) / (size_t)n_ch;
                while (p < got && buf[p] != '\n') p++;
                if (p < got) p++;
                off[c] = p;
            }

            std::vector<std::unordered_map<std::string, uint32_t>> t_atom(n_threads);
            std::vector<std::unordered_map<std::string, uint32_t>> t_uni(n_threads);
            std::vector<std::unordered_map<std::string, uint32_t>> t_c2(n_threads);
            std::vector<std::unordered_map<std::string, uint32_t>> t_c3(n_threads);
            std::vector<std::unordered_map<std::string, uint32_t>> t_c4(n_threads);
            uint64_t blk_words = 0;

            #pragma omp parallel reduction(+:blk_words)
            {
                int tid = omp_get_thread_num();
                auto& la = t_atom[tid]; auto& lu = t_uni[tid];
                auto& l2 = t_c2[tid]; auto& l3 = t_c3[tid]; auto& l4 = t_c4[tid];
                std::vector<std::string> clause;
                clause.reserve(32);

                #pragma omp for schedule(dynamic, 1)
                for (int ci = 0; ci < n_ch; ++ci) {
                    size_t p = off[ci], end = off[ci + 1];
                    clause.clear();
                    auto flush_clause = [&]() {
                        size_t nw = clause.size();
                        for (size_t i = 0; i < nw; ++i) {
                            const auto& w0 = clause[i];
                            if (w0.size() < 3 || STOP.count(w0)) continue;
                            // 2-word: w0 w1 (both non-stopword, len>=3)
                            if (i + 1 < nw) {
                                const auto& w1 = clause[i + 1];
                                if (w1.size() >= 3 && !STOP.count(w1) && w0.size() + w1.size() <= 28) {
                                    std::string k2; k2.reserve(w0.size() + w1.size() + 2);
                                    k2.push_back(' '); k2 += w0; k2.push_back(' '); k2 += w1;
                                    l2[k2]++;
                                }
                            }
                            // 3-word: w0 w1 w2 (w0,w2 non-stopword; w1 non-stopword OR mid linker)
                            if (i + 2 < nw) {
                                const auto& w1 = clause[i + 1];
                                const auto& w2 = clause[i + 2];
                                bool w1_ok = (w1.size() >= 3 && !STOP.count(w1)) || LINK.count(w1);
                                if (w1_ok && w2.size() >= 3 && !STOP.count(w2) && w0.size() + w1.size() + w2.size() <= 34) {
                                    std::string k3; k3.reserve(w0.size() + w1.size() + w2.size() + 3);
                                    k3.push_back(' '); k3 += w0; k3.push_back(' '); k3 += w1; k3.push_back(' '); k3 += w2;
                                    l3[k3]++;
                                }
                            }
                            // 4-word: w0 w1 w2 w3 (w0,w3 non-stopword; w1,w2 non-stopword OR mid linker, max 36 bytes)
                            if (i + 3 < nw) {
                                const auto& w1 = clause[i + 1];
                                const auto& w2 = clause[i + 2];
                                const auto& w3 = clause[i + 3];
                                bool w1_ok = (w1.size() >= 3 && !STOP.count(w1)) || LINK.count(w1);
                                bool w2_ok = (w2.size() >= 3 && !STOP.count(w2)) || LINK.count(w2);
                                if (w1_ok && w2_ok && w3.size() >= 3 && !STOP.count(w3) && w0.size() + w1.size() + w2.size() + w3.size() <= 36) {
                                    std::string k4; k4.reserve(w0.size() + w1.size() + w2.size() + w3.size() + 4);
                                    k4.push_back(' '); k4 += w0; k4.push_back(' '); k4 += w1; k4.push_back(' '); k4 += w2; k4.push_back(' '); k4 += w3;
                                    l4[k4]++;
                                }
                            }
                        }
                        clause.clear();
                    };

                    while (p < end) {
                        uint8_t c = buf[p];
                        bool has_sp = (c == ' ' && p + 1 < end && buf[p + 1] != ' ' && buf[p + 1] != '\t' && buf[p + 1] != '\n' && buf[p + 1] != '\r');
                        size_t s = has_sp ? (p + 1) : p;
                        uint8_t sc0 = buf[s];

                        // 1. Single digit
                        if (is_digit(sc0)) {
                            flush_clause();
                            p = s + 1; continue;
                        }
                        // 2. Intact LaTeX macro
                        if (sc0 == '\\' && s + 1 < end && is_alpha(buf[s + 1])) {
                            flush_clause();
                            size_t q = s + 2; while (q < end && is_alpha(buf[q])) q++;
                            if (q - p >= 2 && q - p <= 30) la[std::string((const char*)buf.data() + p, q - p)]++;
                            p = q; continue;
                        }
                        // 3. Case-pure ASCII word OR Latin-extended word (perché, città, Türkiye, Schrödinger)
                        if (is_alpha(sc0) || (sc0 >= 128 && utf8_nonascii_class(buf.data(), end, s) == 1)) {
                            // Check if word contains any Latin-ext non-ASCII letters (e.g. città, çok, Schrödinger)
                            bool has_lat_ext = (sc0 >= 128);
                            size_t q = s;
                            if (!has_lat_ext) {
                                q = s + 1;
                                if (is_lo(sc0)) {
                                    while (q < end && is_lo(buf[q])) q++;
                                } else if (q < end && is_lo(buf[q])) {
                                    while (q < end && is_lo(buf[q])) q++;
                                } else {
                                    while (q < end && is_up(buf[q])) q++;
                                    if ((q - s) >= 3 && q < end && is_lo(buf[q])) {
                                        bool is_plural_s = (buf[q] == 's' && (q + 1 >= end || !is_lo(buf[q + 1])));
                                        if (!is_plural_s) q--;
                                    }
                                }
                                if (q < end && buf[q] >= 128 && utf8_nonascii_class(buf.data(), end, q) == 1) has_lat_ext = true;
                            }
                            if (has_lat_ext) {
                                flush_clause();
                                q = s;
                                while (q < end) {
                                    if (is_alpha(buf[q])) { q++; continue; }
                                    if (buf[q] >= 128 && utf8_nonascii_class(buf.data(), end, q) == 1) {
                                        q = std::min(end, q + utf8_cp_len(buf[q])); continue;
                                    }
                                    break;
                                }
                                if (q - p >= 2 && q - p <= 28) {
                                    la[std::string((const char*)buf.data() + p, q - p)]++;
                                    if (has_sp && q - s >= 2) la[std::string((const char*)buf.data() + s, q - s)]++;
                                }
                                p = q; continue;
                            }
                            size_t wlen = q - s;
                            bool mid_ident = (q < end && (is_alpha(buf[q]) || is_digit(buf[q]) || buf[q] == '_'))
                                || (!has_sp && p > off[ci] && (is_alpha(buf[p - 1]) || is_digit(buf[p - 1]) || buf[p - 1] == '_'));
                            if (wlen >= 2 && wlen <= 24) {
                                std::string wl; wl.resize(wlen);
                                for (size_t k = 0; k < wlen; ++k) wl[k] = (char)to_lo(buf[s + k]);
                                lu[wl]++; blk_words++;
                                la[" " + wl]++;
                                if (!mid_ident) {
                                    if (!has_sp && !clause.empty()) flush_clause();
                                    clause.push_back(std::move(wl));
                                    if (clause.size() >= 24) flush_clause();
                                } else {
                                    flush_clause();
                                }
                            } else {
                                flush_clause();
                            }
                            p = q; continue;
                        }
                        // Non-word breaks prose clause
                        flush_clause();
                        if (!has_sp && (c == ' ' || c == '\t')) {
                            size_t q = p + 1;
                            while (q < end && buf[q] == c) {
                                if (c == ' ' && q + 1 < end && buf[q + 1] != ' ' && buf[q + 1] != '\t' && buf[q + 1] != '\n' && buf[q + 1] != '\r') break;
                                q++;
                            }
                            if (q - p >= 2 && q - p <= 16) la[std::string((const char*)buf.data() + p, q - p)]++;
                            p = q; continue;
                        }
                        if (c == '\n' || c == '\r') {
                            size_t q = p + 1; while (q < end && (buf[q] == '\n' || buf[q] == '\r')) q++;
                            if (q - p <= 2 && q < end && (buf[q] == ' ' || buf[q] == '\t')) {
                                uint8_t ic = buf[q]; size_t r = q;
                                while (r < end && buf[r] == ic && (r - q) < 16) {
                                    if (ic == ' ' && r + 1 < end && buf[r + 1] != ' ' && buf[r + 1] != '\t' && buf[r + 1] != '\n' && buf[r + 1] != '\r') break;
                                    r++;
                                }
                                if (r > q) q = r;
                            }
                            if (q - p >= 2 && q - p <= 18) la[std::string((const char*)buf.data() + p, q - p)]++;
                            p = q; continue;
                        }
                        if (sc0 >= 128) {
                            int cls = utf8_nonascii_class(buf.data(), end, s);
                            if (cls == 2) {
                                // Arabic / Persian / Cyrillic / Greek contiguous word (with optional leading space!)
                                size_t q = s;
                                while (q < end && buf[q] >= 128 && utf8_nonascii_class(buf.data(), end, q) == 2 && (q - s) < 30) {
                                    q = std::min(end, q + utf8_cp_len(buf[q]));
                                }
                                if (q - p >= 2 && q - p <= 32) {
                                    la[std::string((const char*)buf.data() + p, q - p)]++;
                                    if (has_sp && q - s >= 2) la[std::string((const char*)buf.data() + s, q - s)]++;
                                }
                                p = q; continue;
                            } else if (cls == 3) {
                                // CJK Unified Ideographs run -> extract 1-, 2-, 3-, and 4-char CJK words cleanly!
                                std::vector<size_t> pos_v;
                                pos_v.push_back(s);
                                size_t q = s;
                                while (q < end && buf[q] >= 128 && utf8_nonascii_class(buf.data(), end, q) == 3 && pos_v.size() <= 16) {
                                    q = std::min(end, q + utf8_cp_len(buf[q]));
                                    pos_v.push_back(q);
                                }
                                size_t nc = pos_v.size() - 1;
                                for (size_t i0 = 0; i0 < nc; ++i0) {
                                    for (size_t klen = 1; klen <= 4 && i0 + klen <= nc; ++klen) {
                                        size_t b0 = pos_v[i0], b1 = pos_v[i0 + klen];
                                        if (b1 - b0 >= 2 && b1 - b0 <= 16) {
                                            la[std::string((const char*)buf.data() + b0, b1 - b0)]++;
                                        }
                                    }
                                }
                                if (has_sp && nc >= 1) {
                                    size_t b1 = pos_v[1];
                                    if (b1 - p <= 6) la[std::string((const char*)buf.data() + p, b1 - p)]++;
                                }
                                p = q; continue;
                            }
                            // Atomic single UTF-8 symbol/punctuation codepoint (— – → ≤ ≥ ≠ ± × ， 。 「 」)
                            size_t cp_end = std::min(end, s + utf8_cp_len(sc0));
                            if (cp_end - p >= 2 && cp_end - p <= 6) {
                                la[std::string((const char*)buf.data() + p, cp_end - p)]++;
                                if (has_sp && cp_end - s >= 2) la[std::string((const char*)buf.data() + s, cp_end - s)]++;
                            }
                            p = cp_end; continue;
                        }
                        size_t q = s + 1;
                        while (q < end) {
                            uint8_t nc = buf[q];
                            if (nc >= 128 || is_alpha(nc) || is_digit(nc) || nc == ' ' || nc == '\t' || nc == '\n' || nc == '\r') break;
                            if (nc == '_' && !(q + 1 < end && (buf[q + 1] == '{' || buf[q + 1] == '_')) && !(q > s && buf[q - 1] == '_')) break;
                            if (nc == '\\' && q + 1 < end && is_alpha(buf[q + 1])) break;
                            q++;
                        }
                        if (q - p >= 2 && q - p <= 9) {
                            std::string op((const char*)buf.data() + p, q - p);
                            if (is_valid_op(op)) la[std::move(op)]++;
                        }
                        p = q;
                    }
                    flush_clause();
                }
            }
            tot_words += blk_words;

            // Merge thread-local tables with light per-block pruning (keeps RAM < 6 GB across 15+ GB!)
            for (int t = 0; t < n_threads; ++t) {
                for (const auto& kv : t_uni[t]) word_uni[kv.first] += kv.second;
                for (const auto& kv : t_atom[t]) {
                    if (kv.second >= 2 || atom_map.count(kv.first)) {
                        auto& st = atom_map[kv.first]; st.cnt += kv.second; st.chunks++; st.dom_mask |= dbit;
                    }
                }
                for (const auto& kv : t_c2[t]) {
                    if (kv.second >= 2 || comp2_map.count(kv.first)) {
                        auto& st = comp2_map[kv.first]; st.cnt += kv.second; st.chunks++; st.dom_mask |= dbit;
                    }
                }
                for (const auto& kv : t_c3[t]) {
                    if (kv.second >= 2 || comp3_map.count(kv.first)) {
                        auto& st = comp3_map[kv.first]; st.cnt += kv.second; st.chunks++; st.dom_mask |= dbit;
                    }
                }
                for (const auto& kv : t_c4[t]) {
                    if (kv.second >= 2 || comp4_map.count(kv.first)) {
                        auto& st = comp4_map[kv.first]; st.cnt += kv.second; st.chunks++; st.dom_mask |= dbit;
                    }
                }
            }
        }
        // Periodic rare-tail trim after each domain so maps stay lean & fast
        auto trim_map = [](std::unordered_map<std::string, Stat>& mp, uint64_t min_c) {
            for (auto it = mp.begin(); it != mp.end(); ) {
                if (it->second.cnt < min_c) it = mp.erase(it); else ++it;
            }
        };
        trim_map(comp2_map, 4); trim_map(comp3_map, 3); trim_map(comp4_map, 3);
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
        std::cout << "  [" << domains[d_idx] << "] " << std::fixed << std::setprecision(2) << (dom_read / 1e9)
                  << " GB in " << dt << "s | atoms=" << atom_map.size()
                  << " c2=" << comp2_map.size() << " c3=" << comp3_map.size() << " c4=" << comp4_map.size() << "\n" << std::flush;
    }

    // Score & gate ALL High-PMI 2-, 3-, and 4-word compounds!
    std::unordered_set<std::string> final_set;
    final_set.reserve(600000);
    if (!seed_brt.empty() && seed_brt != "none") load_clean_brepair_subwords(seed_brt, final_set);

    // 1. Add all well-supported clean atoms (cnt >= 15 across 15 GB -> >= 1 per GB!)
    size_t n_atoms = 0;
    for (const auto& kv : atom_map) {
        if (kv.second.cnt >= 15 && kv.second.chunks >= 3) {
            if (final_set.insert(kv.first).second) n_atoms++;
        }
    }

    // 1b. Native zero-dependency morphological subword harvesting (for OOV & agglutinative languages like Turkish/Italian/German!)
    // Extracts productive 2..6-char lowercase suffixes/prefixes appearing across >= 25 distinct words in word_uni!
    {
        std::unordered_map<std::string, uint32_t> sub_types;
        sub_types.reserve(200000);
        for (const auto& kv : word_uni) {
            if (kv.second < 20) continue;
            const std::string& w = kv.first;
            size_t L = w.size();
            if (L < 5 || L > 24) continue;
            for (size_t k = 2; k <= 6 && k < L - 1; ++k) {
                sub_types[w.substr(L - k)]++;
            }
            for (size_t k = 2; k <= 5 && k < L - 1; ++k) {
                sub_types[w.substr(0, k)]++;
            }
        }
        std::vector<std::pair<uint32_t, std::string>> subs;
        subs.reserve(sub_types.size());
        for (const auto& kv : sub_types) {
            if (kv.second >= 25) subs.push_back({kv.second, kv.first});
        }
        std::sort(subs.begin(), subs.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        size_t take_sub = std::min<size_t>(subs.size(), 20000);
        size_t added_sub = 0;
        for (size_t i = 0; i < take_sub; ++i) {
            if (final_set.insert(subs[i].second).second) added_sub++;
        }
        std::cout << "[NATIVE-SUBWORDS] harvested " << added_sub << " productive morphological subwords (from " << subs.size() << " >=25-word affixes)\n" << std::flush;
    }

    // Helper to split " w1 w2 ..." into words
    auto split_sp = [](const std::string& s) {
        std::vector<std::string> out;
        size_t i = 1;
        while (i < s.size()) {
            size_t j = s.find(' ', i);
            if (j == std::string::npos) { out.push_back(s.substr(i)); break; }
            out.push_back(s.substr(i, j - i));
            i = j + 1;
        }
        return out;
    };

    struct CompRec { double score; double pmi; double stick; uint64_t cnt; int ndom; uint32_t chunks; std::string tok; };
    std::vector<CompRec> c2_ok, c3_ok, c4_ok;
    const double N_W = std::max<double>((double)tot_words, 1.0);

    // 2-Word High-PMI Compounds: STRICT cross-domain (nd >= min_comp_ndom), widened band for rich concepts!
    const int min_nd3 = (min_comp_ndom <= 1) ? 1 : 3;
    for (const auto& kv : comp2_map) {
        const auto& st = kv.second;
        int nd = popcount8(st.dom_mask);
        if (st.cnt < 200 || nd < min_comp_ndom || st.chunks < 20) continue;
        auto ws = split_sp(kv.first);
        if (ws.size() != 2) continue;
        auto i0 = word_uni.find(ws[0]), i1 = word_uni.find(ws[1]);
        if (i0 == word_uni.end() || i1 == word_uni.end()) continue;
        double c0 = (double)i0->second, c1 = (double)i1->second, c12 = (double)st.cnt;
        double pmi = std::log2((c12 * N_W) / (c0 * c1));
        double stick = std::max(c12 / c0, c12 / c1);
        if (pmi >= 6.5 && stick >= 0.10) {
            c2_ok.push_back({c12 * pmi * (double)nd, pmi, stick, st.cnt, nd, st.chunks, kv.first});
        }
    }
    // 3-Word High-PMI Compounds: STRICT nd >= min_nd3 + BOTH ends tightly bound!
    for (const auto& kv : comp3_map) {
        const auto& st = kv.second;
        int nd = popcount8(st.dom_mask);
        if (st.cnt < 120 || nd < min_nd3 || st.chunks < 15) continue;
        auto ws = split_sp(kv.first);
        if (ws.size() != 3) continue;
        auto i0 = word_uni.find(ws[0]), i1 = word_uni.find(ws[1]), i2 = word_uni.find(ws[2]);
        if (i0 == word_uni.end() || i1 == word_uni.end() || i2 == word_uni.end()) continue;
        double p0 = (double)i0->second / N_W, p1 = (double)i1->second / N_W, p2 = (double)i2->second / N_W;
        double p123 = (double)st.cnt / N_W;
        double pmi3 = std::log2(std::max(p123 / std::max(p0 * p1 * p2, 1e-30), 1e-12));
        std::string pre = " " + ws[0] + " " + ws[1], suf = " " + ws[1] + " " + ws[2];
        auto ip = comp2_map.find(pre), is = comp2_map.find(suf);
        double stick_l = (ip != comp2_map.end() && ip->second.cnt > 0) ? ((double)st.cnt / (double)ip->second.cnt) : 1.0;
        double stick_r = (is != comp2_map.end() && is->second.cnt > 0) ? ((double)st.cnt / (double)is->second.cnt) : 1.0;
        if (pmi3 >= 13.5 && std::min(stick_l, stick_r) >= 0.12) {
            c3_ok.push_back({(double)st.cnt * pmi3 * (double)nd, pmi3, std::min(stick_l, stick_r), st.cnt, nd, st.chunks, kv.first});
        }
    }
    // 4-Word High-PMI Compounds: STRICT nd >= min_nd3 + BOTH 3-word ends bound!
    for (const auto& kv : comp4_map) {
        const auto& st = kv.second;
        int nd = popcount8(st.dom_mask);
        if (st.cnt < 100 || nd < min_nd3 || st.chunks < 12) continue;
        auto ws = split_sp(kv.first);
        if (ws.size() != 4) continue;
        double p_prod = 1.0; bool ok = true;
        for (const auto& w : ws) {
            auto it = word_uni.find(w);
            if (it == word_uni.end()) { ok = false; break; }
            p_prod *= ((double)it->second / N_W);
        }
        if (!ok) continue;
        double pmi4 = std::log2(std::max(((double)st.cnt / N_W) / std::max(p_prod, 1e-35), 1e-12));
        std::string pre3 = " " + ws[0] + " " + ws[1] + " " + ws[2];
        std::string suf3 = " " + ws[1] + " " + ws[2] + " " + ws[3];
        auto ip = comp3_map.find(pre3), is = comp3_map.find(suf3);
        double sl = (ip != comp3_map.end() && ip->second.cnt > 0) ? ((double)st.cnt / (double)ip->second.cnt) : 1.0;
        double sr = (is != comp3_map.end() && is->second.cnt > 0) ? ((double)st.cnt / (double)is->second.cnt) : 1.0;
        if (pmi4 >= 19.0 && std::min(sl, sr) >= 0.20) {
            c4_ok.push_back({(double)st.cnt * pmi4 * (double)nd, pmi4, std::min(sl, sr), st.cnt, nd, st.chunks, kv.first});
        }
    }

    auto cmp_desc = [](const CompRec& a, const CompRec& b) { return a.score > b.score; };
    std::sort(c2_ok.begin(), c2_ok.end(), cmp_desc);
    std::sort(c3_ok.begin(), c3_ok.end(), cmp_desc);
    std::sort(c4_ok.begin(), c4_ok.end(), cmp_desc);

    auto add_cap = [&](const std::vector<CompRec>& vec, size_t cap, const char* lbl) {
        size_t take = std::min(vec.size(), cap);
        for (size_t i = 0; i < take; ++i) final_set.insert(vec[i].tok);
        std::cout << "[" << lbl << "] passed=" << vec.size() << " added=" << take << " | top-15:";
        for (size_t i = 0; i < std::min<size_t>(15, take); ++i)
            std::cout << " ['" << vec[i].tok << "' c=" << vec[i].cnt << " d=" << vec[i].ndom << " pmi=" << std::setprecision(1) << vec[i].pmi << "]";
        std::cout << "\n" << std::flush;
    };
    add_cap(c2_ok, 18000, "2W-HIGH-PMI");
    add_cap(c3_ok, 6000,  "3W-HIGH-PMI");
    add_cap(c4_ok, 2000,  "4W-HIGH-PMI");

    // Write BRTOKN01 (256 bytes + 64 specials + sorted clean candidates)
    std::vector<std::string> out_toks;
    out_toks.reserve(320 + final_set.size());
    for (uint32_t b = 0; b < 256; ++b) out_toks.push_back(std::string(1, (char)b));
    for (const auto& sp : get_special_tokens()) out_toks.push_back(sp);
    std::vector<std::string> rest(final_set.begin(), final_set.end());
    std::sort(rest.begin(), rest.end(), [](const std::string& a, const std::string& b) {
        return (a.size() != b.size()) ? (a.size() < b.size()) : (a < b);
    });
    for (auto& s : rest) if (s.size() >= 2) out_toks.push_back(std::move(s));

    std::ofstream fout(out_brt, std::ios::binary);
    fout.write("BRTOKN01", 8);
    uint32_t nv = (uint32_t)out_toks.size(); fout.write((const char*)&nv, 4);
    for (const auto& s : out_toks) {
        uint32_t len = (uint32_t)s.size(); uint8_t fl = 0;
        fout.write((const char*)&len, 4); fout.write((const char*)&fl, 1);
        if (len) fout.write(s.data(), len);
    }
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[DONE-15GB] saved " << out_brt << " (" << nv << " candidates, tot_words=" << tot_words << ") in " << el << "s\n" << std::flush;
    return 0;
}
