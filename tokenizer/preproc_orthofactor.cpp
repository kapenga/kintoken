// preproc_orthofactor.cpp
// Builds clean 500 MB (100 MB x 5 langs) canonical word/Hanzi/punct segments for native 16-thread brepair.exe!
// Every bijective Latin word (lower/Title/ALLCAPS, with or without leading space) is folded to ONE canonical
// segment " lowercase" BEFORE Bre-Pair runs — zero case/space duplicate candidates!
// Every Arabic/Persian word (with or without leading space) is folded to ONE canonical segment " word".
// All Chinese Hanzi runs, digit runs, and multi-byte UTF-8 punctuation (，。、“”،؟) are emitted cleanly!
//
// Compile: cl /nologo /O2 /arch:AVX2 /EHsc /openmp /std:c++20 preproc_orthofactor.cpp /Fe:preproc_orthofactor.exe
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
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
static inline bool is_lat(uint32_t cp) { return is_bij_up(cp) || is_bij_lo(cp) || cp == 0x0130 || cp == 0x0131; }
static inline bool is_arb(uint32_t cp) { return (cp >= 0x0621 && cp <= 0x064A) || (cp >= 0x0671 && cp <= 0x06D5) || cp == 0x200C; }
static inline bool is_word_ch(uint32_t cp) { return is_lat(cp) || is_arb(cp); }
static inline bool is_hanzi(uint32_t cp) { return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0xF900 && cp <= 0xFAFF); }

static inline void emit_line(std::vector<uint8_t>& buf, const uint8_t* ptr, size_t len) {
    if (len < 2) return;
    for (size_t k = 0; k < len; ++k) if (ptr[k] == '\n') return;
    buf.insert(buf.end(), ptr, ptr + len);
    buf.push_back('\n');
}

static void extract_clean_segments(const uint8_t* data, size_t len, std::vector<uint8_t>& lines_buf) {
    std::vector<uint32_t> cps;
    std::vector<uint8_t> tmp;
    size_t i = 0;
    while (i < len) {
        if (data[i] == '\n') { i++; continue; }
        bool has_sp = (data[i] == ' ');
        size_t ws = has_sp ? (i + 1) : i;
        if (ws < len) {
            uint32_t cp0 = 0; int cl0 = utf8_dec(data + ws, len - ws, cp0);
            if (cl0 > 0 && is_word_ch(cp0)) {
                bool lat = is_lat(cp0); cps.clear(); size_t p = ws;
                while (p < len) {
                    uint32_t c = 0; int cl = utf8_dec(data + p, len - p, c);
                    if (cl <= 0) break;
                    if (lat ? is_lat(c) : is_arb(c)) { cps.push_back(c); p += (size_t)cl; } else break;
                }
                size_t n_ch = cps.size();
                bool all_lo = true, all_up = true, title = true, has_up = false, has_nonbij_I = false;
                for (size_t k = 0; k < n_ch; ++k) {
                    uint32_t c = cps[k];
                    bool up = is_bij_up(c);
                    if (up) { has_up = true; all_lo = false; }
                    if (!up) all_up = false;
                    if (k == 0) { if (!up) title = false; } else { if (up) title = false; }
                    if (c == 0x0130) { has_nonbij_I = true; all_lo = false; all_up = false; title = false; }
                    if (c == 0x0131) all_up = false;
                }
                bool is_clean_ortho = (n_ch >= 2) && (!lat || (!has_nonbij_I && (all_lo || title || (all_up && has_up))));
                if (is_clean_ortho) {
                    // Canonicalize ALL 6 Latin forms / 2 Arabic forms -> ONE canonical " lowercase" segment!
                    tmp.clear(); tmp.push_back(' ');
                    for (uint32_t c : cps) utf8_enc(lat ? to_lo(c) : c, tmp);
                    emit_line(lines_buf, tmp.data(), tmp.size());
                } else {
                    // Mixed case ("iPhone", "McDonald") or Turkish İ words -> emit raw cleanly!
                    emit_line(lines_buf, data + i, p - i);
                }
                i = p; continue;
            }
        }
        uint32_t cp = 0; int cl = utf8_dec(data + i, len - i, cp);
        if (cl > 0 && is_hanzi(cp)) {
            size_t p = i + (size_t)cl;
            while (p < len) {
                uint32_t c2 = 0; int cl2 = utf8_dec(data + p, len - p, c2);
                if (cl2 > 0 && is_hanzi(c2)) p += (size_t)cl2; else break;
            }
            emit_line(lines_buf, data + i, p - i);
            i = p; continue;
        }
        if (data[i] >= '0' && data[i] <= '9') {
            size_t p = i + 1;
            while (p < len && data[p] >= '0' && data[p] <= '9') p++;
            emit_line(lines_buf, data + i, p - i);
            i = p; continue;
        }
        if (cl > 0) {
            if (cl >= 2) emit_line(lines_buf, data + i, (size_t)cl); // multi-byte UTF-8 punct!
            i += (size_t)cl;
        } else {
            i++;
        }
    }
}

template <typename T> static std::vector<T> load_vec(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) { std::cerr << "Cannot open " << p << "\n"; std::exit(1); }
    size_t sz = (size_t)f.tellg(); f.seekg(0);
    std::vector<T> v(sz / sizeof(T)); if (sz > 0) f.read((char*)v.data(), sz); return v;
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

int main(int argc, char** argv) {
    auto t0 = std::chrono::steady_clock::now();
    std::string out_dir = (argc >= 2) ? argv[1] : "D:/tproxy/showdown/orthofactor128k";
    uint64_t cap_mb = (argc >= 3) ? std::stoull(argv[2]) : 100ULL;
    std::string win_dir = "D:/tproxy/windows";
    auto tr_raw = load_vec<uint8_t>(win_dir + "/train_windows.bin");
    auto tr_lens = load_vec<uint32_t>(win_dir + "/train_lengths.u32");
    auto tr_langs = load_vec<uint8_t>(win_dir + "/train_langs.u8");
    auto tr_docs = group_windows_to_docs(tr_lens, tr_langs);

    uint64_t cap = cap_mb * 1024ULL * 1024ULL, lb[5] = {};
    std::ofstream fl(out_dir + "/train_of_lines.txt", std::ios::binary);
    std::vector<uint8_t> buf; buf.reserve(4 * 1024 * 1024);
    uint64_t n_docs = 0;
    for (size_t stride = 0; stride < 7; ++stride) {
        for (size_t di = stride; di < tr_docs.size(); di += 7) {
            uint8_t lg = tr_docs[di].lang;
            if (lg < 5 && lb[lg] < cap) {
                extract_clean_segments(tr_raw.data() + tr_docs[di].byte_off, tr_docs[di].byte_len, buf);
                lb[lg] += tr_docs[di].byte_len; n_docs++;
                if (buf.size() >= 4 * 1024 * 1024) { fl.write((const char*)buf.data(), buf.size()); buf.clear(); }
            }
        }
    }
    if (!buf.empty()) fl.write((const char*)buf.data(), buf.size());
    fl.close();
    std::cout << "[OF-LINES-READY] docs=" << n_docs << " elapsed="
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s\n" << std::flush;
    return 0;
}
