// preproc_sci_multiword.cpp
// Cross-platform (Linux g++ / Windows MSVC) C++20 Multi-Word STEM/Math/Code Preprocessor for Bre-Pair 512K!
//
// Design principles for KinToken-Reason (64K Core / 512K KinTokens):
//   1. Multi-word English/STEM clauses (bounded by punctuation . , ; : ? ! ( ) [ ] { } " ' \n \t)
//      with Option-B canonical lowercase folding so Bre-Pair discovers clean 1-3 word phrases
//      (" of the", " in the", " such that", " gradient descent", " with respect to") with ZERO
//      punctuation-glued junk!
//   2. Strict single-digit rule for standalone numbers (0..9 never merged into "148293"), while
//      preserving code identifiers containing digits (uint32_t, float32, x1, h200).
//   3. Preserves LaTeX macros (\begin, \frac, \mathbb, \alpha) and multi-char code operators
//      (==, !=, <=, >=, ->, =>, ::, +=, **, //) and space-indentation runs ("    ", "        ").
//   4. Streams directly from <sci_64gb_dir>/languages/{math,arxiv,code,reasoning,english}/train/text.txt
//      emitting <cap_gb_per_domain> GB per domain into <out_dir>/train_sci_lines.txt.
//
// Compile Windows: cl /nologo /O2 /arch:AVX2 /EHsc /std:c++20 preproc_sci_multiword.cpp /Fe:preproc_sci_multiword.exe
// Compile Linux:   g++ -O3 -march=native -std=c++20 preproc_sci_multiword.cpp -o preproc_sci_multiword
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static inline bool is_ascii_up(uint8_t c) { return c >= 'A' && c <= 'Z'; }
static inline bool is_ascii_lo(uint8_t c) { return c >= 'a' && c <= 'z'; }
static inline bool is_ascii_alpha(uint8_t c) { return is_ascii_up(c) || is_ascii_lo(c); }
static inline bool is_ascii_digit(uint8_t c) { return c >= '0' && c <= '9'; }
static inline bool is_ident_ch(uint8_t c) { return is_ascii_alpha(c) || is_ascii_digit(c) || c == '_'; }
static inline bool is_op_ch(uint8_t c) {
    return c == '=' || c == '!' || c == '<' || c == '>' || c == '-' || c == '+' ||
           c == '*' || c == '/' || c == ':' || c == '&' || c == '|' || c == '^' || c == '%';
}

static inline void emit_seg(std::vector<uint8_t>& out, const uint8_t* ptr, size_t len) {
    if (len < 2 || len > 128) return;
    for (size_t k = 0; k < len; ++k) {
        if (ptr[k] == '\n' || ptr[k] == '\r' || ptr[k] == '\0') return;
    }
    out.insert(out.end(), ptr, ptr + len);
    out.push_back('\n');
}

// Emit clean multi-word prose clauses, LaTeX commands, code identifiers, operators, and indentation runs.
static void process_chunk(const uint8_t* data, size_t len, std::vector<uint8_t>& out) {
    std::vector<uint8_t> clause;
    clause.reserve(256);
    int clause_words = 0;

    auto flush_clause = [&]() {
        if (clause.size() >= 2) emit_seg(out, clause.data(), clause.size());
        clause.clear();
        clause_words = 0;
    };

    size_t i = 0;
    while (i < len) {
        uint8_t c = data[i];

        // 1. Newlines flush prose clauses cleanly
        if (c == '\n' || c == '\r') {
            flush_clause();
            i++;
            continue;
        }

        // 2. Indentation / multi-space runs (critical for Python/C++/Rust/YAML!)
        if (c == ' ' && i + 1 < len && data[i + 1] == ' ') {
            flush_clause();
            size_t p = i;
            while (p < len && data[p] == ' ' && (p - i) < 16) p++;
            emit_seg(out, data + i, p - i);
            i = p;
            continue;
        }

        // 3. LaTeX command (\begin, \frac, \mathbb, \alpha, etc.)
        if (c == '\\' && i + 1 < len && is_ascii_alpha(data[i + 1])) {
            flush_clause();
            size_t p = i + 1;
            while (p < len && is_ascii_alpha(data[p]) && (p - i) < 32) p++;
            emit_seg(out, data + i, p - i);
            i = p;
            continue;
        }

        // 4. Optional single leading space + word / code identifier
        bool has_sp = (c == ' ');
        size_t ws = has_sp ? (i + 1) : i;
        if (ws < len && (is_ascii_alpha(data[ws]) || data[ws] == '_')) {
            size_t p = ws;
            bool has_under = false, has_dig = false, all_lo = true, all_up = true, title = true;
            while (p < len && is_ident_ch(data[p]) && (p - ws) < 48) {
                uint8_t ch = data[p];
                if (ch == '_') has_under = true;
                else if (is_ascii_digit(ch)) has_dig = true;
                else {
                    bool up = is_ascii_up(ch);
                    if (up) all_lo = false;
                    else all_up = false;
                    if (p == ws) { if (!up) title = false; }
                    else { if (up) title = false; }
                }
                p++;
            }
            size_t wlen = p - ws;
            bool is_code_ident = has_under || has_dig || (!all_lo && !all_up && !title);

            if (is_code_ident) {
                // Code identifier (snake_case, camelCase, uint32_t, PyTorch): keep exact raw casing!
                flush_clause();
                if (has_sp) emit_seg(out, data + i, p - i);
                else emit_seg(out, data + ws, wlen);
                i = p;
                continue;
            }

            // Pure English/Latin word (lower, Title, or ALLCAPS) -> canonical Option-B lowercase inside clause!
            if (wlen >= 1) {
                if (clause_words > 0 && !has_sp) flush_clause();
                if (clause.size() + 1 + wlen > 96 || clause_words >= 12) flush_clause();
                // Always prefix canonical words in clause with single space (" word1 word2 ...")
                clause.push_back(' ');
                for (size_t k = ws; k < p; ++k) {
                    uint8_t ch = data[k];
                    clause.push_back(is_ascii_up(ch) ? (uint8_t)(ch + 32) : ch);
                }
                clause_words++;
                i = p;
                continue;
            }
        }

        // 5. Standalone numbers: STRICT SINGLE-DIGIT RULE -> never emit multi-digit segments!
        if (is_ascii_digit(c)) {
            flush_clause();
            while (i < len && is_ascii_digit(data[i])) i++;
            continue;
        }

        // 6. Multi-char code/math operators (==, !=, <=, >=, ->, =>, ::, +=, **, //, etc.)
        if (is_op_ch(c) && i + 1 < len && is_op_ch(data[i + 1])) {
            flush_clause();
            size_t p = i;
            while (p < len && is_op_ch(data[p]) && (p - i) < 4) p++;
            emit_seg(out, data + i, p - i);
            i = p;
            continue;
        }

        // 7. Everything else (punctuation, brackets, UTF-8 math symbols): flush prose clause
        flush_clause();
        // Keep clean multi-byte UTF-8 math/Greek symbols (e.g., α, β, ∑, ∫, ≤, ≥, ≠, ∈, ∀, ∃, →)
        if (c >= 0xC0) {
            size_t cl = (c < 0xE0) ? 2 : ((c < 0xF0) ? 3 : 4);
            if (i + cl <= len) {
                emit_seg(out, data + i, cl);
                i += cl;
                continue;
            }
        }
        i++;
    }
    flush_clause();
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: preproc_sci_multiword <sci_64gb_root> <out_file> [gb_per_domain=3.2]\n";
        return 1;
    }
    std::string root = argv[1];
    std::string out_path = argv[2];
    double gb_per_dom = (argc >= 4) ? std::atof(argv[3]) : 3.2;
    uint64_t cap_bytes = (uint64_t)(gb_per_dom * 1000000000.0);

    const char* domains[5] = {"math", "arxiv", "code", "reasoning", "english"};
    auto t0 = std::chrono::steady_clock::now();

    std::ofstream fout(out_path, std::ios::binary);
    if (!fout) { std::cerr << "Cannot open output: " << out_path << "\n"; return 1; }

    std::vector<uint8_t> in_buf(16 * 1024 * 1024);
    std::vector<uint8_t> out_buf;
    out_buf.reserve(24 * 1024 * 1024);
    uint64_t tot_in = 0, tot_out = 0;

    for (int d = 0; d < 5; ++d) {
        std::string p = root + "/languages/" + domains[d] + "/train/text.txt";
        std::ifstream fin(p, std::ios::binary);
        if (!fin) { std::cerr << "[WARN] Missing " << p << "\n"; continue; }
        uint64_t dom_read = 0;
        while (dom_read < cap_bytes && fin) {
            size_t want = (size_t)std::min<uint64_t>(in_buf.size(), cap_bytes - dom_read);
            fin.read((char*)in_buf.data(), (std::streamsize)want);
            size_t got = (size_t)fin.gcount();
            if (got == 0) break;
            // Trim cleanly to last newline so we never cut a word across chunk boundaries
            size_t cut = got;
            if (got == want) {
                while (cut > 0 && in_buf[cut - 1] != '\n') cut--;
                if (cut == 0) cut = got;
                else fin.seekg(-(std::streamoff)(got - cut), std::ios::cur);
            }
            out_buf.clear();
            process_chunk(in_buf.data(), cut, out_buf);
            if (!out_buf.empty()) {
                fout.write((const char*)out_buf.data(), (std::streamsize)out_buf.size());
                tot_out += out_buf.size();
            }
            dom_read += cut;
            tot_in += cut;
        }
        std::cout << "  [" << domains[d] << "] read=" << (dom_read / 1e9) << " GB | cum_out="
                  << (tot_out / 1e9) << " GB\n" << std::flush;
    }
    fout.close();
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[SCI-PREPROC-DONE] in=" << (tot_in / 1e9) << " GB -> out=" << (tot_out / 1e9)
              << " GB in " << el << "s!\n" << std::flush;
    return 0;
}
