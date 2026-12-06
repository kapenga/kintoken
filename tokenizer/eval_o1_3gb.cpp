// eval_o1_3gb.cpp — Exact 3.00 GB train-only O0 & Dirichlet-smoothed O1 Bigram BPB across tokenizers (~3s each!)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <string>
#include <vector>

template <typename T>
static std::vector<T> load_vec(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) { std::cerr << "Cannot open " << p << "\n"; std::exit(1); }
    size_t sz = (size_t)f.tellg(); f.seekg(0);
    std::vector<T> v(sz / sizeof(T));
    if (sz > 0) f.read((char*)v.data(), sz);
    return v;
}

static void run_one(const std::string& name, const std::string& dir) {
    auto t0 = std::chrono::steady_clock::now();
    auto tr_toks = load_vec<uint32_t>(dir + "/train3gb_toks.u32");
    auto tr_offs = load_vec<uint64_t>(dir + "/train3gb_doc_offs.u64");
    auto dt = load_vec<uint32_t>(dir + "/dev_sym_id.u32");
    auto dsb = load_vec<uint8_t>(dir + "/dev_sym_bytes.u8");
    auto doffs = load_vec<uint64_t>(dir + "/dev_doc_sym_offs.u64");
    auto dlang = load_vec<uint8_t>(dir + "/dev_doc_lang.u8");

    const uint32_t V = 131072, BOS = V;
    uint64_t tot_b = 0; for (uint8_t b : dsb) tot_b += b;
    if (tot_b != 10003047ULL) { std::cerr << "Bad dev bytes " << tot_b << "\n"; std::exit(2); }

    // Build sorted unique dev bigram keys
    std::vector<uint64_t> dev_keys(dt.size());
    std::vector<uint32_t> dev_prev(dt.size());
    std::vector<uint8_t> dev_lg(dt.size());
    uint64_t lang_b[5] = {};
    for (size_t di = 0; di < dlang.size(); ++di) {
        uint64_t s0 = doffs[di], s1 = doffs[di + 1];
        uint32_t prev = BOS;
        for (uint64_t p = s0; p < s1; ++p) {
            uint32_t t = dt[p];
            dev_prev[p] = prev;
            dev_keys[p] = ((uint64_t)prev << 18) | (uint64_t)t;
            dev_lg[p] = dlang[di];
            lang_b[dlang[di]] += dsb[p];
            prev = t;
        }
    }
    std::vector<uint64_t> uniq_keys = dev_keys;
    std::sort(uniq_keys.begin(), uniq_keys.end());
    uniq_keys.erase(std::unique(uniq_keys.begin(), uniq_keys.end()), uniq_keys.end());
    size_t U = uniq_keys.size();

    // Parallel count over ALL 1,561,495 docs (exact 3.00 GB 5-language train corpus!)
    int nt = omp_get_max_threads();
    std::vector<std::vector<uint64_t>> t_uni(nt, std::vector<uint64_t>(V + 1, 0));
    std::vector<std::vector<uint64_t>> t_ptot(nt, std::vector<uint64_t>(V + 1, 0));
    std::vector<std::vector<uint64_t>> t_bg(nt, std::vector<uint64_t>(U, 0));
    size_t n_docs = tr_offs.size() - 1;

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        auto& lu = t_uni[tid]; auto& lp = t_ptot[tid]; auto& lb = t_bg[tid];
        #pragma omp for schedule(static)
        for (int64_t di = 0; di < (int64_t)n_docs; ++di) {
            uint64_t s0 = tr_offs[di], s1 = tr_offs[di + 1];
            uint32_t prev = BOS;
            for (uint64_t p = s0; p < s1; ++p) {
                uint32_t t = tr_toks[p];
                lu[t]++; lp[prev]++;
                uint64_t k = ((uint64_t)prev << 18) | (uint64_t)t;
                auto it = std::lower_bound(uniq_keys.begin(), uniq_keys.end(), k);
                if (it != uniq_keys.end() && *it == k) lb[it - uniq_keys.begin()]++;
                prev = t;
            }
        }
    }
    std::vector<uint64_t> uni(V + 1, 0), ptot(V + 1, 0), bg_cnt(U, 0);
    for (int t = 0; t < nt; ++t) {
        for (size_t i = 0; i <= V; ++i) { uni[i] += t_uni[t][i]; ptot[i] += t_ptot[t][i]; }
        for (size_t i = 0; i < U; ++i) bg_cnt[i] += t_bg[t][i];
    }

    double tot_u = 0.0; for (size_t i = 0; i < V; ++i) tot_u += (double)uni[i];
    std::vector<double> p0(V);
    for (size_t i = 0; i < V; ++i) p0[i] = ((double)uni[i] + 0.5) / (tot_u + 0.5 * (double)V);

    double o0_bits = 0.0;
    std::vector<uint64_t> d_cbg(dt.size());
    uint64_t n_seen = 0;
    for (size_t i = 0; i < dt.size(); ++i) {
        o0_bits += -std::log2(p0[dt[i]]);
        size_t idx = (size_t)(std::lower_bound(uniq_keys.begin(), uniq_keys.end(), dev_keys[i]) - uniq_keys.begin());
        d_cbg[i] = bg_cnt[idx];
        if (d_cbg[i] > 0) n_seen++;
    }

    // Exact normalized Dirichlet-smoothed O1 (sums to 1.000000 for every prev!)
    double best_o1 = 99.0, best_a = 0.0;
    double best_pl[5] = {};
    for (double alpha : {0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0}) {
        double lb_bits[5] = {};
        double tot_bits = 0.0;
        for (size_t i = 0; i < dt.size(); ++i) {
            double p1 = ((double)d_cbg[i] + alpha * p0[dt[i]]) / ((double)ptot[dev_prev[i]] + alpha);
            double b = -std::log2(p1);
            tot_bits += b;
            lb_bits[dev_lg[i]] += b;
        }
        double bpb = tot_bits / (double)tot_b;
        if (bpb < best_o1) {
            best_o1 = bpb; best_a = alpha;
            for (int k = 0; k < 5; ++k) best_pl[k] = lb_bits[k] / (double)lang_b[k];
        }
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[" << std::left << std::setw(14) << name << "] 3GB->Dev O0=" << std::fixed << std::setprecision(5)
              << (o0_bits / (double)tot_b) << " -> Exact_O1=" << best_o1
              << " (a=" << std::setprecision(1) << best_a << ", seen=" << (100.0 * n_seen / dt.size()) << "%)"
              << " | fw=" << std::setprecision(4) << best_pl[0] << " ita=" << best_pl[1]
              << " tur=" << best_pl[2] << " fas=" << best_pl[3] << " cmn=" << best_pl[4]
              << " (" << std::setprecision(1) << sec << "s)\n" << std::flush;
}

int main(int argc, char** argv) {
    if (argc >= 3) {
        run_one(argv[1], argv[2]);
        return 0;
    }
    run_one("cw128k", "D:/tproxy/showdown/cw128k");
    run_one("WardTok-128K", "D:/tproxy/showdown/wardtok128k");
    run_one("BreOrtho-128K", "D:/tproxy/showdown/bre_ortho128k");
    run_one("BreSent-128K", "D:/tproxy/showdown/bre_sent128k");
    return 0;
}
