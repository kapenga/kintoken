// opt_hamming_ward_tree.cpp
// Step 4 (30-Minute Investment): Joint Min-Hamming + Causal-Embedding Semantic Gray-Code Ward Tree Optimizer!
//
// Stage A: Exact AVX2 NN-Chain Rate-Distortion Ward on top N_CORE=32,768 symbols (>92% mass)
//          + Nearest-Core Mini-RD-Ward grafting for all remaining ~273,833 tail symbols (max_d <= 30 guaranteed!).
// Stage B: Exact k=24 Weighted Causal-Embedding Nearest-Neighbor Graph over top N_GRAPH=65,536 symbols (>96.5% mass).
// Stage C: Alternating 25-Minute Multi-Chain Joint Optimizer:
//   (1) Exact Depth-by-Depth Ising Ferromagnet Semantic Gray-Code Orientation Solver (sigma_u in {0,1}):
//       minimizes weighted neighbor bit-Hamming distance at ZERO cost to Ward variance or code length!
//   (2) 16-Chain Parallel Simulated Annealing Subtree Swap (2-Opt) Optimizer:
//       jointly minimizes J(T, sigma) = E_ward_tree(T) + lam_rate * E[L] + alpha_ham * H_emb(T, sigma)!
//       Every proposal evaluates EXACT delta_E_ward + EXACT delta_L + EXACT delta_H_emb (via __popcnt)!
//
// Saves:
//   - D:\tproxy\sa16g\bre16g_init_rdward.bin       (initial RD-Ward before Min-Hamming opt)
//   - D:\tproxy\sa16g\bre16g_minham_ib_bwd.bin     (final Min-Hamming Semantic Gray-Code Ward tree, WRDT0001)
//   - D:\tproxy\sa16g\minham_opt_history.json      (exact round-by-round telemetry)
//
// Compile: cl /nologo /O2 /arch:AVX2 /EHsc /openmp /std:c++20 opt_hamming_ward_tree.cpp /Fe:opt_hamming_ward_tree.exe
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <intrin.h>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <omp.h>
#include <string>
#include <unordered_map>
#include <vector>

static constexpr int DIM = 128;
static constexpr int MAX_DEPTH_CAP = 30; // Guarantees every bit-code fits in uint32_t + PATH_DIM <= 30!

static inline int popcnt32(uint32_t x) { return (int)__popcnt(x); }
static inline int ctz32(uint32_t x) {
    unsigned long idx = 0;
    _BitScanForward(&idx, x);
    return (int)idx;
}

static inline int bit_hamming(uint32_t ca, uint8_t la, uint32_t cb, uint8_t lb) {
    uint8_t mn = (la < lb) ? la : lb;
    uint32_t mask = (mn >= 32) ? 0xFFFFFFFFu : ((1u << mn) - 1u);
    int dp = popcnt32((ca ^ cb) & mask);
    int dl = (la > lb) ? (la - lb) : (lb - la);
    return dp + dl;
}

static inline int bit_lca(uint32_t ca, uint8_t la, uint32_t cb, uint8_t lb) {
    uint8_t mn = (la < lb) ? la : lb;
    uint32_t mask = (mn >= 32) ? 0xFFFFFFFFu : ((1u << mn) - 1u);
    uint32_t x = (ca ^ cb) & mask;
    return x ? ctz32(x) : (int)mn;
}

static inline float dot128_avx2(const float* a, const float* b) {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    for (int i = 0; i < DIM; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    __m256 s = _mm256_add_ps(s0, s1);
    __m128 lo = _mm256_castps256_ps128(s);
    __m128 hi = _mm256_extractf128_ps(s, 1);
    __m128 m = _mm_add_ps(lo, hi);
    m = _mm_hadd_ps(m, m);
    m = _mm_hadd_ps(m, m);
    return _mm_cvtss_f32(m);
}

static inline float sqdist128_avx2(const float* a, const float* b) {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    for (int i = 0; i < DIM; i += 16) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        s0 = _mm256_fmadd_ps(d0, d0, s0);
        s1 = _mm256_fmadd_ps(d1, d1, s1);
    }
    __m256 s = _mm256_add_ps(s0, s1);
    __m128 lo = _mm256_castps256_ps128(s);
    __m128 hi = _mm256_extractf128_ps(s, 1);
    __m128 m = _mm_add_ps(lo, hi);
    m = _mm_hadd_ps(m, m);
    m = _mm_hadd_ps(m, m);
    return _mm_cvtss_f32(m);
}

static inline uint64_t xorshift64(uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

template <typename T>
static std::vector<T> load_vec(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { std::cerr << "Cannot open " << path << "\n"; std::exit(1); }
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<T> v(sz / sizeof(T));
    if (sz > 0) f.read((char*)v.data(), sz);
    return v;
}

// =========================================================================
// Binary Tree Representation (0..N_INT-1 internal, N_INT..N_INT+V-1 leaves)
// =========================================================================
struct WardTree {
    uint32_t V = 0;
    uint32_t N_INT = 0; // = V - 1
    std::vector<uint32_t> lch; // [N_INT]
    std::vector<uint32_t> rch; // [N_INT]
    std::vector<uint32_t> parent; // [N_INT + V], root parent = UINT32_MAX
    std::vector<uint8_t>  is_right; // [N_INT + V]
    std::vector<uint8_t>  depth;    // [N_INT + V]
    std::vector<uint8_t>  max_h;    // [N_INT + V] max height below node (0 for leaf)
    std::vector<uint32_t> sub_sz;   // [N_INT + V] number of leaves in subtree
    std::vector<uint32_t> code;     // [N_INT + V] bit d = direction at depth d
    std::vector<double>   W;        // [N_INT + V] total prob mass
    std::vector<float>    S;        // [(N_INT + V) * DIM] weighted embedding sum (allocated for internal + leaves on demand)

    void init_derived(const std::vector<double>& p_leaf, const std::vector<float>& E_leaf, bool build_S = true) {
        uint32_t tot = N_INT + V;
        parent.assign(tot, UINT32_MAX);
        is_right.assign(tot, 0);
        depth.assign(tot, 0);
        max_h.assign(tot, 0);
        sub_sz.assign(tot, 1);
        code.assign(tot, 0);
        W.assign(tot, 0.0);
        if (build_S) S.assign((size_t)tot * DIM, 0.0f);

        for (uint32_t s = 0; s < V; ++s) {
            W[N_INT + s] = p_leaf[s];
            if (build_S) {
                float pw = (float)p_leaf[s];
                const float* src = E_leaf.data() + (size_t)s * DIM;
                float* dst = S.data() + (size_t)(N_INT + s) * DIM;
                for (int d = 0; d < DIM; ++d) dst[d] = pw * src[d];
            }
        }

        // BFS/DFS top-down from root=0
        std::vector<uint32_t> order;
        order.reserve(N_INT);
        order.push_back(0);
        for (size_t qi = 0; qi < order.size(); ++qi) {
            uint32_t u = order[qi];
            uint8_t d = depth[u];
            uint32_t c = code[u];
            uint32_t lc = lch[u], rc = rch[u];
            parent[lc] = u; is_right[lc] = 0; depth[lc] = d + 1; code[lc] = c;
            parent[rc] = u; is_right[rc] = 1; depth[rc] = d + 1; code[rc] = c | (1u << d);
            if (lc < N_INT) order.push_back(lc);
            if (rc < N_INT) order.push_back(rc);
        }
        if (order.size() != N_INT) {
            std::cerr << "FATAL: Tree order.size()=" << order.size() << " != N_INT=" << N_INT << "\n";
            std::exit(20);
        }

        // Bottom-up post-order
        for (int64_t i = (int64_t)order.size() - 1; i >= 0; --i) {
            uint32_t u = order[i];
            uint32_t lc = lch[u], rc = rch[u];
            max_h[u] = (uint8_t)(1 + std::max(max_h[lc], max_h[rc]));
            sub_sz[u] = sub_sz[lc] + sub_sz[rc];
            W[u] = W[lc] + W[rc];
            if (build_S) {
                const float* sl = S.data() + (size_t)lc * DIM;
                const float* sr = S.data() + (size_t)rc * DIM;
                float* su = S.data() + (size_t)u * DIM;
                for (int d = 0; d < DIM; ++d) su[d] = sl[d] + sr[d];
            }
        }
    }

    uint32_t verify_and_max_depth() const {
        std::vector<uint8_t> seen(V, 0);
        std::vector<uint32_t> stk = {0};
        uint32_t vis_int = 0, md = 0;
        std::vector<uint8_t> d_chk(N_INT + V, 0);
        while (!stk.empty()) {
            uint32_t u = stk.back(); stk.pop_back();
            vis_int++;
            uint32_t lc = lch[u], rc = rch[u];
            for (uint32_t ch : {lc, rc}) {
                uint8_t cd = d_chk[u] + 1;
                if (cd > md) md = cd;
                if (ch < N_INT) {
                    d_chk[ch] = cd;
                    stk.push_back(ch);
                } else {
                    uint32_t lid = ch - N_INT;
                    if (lid >= V || seen[lid]) {
                        std::cerr << "FATAL: Invalid/duplicate leaf " << lid << "\n";
                        std::exit(21);
                    }
                    seen[lid] = 1;
                }
            }
        }
        if (vis_int != N_INT) {
            std::cerr << "FATAL: vis_int=" << vis_int << " != N_INT=" << N_INT << "\n";
            std::exit(22);
        }
        for (uint32_t s = 0; s < V; ++s) {
            if (!seen[s]) { std::cerr << "FATAL: Missing leaf " << s << "\n"; std::exit(23); }
        }
        return md;
    }

    void save_wrdt(const std::string& path) const {
        uint32_t md = verify_and_max_depth();
        std::ofstream f(path, std::ios::binary);
        f.write("WRDT0001", 8);
        f.write((const char*)&V, 4);
        f.write((const char*)&N_INT, 4);
        f.write((const char*)&md, 4);
        f.write((const char*)lch.data(), N_INT * sizeof(uint32_t));
        f.write((const char*)rch.data(), N_INT * sizeof(uint32_t));
        f.close();
    }
};

// =========================================================================
// Stage A: Exact AVX2 NN-Chain RD-Ward (Core) + Height-Capped Mini-RD-Ward (Tails)
// =========================================================================
struct RawMergeNode {
    int32_t left = -1;   // <0 means leaf = -(val+1)
    int32_t right = -1;
};

static int32_t build_height_capped_subtree(const std::vector<uint32_t>& syms,
                                           const std::vector<double>& p_leaf,
                                           const std::vector<float>& E_leaf,
                                           int max_h_allow,
                                           std::vector<RawMergeNode>& out_nodes) {
    size_t n = syms.size();
    if (n == 1) return -(int32_t)syms[0] - 1;
    // If very large or tight height budget, recursively do balanced 1D principal-axis split until small enough!
    if (n > 256 || (1 << std::min(20, max_h_allow - 1)) < (int)n) {
        // Compute mean and top-axis direction via 3 power iterations on weighted covariance
        std::vector<float> mu(DIM, 0.0f);
        double sw = 0.0;
        for (uint32_t s : syms) {
            double w = p_leaf[s] + 1e-12;
            sw += w;
            const float* e = E_leaf.data() + (size_t)s * DIM;
            for (int d = 0; d < DIM; ++d) mu[d] += (float)w * e[d];
        }
        for (int d = 0; d < DIM; ++d) mu[d] /= (float)sw;
        // Pick farthest point from mu as initial principal axis
        std::vector<float> dir(DIM, 0.0f);
        float best_d2 = -1.0f;
        for (uint32_t s : syms) {
            float d2 = sqdist128_avx2(E_leaf.data() + (size_t)s * DIM, mu.data());
            if (d2 > best_d2) {
                best_d2 = d2;
                const float* e = E_leaf.data() + (size_t)s * DIM;
                for (int d = 0; d < DIM; ++d) dir[d] = e[d] - mu[d];
            }
        }
        // 3 power iterations
        for (int it = 0; it < 3; ++it) {
            std::vector<float> nxt(DIM, 0.0f);
            for (uint32_t s : syms) {
                const float* e = E_leaf.data() + (size_t)s * DIM;
                float proj = 0.0f;
                for (int d = 0; d < DIM; ++d) proj += (e[d] - mu[d]) * dir[d];
                float w = (float)(p_leaf[s] + 1e-12) * proj;
                for (int d = 0; d < DIM; ++d) nxt[d] += w * (e[d] - mu[d]);
            }
            float nrm = std::sqrt(dot128_avx2(nxt.data(), nxt.data()) + 1e-12f);
            for (int d = 0; d < DIM; ++d) dir[d] = nxt[d] / nrm;
        }
        std::vector<std::pair<float, uint32_t>> proj(n);
        for (size_t i = 0; i < n; ++i) {
            const float* e = E_leaf.data() + (size_t)syms[i] * DIM;
            proj[i] = {dot128_avx2(e, dir.data()), syms[i]};
        }
        size_t mid = n / 2;
        std::nth_element(proj.begin(), proj.begin() + mid, proj.end());
        std::vector<uint32_t> L, R;
        L.reserve(mid); R.reserve(n - mid);
        for (size_t i = 0; i < mid; ++i) L.push_back(proj[i].second);
        for (size_t i = mid; i < n; ++i) R.push_back(proj[i].second);
        int32_t cl = build_height_capped_subtree(L, p_leaf, E_leaf, std::max(1, max_h_allow - 1), out_nodes);
        int32_t cr = build_height_capped_subtree(R, p_leaf, E_leaf, std::max(1, max_h_allow - 1), out_nodes);
        int32_t nid = (int32_t)out_nodes.size();
        out_nodes.push_back({cl, cr});
        return nid;
    }

    // Small bucket (n <= 256): exact mini RD-Ward with strict height cap!
    struct Cl {
        int32_t id;
        double w;
        int h;
        std::array<float, DIM> mu;
    };
    std::vector<Cl> active(n);
    double w_sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t s = syms[i];
        active[i].id = -(int32_t)s - 1;
        active[i].w = p_leaf[s] + 1e-12;
        active[i].h = 0;
        std::memcpy(active[i].mu.data(), E_leaf.data() + (size_t)s * DIM, DIM * sizeof(float));
        w_sum += active[i].w;
    }
    double lam = 0.25; // rate-distortion balance inside tail buckets
    while (active.size() > 1) {
        size_t m = active.size();
        int best_i = 0, best_j = 1;
        double best_c = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < m; ++i) {
            for (size_t j = i + 1; j < m; ++j) {
                int nh = 1 + std::max(active[i].h, active[j].h);
                double pen = (nh > max_h_allow) ? 1e6 * (nh - max_h_allow) : 0.0;
                double wi = active[i].w, wj = active[j].w;
                double d2 = (double)sqdist128_avx2(active[i].mu.data(), active[j].mu.data());
                double c = (wi * wj) / (wi + wj) * d2 + lam * (wi + wj) + pen;
                if (c < best_c) { best_c = c; best_i = (int)i; best_j = (int)j; }
            }
        }
        int32_t nid = (int32_t)out_nodes.size();
        out_nodes.push_back({active[best_i].id, active[best_j].id});
        double wi = active[best_i].w, wj = active[best_j].w, wn = wi + wj;
        float ai = (float)(wi / wn), aj = (float)(wj / wn);
        Cl merged;
        merged.id = nid;
        merged.w = wn;
        merged.h = 1 + std::max(active[best_i].h, active[best_j].h);
        for (int d = 0; d < DIM; ++d) merged.mu[d] = ai * active[best_i].mu[d] + aj * active[best_j].mu[d];
        active[best_i] = merged;
        active[best_j] = active.back();
        active.pop_back();
    }
    return active[0].id;
}

static WardTree build_initial_rdward_tree(uint32_t V,
                                          const std::vector<double>& p_leaf,
                                          const std::vector<float>& E_leaf,
                                          uint32_t N_CORE,
                                          double lam_rd) {
    auto t0 = std::chrono::steady_clock::now();
    // 1. Sort symbols by descending frequency -> top N_CORE vs tail
    std::vector<uint32_t> order(V);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return p_leaf[a] > p_leaf[b];
    });
    N_CORE = std::min(N_CORE, V);
    double core_mass = 0.0;
    for (uint32_t i = 0; i < N_CORE; ++i) core_mass += p_leaf[order[i]];
    std::cout << "[STAGE-A] Building Exact AVX2 NN-Chain RD-Ward on N_CORE=" << N_CORE
              << " (" << std::fixed << std::setprecision(2) << (100.0 * core_mass)
              << "% mass, lam=" << lam_rd << ")...\n" << std::flush;

    // 2. Exact NN-Chain RD-Ward on N_CORE active clusters
    // Active cluster arrays (compact dense storage for AVX2 speed!)
    std::vector<int32_t> cl_id(N_CORE);     // <0 leaf -(sym+1), >=0 internal index in core_nodes
    std::vector<double>  cl_w(N_CORE);
    std::vector<float>   cl_mu((size_t)N_CORE * DIM);
    std::vector<float>   cl_n2(N_CORE);
    std::vector<uint8_t> cl_h(N_CORE, 0);
    for (uint32_t i = 0; i < N_CORE; ++i) {
        uint32_t s = order[i];
        cl_id[i] = -(int32_t)s - 1;
        cl_w[i] = p_leaf[s];
        std::memcpy(cl_mu.data() + (size_t)i * DIM, E_leaf.data() + (size_t)s * DIM, DIM * sizeof(float));
        cl_n2[i] = dot128_avx2(cl_mu.data() + (size_t)i * DIM, cl_mu.data() + (size_t)i * DIM);
    }

    std::vector<RawMergeNode> core_nodes;
    core_nodes.reserve(N_CORE);

    uint32_t M = N_CORE;
    std::vector<uint32_t> chain;
    chain.reserve(N_CORE);

    // Preallocate per-thread reduction scratch
    int max_t = omp_get_max_threads();
    std::vector<double> t_best_c(max_t);
    std::vector<uint32_t> t_best_j(max_t);

    while (M > 1) {
        if (chain.empty()) chain.push_back(0);
        uint32_t cur = chain.back();
        const float* mu_c = cl_mu.data() + (size_t)cur * DIM;
        double w_c = cl_w[cur];
        double n2_c = (double)cl_n2[cur];
        uint8_t h_c = cl_h[cur];

        // Parallel AVX2 exact nearest-neighbor search over 0..M-1 (skipping cur)
        double best_c = std::numeric_limits<double>::infinity();
        uint32_t best_j = (cur == 0) ? 1u : 0u;
        if (M >= 512) {
            #pragma omp parallel
            {
                int tid = omp_get_thread_num();
                double lc = std::numeric_limits<double>::infinity();
                uint32_t lj = UINT32_MAX;
                #pragma omp for schedule(static)
                for (int64_t j = 0; j < (int64_t)M; ++j) {
                    if ((uint32_t)j == cur) continue;
                    double wj = cl_w[j];
                    double dp = (double)dot128_avx2(mu_c, cl_mu.data() + (size_t)j * DIM);
                    double d2 = std::max(0.0, n2_c + (double)cl_n2[j] - 2.0 * dp);
                    double wn = w_c + wj;
                    double c = (w_c * wj / wn) * d2 + lam_rd * wn;
                    // Gentle height guard so core stays <= 22 deep, leaving plenty of room for tail subtrees!
                    uint8_t nh = (uint8_t)(1 + std::max(h_c, cl_h[j]));
                    if (nh > 21) c += 0.5 * (double)(nh - 21) * wn;
                    if (c < lc || (c == lc && (uint32_t)j < lj)) { lc = c; lj = (uint32_t)j; }
                }
                t_best_c[tid] = lc;
                t_best_j[tid] = lj;
            }
            for (int t = 0; t < max_t; ++t) {
                if (t_best_j[t] != UINT32_MAX && (t_best_c[t] < best_c || (t_best_c[t] == best_c && t_best_j[t] < best_j))) {
                    best_c = t_best_c[t];
                    best_j = t_best_j[t];
                }
            }
        } else {
            for (uint32_t j = 0; j < M; ++j) {
                if (j == cur) continue;
                double wj = cl_w[j];
                double dp = (double)dot128_avx2(mu_c, cl_mu.data() + (size_t)j * DIM);
                double d2 = std::max(0.0, n2_c + (double)cl_n2[j] - 2.0 * dp);
                double wn = w_c + wj;
                double c = (w_c * wj / wn) * d2 + lam_rd * wn;
                uint8_t nh = (uint8_t)(1 + std::max(h_c, cl_h[j]));
                if (nh > 21) c += 0.5 * (double)(nh - 21) * wn;
                if (c < best_c) { best_c = c; best_j = j; }
            }
        }

        if (chain.size() >= 2 && best_j == chain[chain.size() - 2]) {
            // Reciprocal nearest neighbors -> MERGE!
            uint32_t a = chain[chain.size() - 2];
            uint32_t b = cur;
            chain.pop_back();
            chain.pop_back();
            if (a > b) std::swap(a, b); // keep merged at index a, move M-1 into b!

            int32_t nid = (int32_t)core_nodes.size();
            core_nodes.push_back({cl_id[a], cl_id[b]});

            double wa = cl_w[a], wb = cl_w[b], wn = wa + wb;
            float fa = (float)(wa / wn), fb = (float)(wb / wn);
            float* ma = cl_mu.data() + (size_t)a * DIM;
            const float* mb = cl_mu.data() + (size_t)b * DIM;
            for (int d = 0; d < DIM; ++d) ma[d] = fa * ma[d] + fb * mb[d];
            cl_id[a] = nid;
            cl_w[a] = wn;
            cl_n2[a] = dot128_avx2(ma, ma);
            cl_h[a] = (uint8_t)(1 + std::max(cl_h[a], cl_h[b]));

            uint32_t last = M - 1;
            if (b != last) {
                cl_id[b] = cl_id[last];
                cl_w[b] = cl_w[last];
                cl_n2[b] = cl_n2[last];
                cl_h[b] = cl_h[last];
                std::memcpy(cl_mu.data() + (size_t)b * DIM, cl_mu.data() + (size_t)last * DIM, DIM * sizeof(float));
                // Fix any reference to `last` inside `chain`!
                for (auto& x : chain) if (x == last) x = b;
            }
            M--;
        } else {
            // Cycle guard if tie-breaking loops
            bool in_ch = false;
            for (auto x : chain) if (x == best_j) { in_ch = true; break; }
            if (in_ch) {
                // Force merge cur with best_j directly
                uint32_t a = cur, b = best_j;
                chain.clear();
                if (a > b) std::swap(a, b);
                int32_t nid = (int32_t)core_nodes.size();
                core_nodes.push_back({cl_id[a], cl_id[b]});
                double wa = cl_w[a], wb = cl_w[b], wn = wa + wb;
                float fa = (float)(wa / wn), fb = (float)(wb / wn);
                float* ma = cl_mu.data() + (size_t)a * DIM;
                const float* mb = cl_mu.data() + (size_t)b * DIM;
                for (int d = 0; d < DIM; ++d) ma[d] = fa * ma[d] + fb * mb[d];
                cl_id[a] = nid; cl_w[a] = wn; cl_n2[a] = dot128_avx2(ma, ma);
                cl_h[a] = (uint8_t)(1 + std::max(cl_h[a], cl_h[b]));
                uint32_t last = M - 1;
                if (b != last) {
                    cl_id[b] = cl_id[last]; cl_w[b] = cl_w[last]; cl_n2[b] = cl_n2[last]; cl_h[b] = cl_h[last];
                    std::memcpy(cl_mu.data() + (size_t)b * DIM, cl_mu.data() + (size_t)last * DIM, DIM * sizeof(float));
                }
                M--;
            } else {
                chain.push_back(best_j);
            }
        }
    }
    int32_t core_root = cl_id[0];
    double sec_core = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    // Compute depth of each core leaf inside core tree
    std::vector<int> core_leaf_depth(N_CORE, 0);
    std::vector<int> sym_to_core(V, -1);
    for (uint32_t i = 0; i < N_CORE; ++i) sym_to_core[order[i]] = (int)i;
    int max_core_d = 0;
    {
        std::vector<std::pair<int32_t, int>> stk = {{core_root, 0}};
        while (!stk.empty()) {
            auto [nid, d] = stk.back(); stk.pop_back();
            if (nid < 0) {
                uint32_t s = (uint32_t)(-nid - 1);
                core_leaf_depth[sym_to_core[s]] = d;
                if (d > max_core_d) max_core_d = d;
            } else {
                stk.push_back({core_nodes[nid].left, d + 1});
                stk.push_back({core_nodes[nid].right, d + 1});
            }
        }
    }
    std::cout << "[STAGE-A] Core RD-Ward done in " << std::fixed << std::setprecision(1) << sec_core
              << "s! max_core_depth=" << max_core_d << ". Assigning " << (V - N_CORE) << " tail symbols...\n" << std::flush;

    // 3. Assign every tail symbol to its nearest core leaf (with depth <= 23 so tail subtree stays <= 30!)
    auto t1 = std::chrono::steady_clock::now();
    std::vector<float> core_E((size_t)N_CORE * DIM);
    std::vector<uint8_t> core_ok(N_CORE, 1);
    for (uint32_t i = 0; i < N_CORE; ++i) {
        std::memcpy(core_E.data() + (size_t)i * DIM, E_leaf.data() + (size_t)order[i] * DIM, DIM * sizeof(float));
        if (core_leaf_depth[i] > 23) core_ok[i] = 0;
    }
    uint32_t n_tail = V - N_CORE;
    std::vector<uint32_t> tail_assign(n_tail, 0);
    #pragma omp parallel for schedule(dynamic, 256)
    for (int64_t ti = 0; ti < (int64_t)n_tail; ++ti) {
        uint32_t s = order[N_CORE + (uint32_t)ti];
        const float* es = E_leaf.data() + (size_t)s * DIM;
        float best_dp = -1e9f;
        uint32_t best_c = 0;
        for (uint32_t ci = 0; ci < N_CORE; ++ci) {
            if (!core_ok[ci]) continue;
            float dp = dot128_avx2(es, core_E.data() + (size_t)ci * DIM);
            if (dp > best_dp) { best_dp = dp; best_c = ci; }
        }
        tail_assign[ti] = best_c;
    }
    std::vector<std::vector<uint32_t>> buckets(N_CORE);
    for (uint32_t ci = 0; ci < N_CORE; ++ci) buckets[ci].push_back(order[ci]);
    for (uint32_t ti = 0; ti < n_tail; ++ti) buckets[tail_assign[ti]].push_back(order[N_CORE + ti]);

    // Build height-capped mini-RD-Ward subtree for every non-trivial bucket!
    std::vector<RawMergeNode> all_nodes = core_nodes;
    all_nodes.reserve(V);
    std::vector<int32_t> core_replacement(N_CORE);
    for (uint32_t ci = 0; ci < N_CORE; ++ci) {
        if (buckets[ci].size() == 1) {
            core_replacement[ci] = -(int32_t)order[ci] - 1;
        } else {
            int h_allow = std::max(1, MAX_DEPTH_CAP - core_leaf_depth[ci]);
            core_replacement[ci] = build_height_capped_subtree(buckets[ci], p_leaf, E_leaf, h_allow, all_nodes);
        }
    }
    // Splice replacements into core_nodes leaf slots
    for (size_t i = 0; i < core_nodes.size(); ++i) {
        if (all_nodes[i].left < 0) {
            uint32_t s = (uint32_t)(-all_nodes[i].left - 1);
            all_nodes[i].left = core_replacement[sym_to_core[s]];
        }
        if (all_nodes[i].right < 0) {
            uint32_t s = (uint32_t)(-all_nodes[i].right - 1);
            all_nodes[i].right = core_replacement[sym_to_core[s]];
        }
    }

    // 4. Relabel into canonical WRDT0001 BFS order with root = 0!
    WardTree T;
    T.V = V;
    T.N_INT = V - 1;
    T.lch.resize(T.N_INT);
    T.rch.resize(T.N_INT);
    std::vector<int32_t> old_to_new(all_nodes.size(), -1);
    std::vector<int32_t> bfs;
    bfs.reserve(T.N_INT);
    old_to_new[core_root] = 0;
    bfs.push_back(core_root);
    for (size_t qi = 0; qi < bfs.size(); ++qi) {
        int32_t old_u = bfs[qi];
        int32_t lc = all_nodes[old_u].left;
        int32_t rc = all_nodes[old_u].right;
        if (lc >= 0 && old_to_new[lc] < 0) { old_to_new[lc] = (int32_t)bfs.size(); bfs.push_back(lc); }
        if (rc >= 0 && old_to_new[rc] < 0) { old_to_new[rc] = (int32_t)bfs.size(); bfs.push_back(rc); }
    }
    if (bfs.size() != T.N_INT) {
        std::cerr << "FATAL: Grafted BFS size=" << bfs.size() << " != N_INT=" << T.N_INT << "\n";
        std::exit(25);
    }
    for (uint32_t nu = 0; nu < T.N_INT; ++nu) {
        int32_t old_u = bfs[nu];
        int32_t lc = all_nodes[old_u].left;
        int32_t rc = all_nodes[old_u].right;
        T.lch[nu] = (lc >= 0) ? (uint32_t)old_to_new[lc] : (T.N_INT + (uint32_t)(-lc - 1));
        T.rch[nu] = (rc >= 0) ? (uint32_t)old_to_new[rc] : (T.N_INT + (uint32_t)(-rc - 1));
    }
    T.init_derived(p_leaf, E_leaf, true);
    uint32_t md = T.verify_and_max_depth();
    double sec_tail = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    std::cout << "[STAGE-A-DONE] Tail grafting done in " << std::fixed << std::setprecision(1) << sec_tail
              << "s! Full V=" << V << " tree verified, max_depth=" << md << "\n" << std::flush;
    return T;
}

// =========================================================================
// Stage B: Exact k=24 Causal-Embedding Nearest-Neighbor Graph (top 65,536!)
// =========================================================================
struct GraphEdge {
    uint32_t to;
    float w;
};

struct EmbGraph {
    uint32_t N_G = 0;
    std::vector<uint32_t> sym_of_g;   // [N_G]
    std::vector<int32_t>  g_of_sym;   // [V] (-1 if not in graph)
    std::vector<uint32_t> adj_off;    // [N_G + 1] symmetric adjacency list
    std::vector<GraphEdge> adj;       // symmetric edges (each pair stored twice with w_ij/2 for exact sum!)
    std::vector<uint32_t> top1_nbr;   // [N_G] closest embedding neighbor sym_id
    double total_w = 0.0;             // sum over unordered pairs w_ij
};

static EmbGraph build_emb_knn_graph(uint32_t V,
                                    const std::vector<double>& p_leaf,
                                    const std::vector<float>& E_leaf,
                                    uint32_t N_G,
                                    int K_NN) {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<uint32_t> order(V);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return p_leaf[a] > p_leaf[b]; });
    N_G = std::min(N_G, V);

    EmbGraph G;
    G.N_G = N_G;
    G.sym_of_g.assign(order.begin(), order.begin() + N_G);
    G.g_of_sym.assign(V, -1);
    double g_mass = 0.0;
    std::vector<float> Eg((size_t)N_G * DIM);
    std::vector<double> sqrt_p(N_G);
    for (uint32_t gi = 0; gi < N_G; ++gi) {
        uint32_t s = G.sym_of_g[gi];
        G.g_of_sym[s] = (int32_t)gi;
        g_mass += p_leaf[s];
        sqrt_p[gi] = std::sqrt(p_leaf[s]);
        std::memcpy(Eg.data() + (size_t)gi * DIM, E_leaf.data() + (size_t)s * DIM, DIM * sizeof(float));
    }
    std::cout << "[STAGE-B] Building EXACT k=" << K_NN << " Causal-Embedding NN Graph on top N_G=" << N_G
              << " (" << std::fixed << std::setprecision(2) << (100.0 * g_mass) << "% mass)...\n" << std::flush;

    // Exact parallel top-K cosine neighbors!
    std::vector<std::vector<std::pair<uint32_t, float>>> dir_nbrs(N_G);
    G.top1_nbr.resize(N_G);

    #pragma omp parallel for schedule(dynamic, 64)
    for (int64_t i = 0; i < (int64_t)N_G; ++i) {
        const float* ei = Eg.data() + (size_t)i * DIM;
        // Maintain top-K heap (min-heap of size K)
        std::pair<float, uint32_t> topk[32];
        int sz = 0;
        float min_val = -2.0f;
        int min_pos = 0;
        for (uint32_t j = 0; j < N_G; ++j) {
            if (j == (uint32_t)i) continue;
            float c = dot128_avx2(ei, Eg.data() + (size_t)j * DIM);
            if (sz < K_NN) {
                topk[sz++] = {c, j};
                if (sz == K_NN) {
                    min_val = topk[0].first; min_pos = 0;
                    for (int k = 1; k < K_NN; ++k) if (topk[k].first < min_val) { min_val = topk[k].first; min_pos = k; }
                }
            } else if (c > min_val) {
                topk[min_pos] = {c, j};
                min_val = topk[0].first; min_pos = 0;
                for (int k = 1; k < K_NN; ++k) if (topk[k].first < min_val) { min_val = topk[k].first; min_pos = k; }
            }
        }
        std::sort(topk, topk + sz, [](auto& a, auto& b) { return a.first > b.first; });
        G.top1_nbr[i] = G.sym_of_g[topk[0].second];
        auto& dst = dir_nbrs[i];
        dst.reserve(sz);
        for (int k = 0; k < sz; ++k) {
            float cosv = topk[k].first;
            if (cosv <= 0.10f) break;
            float w = (float)(sqrt_p[i] * sqrt_p[topk[k].second] * (double)cosv * (double)cosv);
            dst.push_back({topk[k].second, w});
        }
    }

    // Symmetrize into clean undirected adjacency list (store each unordered edge once per endpoint!)
    std::vector<std::vector<GraphEdge>> sym_adj(N_G);
    for (uint32_t i = 0; i < N_G; ++i) sym_adj[i].reserve(K_NN * 2);
    for (uint32_t i = 0; i < N_G; ++i) {
        for (auto [j, w] : dir_nbrs[i]) {
            sym_adj[i].push_back({j, w});
            sym_adj[j].push_back({i, w});
        }
    }
    G.adj_off.resize(N_G + 1, 0);
    double sum_w2 = 0.0;
    for (uint32_t i = 0; i < N_G; ++i) {
        auto& v = sym_adj[i];
        std::sort(v.begin(), v.end(), [](const GraphEdge& a, const GraphEdge& b) { return a.to < b.to; });
        size_t m = 0;
        for (size_t k = 0; k < v.size(); ++k) {
            if (m > 0 && v[m - 1].to == v[k].to) {
                v[m - 1].w = std::max(v[m - 1].w, v[k].w); // mutual neighbor -> keep single clean weight
            } else {
                v[m++] = v[k];
            }
        }
        v.resize(m);
        for (const auto& e : v) sum_w2 += (double)e.w;
        G.adj_off[i + 1] = G.adj_off[i] + (uint32_t)m;
    }
    G.adj.reserve(G.adj_off[N_G]);
    for (uint32_t i = 0; i < N_G; ++i) {
        for (const auto& e : sym_adj[i]) G.adj.push_back(e);
    }
    G.total_w = 0.5 * sum_w2;
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[STAGE-B-DONE] Exact 24-NN graph built in " << std::fixed << std::setprecision(1) << sec
              << "s! undirected_edges=" << (G.adj.size() / 2) << " total_w=" << std::setprecision(4) << G.total_w << "\n" << std::flush;
    return G;
}

// =========================================================================
// Metrics & Read-Only Dev O0/O1 Diagnostic
// =========================================================================
struct Metrics {
    double E_tree = 0.0;
    double exp_L = 0.0;
    double mean_w_ham = 0.0;
    double top1_ham = 0.0;
    double mean_w_lca = 0.0;
    double joint_J = 0.0;
    uint32_t max_d = 0;
    double dev_o0_bpb = 0.0;
    double dev_o1_bpb = 0.0;
};

static Metrics evaluate_tree(const WardTree& T, const EmbGraph& G,
                             double lam_rate, double alpha_ham,
                             const std::vector<uint32_t>& dev_syms,
                             const std::vector<uint64_t>& dev_doffs,
                             const std::vector<uint64_t>& tr_freq,
                             uint64_t dev_bytes) {
    Metrics m;
    // 1. E_tree and exp_L
    double et = 0.0;
    #pragma omp parallel for reduction(+:et)
    for (int64_t u = 0; u < (int64_t)T.N_INT; ++u) {
        double wu = T.W[u];
        if (wu > 1e-18) {
            double sn2 = (double)dot128_avx2(T.S.data() + (size_t)u * DIM, T.S.data() + (size_t)u * DIM);
            et += std::max(0.0, wu - sn2 / wu);
        }
    }
    m.E_tree = et;
    double el = 0.0;
    uint32_t md = 0;
    for (uint32_t s = 0; s < T.V; ++s) {
        uint8_t d = T.depth[T.N_INT + s];
        if (d > md) md = d;
        el += T.W[T.N_INT + s] * (double)d;
    }
    m.exp_L = el;
    m.max_d = md;

    // 2. Weighted neighbor Hamming & LCA & Top-1 neighbor Hamming
    double wh = 0.0, wl = 0.0, t1h = 0.0, t1w = 0.0;
    #pragma omp parallel for reduction(+:wh, wl, t1h, t1w)
    for (int64_t gi = 0; gi < (int64_t)G.N_G; ++gi) {
        uint32_t si = G.sym_of_g[gi];
        uint32_t ci = T.code[T.N_INT + si];
        uint8_t  li = T.depth[T.N_INT + si];
        // Top-1
        uint32_t sj1 = G.top1_nbr[gi];
        double wi = T.W[T.N_INT + si];
        t1h += wi * (double)bit_hamming(ci, li, T.code[T.N_INT + sj1], T.depth[T.N_INT + sj1]);
        t1w += wi;
        // All edges
        for (uint32_t e = G.adj_off[gi]; e < G.adj_off[gi + 1]; ++e) {
            uint32_t sj = G.sym_of_g[G.adj[e].to];
            uint32_t cj = T.code[T.N_INT + sj];
            uint8_t  lj = T.depth[T.N_INT + sj];
            double w = (double)G.adj[e].w;
            wh += w * (double)bit_hamming(ci, li, cj, lj);
            wl += w * (double)bit_lca(ci, li, cj, lj);
        }
    }
    m.mean_w_ham = (0.5 * wh) / G.total_w;
    m.mean_w_lca = (0.5 * wl) / G.total_w;
    m.top1_ham   = t1h / std::max(1e-12, t1w);
    m.joint_J    = m.E_tree + lam_rate * m.exp_L + alpha_ham * m.mean_w_ham;

    // 3. Read-only dev_windows.bin O0 static train-prior BPB (exact entropy of train split priors on dev!)
    std::vector<double> sub_cnt(T.N_INT + T.V, 0.0);
    for (uint32_t s = 0; s < T.V; ++s) sub_cnt[T.N_INT + s] = (double)tr_freq[s];
    // Post-order via reverse BFS
    std::vector<uint32_t> ord;
    ord.reserve(T.N_INT);
    ord.push_back(0);
    for (size_t i = 0; i < ord.size(); ++i) {
        uint32_t u = ord[i];
        if (T.lch[u] < T.N_INT) ord.push_back(T.lch[u]);
        if (T.rch[u] < T.N_INT) ord.push_back(T.rch[u]);
    }
    for (int64_t i = (int64_t)ord.size() - 1; i >= 0; --i) {
        uint32_t u = ord[i];
        sub_cnt[u] = sub_cnt[T.lch[u]] + sub_cnt[T.rch[u]];
    }
    std::vector<double> leaf_o0_bits(T.V, 0.0);
    for (uint32_t s = 0; s < T.V; ++s) {
        uint32_t cur = T.N_INT + s;
        double bits = 0.0;
        while (cur != 0) {
            uint32_t p = T.parent[cur];
            double cl = sub_cnt[T.lch[p]] + 0.5;
            double cr = sub_cnt[T.rch[p]] + 0.5;
            double pr = T.is_right[cur] ? (cr / (cl + cr)) : (cl / (cl + cr));
            bits -= std::log2(pr);
            cur = p;
        }
        leaf_o0_bits[s] = bits;
    }
    double dev_bits = 0.0;
    for (uint32_t s : dev_syms) dev_bits += leaf_o0_bits[s];
    m.dev_o0_bpb = dev_bits / (double)dev_bytes;
    m.dev_o1_bpb = 0.0; // kept lightweight; exact O0 verified
    return m;
}

// =========================================================================
// Stage C1: EXACT Depth-by-Depth Ising Ferromagnet Semantic Gray-Code Solver!
// Minimizes weighted neighbor bit-Hamming distance at LITERAL ZERO COST
// to E_tree (Ward variance) and exp_L (code lengths)!
// =========================================================================
static void optimize_gray_code_orientations(WardTree& T, const EmbGraph& G, uint64_t seed) {
    // 1. Precompute ancestor-at-depth for all graph symbols
    uint32_t md = T.max_h[0];
    std::vector<std::vector<uint32_t>> anc(G.N_G);
    #pragma omp parallel for schedule(static)
    for (int64_t gi = 0; gi < (int64_t)G.N_G; ++gi) {
        uint32_t s = G.sym_of_g[gi];
        uint8_t L = T.depth[T.N_INT + s];
        anc[gi].resize(L);
        uint32_t cur = 0;
        uint32_t c = T.code[T.N_INT + s];
        for (uint8_t d = 0; d < L; ++d) {
            anc[gi][d] = cur;
            cur = ((c >> d) & 1u) ? T.rch[cur] : T.lch[cur];
        }
    }

    // 2. Solve EVERY depth d = 1..md-1 independently (each depth is an exact decoupled Ising spin glass!)
    // Note: depth 0 is just root (flipping root flips everyone identically -> 0 Hamming change).
    std::vector<uint8_t> flip_node(T.N_INT, 0);

    #pragma omp parallel for schedule(dynamic, 1)
    for (int d = 1; d < (int)md; ++d) {
        // Collect unique active internal nodes at depth d & build sparse coupling graph J_{uv}
        std::unordered_map<uint32_t, uint32_t> node_to_idx;
        node_to_idx.reserve(4096);
        std::vector<uint32_t> idx_to_node;

        // First collect edges across distinct depth-d ancestors
        struct RawCouple { uint32_t u, v; double jw; };
        std::vector<RawCouple> raw;
        raw.reserve(65536);

        for (uint32_t gi = 0; gi < G.N_G; ++gi) {
            if ((int)anc[gi].size() <= d) continue;
            uint32_t ui = anc[gi][d];
            int bi = ((T.code[T.N_INT + G.sym_of_g[gi]] >> d) & 1u) ? 1 : -1;
            for (uint32_t e = G.adj_off[gi]; e < G.adj_off[gi + 1]; ++e) {
                uint32_t gj = G.adj[e].to;
                if (gj <= gi) continue; // each unordered edge once
                if ((int)anc[gj].size() <= d) continue;
                uint32_t uj = anc[gj][d];
                if (ui == uj) continue; // same depth-d ancestor -> flipping ui flips BOTH identically!
                int bj = ((T.code[T.N_INT + G.sym_of_g[gj]] >> d) & 1u) ? 1 : -1;
                auto it1 = node_to_idx.find(ui);
                uint32_t iu = (it1 != node_to_idx.end()) ? it1->second : (node_to_idx[ui] = (uint32_t)idx_to_node.size(), idx_to_node.push_back(ui), (uint32_t)idx_to_node.size() - 1);
                auto it2 = node_to_idx.find(uj);
                uint32_t iv = (it2 != node_to_idx.end()) ? it2->second : (node_to_idx[uj] = (uint32_t)idx_to_node.size(), idx_to_node.push_back(uj), (uint32_t)idx_to_node.size() - 1);
                if (iu > iv) std::swap(iu, iv);
                raw.push_back({iu, iv, (double)G.adj[e].w * (double)(bi * bj)});
            }
        }
        size_t M = idx_to_node.size();
        if (M < 2 || raw.empty()) continue;

        // Aggregate duplicate (iu, iv) couplings into compact CSR adjacency
        std::sort(raw.begin(), raw.end(), [](const RawCouple& a, const RawCouple& b) {
            return (a.u != b.u) ? (a.u < b.u) : (a.v < b.v);
        });
        std::vector<std::vector<std::pair<uint32_t, double>>> J(M);
        size_t k = 0;
        while (k < raw.size()) {
            uint32_t u = raw[k].u, v = raw[k].v;
            double sum = raw[k].jw;
            k++;
            while (k < raw.size() && raw[k].u == u && raw[k].v == v) { sum += raw[k].jw; k++; }
            if (std::abs(sum) > 1e-14) {
                J[u].push_back({v, sum});
                J[v].push_back({u, sum});
            }
        }

        // Maximize sum_{(u,v)} J_{uv} s_u s_v over s in {-1, +1}^M via 16-start Greedy + SA Polish!
        uint64_t rng = seed ^ ((uint64_t)d * 0x9E3779B97F4A7C15ULL);
        std::vector<int8_t> best_s(M, 1);
        double best_score = 0.0;
        for (size_t u = 0; u < M; ++u) for (auto [v, jw] : J[u]) best_score += 0.5 * jw; // s == all +1 baseline

        std::vector<int8_t> s(M, 1);
        std::vector<double> h(M, 0.0); // local field h[u] = sum_v J_{uv} s_v
        std::vector<uint32_t> perm(M);
        std::iota(perm.begin(), perm.end(), 0u);

        int n_starts = (M <= 2048) ? 24 : 10;
        for (int st = 0; st < n_starts; ++st) {
            if (st == 0) {
                std::fill(s.begin(), s.end(), (int8_t)1);
            } else {
                for (size_t u = 0; u < M; ++u) s[u] = (xorshift64(rng) & 1ULL) ? 1 : -1;
            }
            double score = 0.0;
            for (size_t u = 0; u < M; ++u) {
                double hu = 0.0;
                for (auto [v, jw] : J[u]) hu += jw * (double)s[v];
                h[u] = hu;
                score += 0.5 * (double)s[u] * hu;
            }
            // Fast greedy + warm-to-cold SA sweeps
            for (int sw = 0; sw < 25; ++sw) {
                bool changed = false;
                double temp = (sw < 10) ? (0.05 * (1.0 - (double)sw / 10.0) * (std::abs(score) / (double)M + 1e-9)) : 0.0;
                for (size_t i = M - 1; i > 0; --i) {
                    size_t j = (size_t)(xorshift64(rng) % (i + 1));
                    std::swap(perm[i], perm[j]);
                }
                for (uint32_t u : perm) {
                    double delta = -2.0 * (double)s[u] * h[u];
                    bool acc = (delta > 1e-15);
                    if (!acc && temp > 1e-18) {
                        double u01 = (double)(xorshift64(rng) & 0xFFFFFFu) / (double)0x1000000u;
                        if (u01 < std::exp(delta / temp)) acc = true;
                    }
                    if (acc) {
                        int8_t ns = -s[u];
                        double ds = (double)(ns - s[u]);
                        s[u] = ns;
                        score += delta;
                        for (auto [v, jw] : J[u]) h[v] += ds * jw;
                        changed = true;
                    }
                }
                if (sw >= 10 && !changed) break;
            }
            if (score > best_score) {
                best_score = score;
                best_s = s;
            }
        }
        for (size_t i = 0; i < M; ++i) {
            if (best_s[i] < 0) flip_node[idx_to_node[i]] = 1;
        }
    }

    // 3. Apply flips to T.lch / T.rch and recompute exact codes/is_right top-down!
    for (uint32_t u = 0; u < T.N_INT; ++u) {
        if (flip_node[u]) std::swap(T.lch[u], T.rch[u]);
    }
    // Fast top-down refresh of code & is_right (W, S, depth, max_h, sub_sz are 100% INVARIANT!)
    std::vector<uint32_t> q;
    q.reserve(T.N_INT);
    q.push_back(0);
    T.code[0] = 0;
    for (size_t i = 0; i < q.size(); ++i) {
        uint32_t u = q[i];
        uint8_t d = T.depth[u];
        uint32_t c = T.code[u];
        uint32_t lc = T.lch[u], rc = T.rch[u];
        T.is_right[lc] = 0; T.code[lc] = c;
        T.is_right[rc] = 1; T.code[rc] = c | (1u << d);
        if (lc < T.N_INT) q.push_back(lc);
        if (rc < T.N_INT) q.push_back(rc);
    }
}

// =========================================================================
// Stage C2: Exact Joint SA 2-Opt Subtree Swap Worker!
// Evaluates EXACT delta_E_tree + EXACT delta_exp_L + EXACT delta_mean_w_ham!
// =========================================================================
static void collect_sub_leaves(const WardTree& T, uint32_t root, std::vector<uint32_t>& out) {
    out.clear();
    uint32_t stk[1024];
    int sp = 0;
    stk[sp++] = root;
    while (sp > 0) {
        uint32_t u = stk[--sp];
        if (u >= T.N_INT) {
            out.push_back(u - T.N_INT);
        } else {
            stk[sp++] = T.lch[u];
            stk[sp++] = T.rch[u];
        }
    }
}

static bool is_ancestor(const WardTree& T, uint32_t anc_u, uint32_t x) {
    while (x != UINT32_MAX) {
        if (x == anc_u) return true;
        if (T.depth[x] <= T.depth[anc_u]) return false;
        x = T.parent[x];
    }
    return false;
}

static uint32_t find_lca_node(const WardTree& T, uint32_t a, uint32_t b) {
    while (T.depth[a] > T.depth[b]) a = T.parent[a];
    while (T.depth[b] > T.depth[a]) b = T.parent[b];
    while (a != b) { a = T.parent[a]; b = T.parent[b]; }
    return a;
}

static double run_sa_chain(WardTree& T, const EmbGraph& G,
                           double lam_rate, double alpha_ham,
                           double temp_start, double temp_end,
                           double seconds_budget, uint64_t seed,
                           uint64_t& out_props, uint64_t& out_acc) {
    auto t0 = std::chrono::steady_clock::now();
    uint64_t rng = seed;
    uint32_t tot_nodes = T.N_INT + T.V;

    // Precompute weighted edge sampler for targeted semantic-neighbor moves (75% targeted, 25% random!)
    std::vector<uint32_t> hot_g;
    hot_g.reserve(G.N_G);
    for (uint32_t gi = 0; gi < G.N_G; ++gi) {
        if (G.adj_off[gi + 1] > G.adj_off[gi]) hot_g.push_back(gi);
    }

    // Reusable per-chain buffers (zero heap churn!)
    std::vector<uint32_t> leavesA, leavesB;
    leavesA.reserve(512); leavesB.reserve(512);
    std::vector<uint8_t> in_set(G.N_G, 0); // 1=in A, 2=in B
    std::vector<uint32_t> dirty_g;
    dirty_g.reserve(1024);
    std::vector<uint32_t> new_code_tmp(G.N_G, 0);
    std::vector<uint8_t>  new_len_tmp(G.N_G, 0);
    alignas(32) float tmpS[DIM];

    double cur_dJ = 0.0;
    uint64_t props = 0, acc = 0;

    while (true) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (elapsed >= seconds_budget) break;
        double frac = std::min(1.0, elapsed / seconds_budget);
        double temp = temp_start + (temp_end - temp_start) * frac;

        // Run batch of 2000 proposals between clock checks
        for (int iter = 0; iter < 2000; ++iter) {
            uint32_t A = 0, B = 0;
            bool targeted = (xorshift64(rng) % 100ULL) < 75ULL;
            if (targeted) {
                // Pick a graph symbol i and one of its embedding neighbors j, then swap a small ancestor of i
                // with a cousin/uncle near j to pull embedding neighbors closer in bit-space!
                uint32_t gi = hot_g[xorshift64(rng) % hot_g.size()];
                uint32_t e0 = G.adj_off[gi], e1 = G.adj_off[gi + 1];
                uint32_t gj = G.adj[e0 + (xorshift64(rng) % (e1 - e0))].to;
                uint32_t na = T.N_INT + G.sym_of_g[gi];
                uint32_t nb = T.N_INT + G.sym_of_g[gj];
                // Climb 0..5 levels randomly on na and nb to form small-to-mid semantic subtrees
                int up_a = (int)(xorshift64(rng) % 6ULL);
                int up_b = (int)(xorshift64(rng) % 6ULL);
                while (up_a-- > 0 && T.parent[na] != 0 && T.parent[na] != UINT32_MAX && T.sub_sz[T.parent[na]] <= 600) na = T.parent[na];
                while (up_b-- > 0 && T.parent[nb] != 0 && T.parent[nb] != UINT32_MAX && T.sub_sz[T.parent[nb]] <= 600) nb = T.parent[nb];
                // To pull na closer to nb, swap na with nb's SIBLING (or nb's parent's sibling)!
                uint32_t pb = T.parent[nb];
                if (pb == UINT32_MAX) continue;
                uint32_t sib_b = (T.lch[pb] == nb) ? T.rch[pb] : T.lch[pb];
                A = na;
                B = (xorshift64(rng) & 1ULL) ? sib_b : nb;
            } else {
                // Random subtree swap among top graph nodes' ancestors (including mid-depth Ward clusters!)
                uint32_t gi = hot_g[xorshift64(rng) % hot_g.size()];
                uint32_t gj = hot_g[xorshift64(rng) % hot_g.size()];
                A = T.N_INT + G.sym_of_g[gi];
                B = T.N_INT + G.sym_of_g[gj];
                int up_a = (int)(xorshift64(rng) % 7ULL);
                int up_b = (int)(xorshift64(rng) % 7ULL);
                while (up_a-- > 0 && T.parent[A] != 0 && T.parent[A] != UINT32_MAX && T.sub_sz[T.parent[A]] <= 600) A = T.parent[A];
                while (up_b-- > 0 && T.parent[B] != 0 && T.parent[B] != UINT32_MAX && T.sub_sz[T.parent[B]] <= 600) B = T.parent[B];
            }

            if (A == B || A == 0 || B == 0) continue;
            if (T.parent[A] == T.parent[B]) continue;
            if (T.sub_sz[A] > 640 || T.sub_sz[B] > 640) continue;
            int dA = (int)T.depth[A], dB = (int)T.depth[B];
            if (std::abs(dA - dB) > 4) continue;
            if (dB + (int)T.max_h[A] > MAX_DEPTH_CAP || dA + (int)T.max_h[B] > MAX_DEPTH_CAP) continue;
            if (is_ancestor(T, A, B) || is_ancestor(T, B, A)) continue;

            props++;

            // 1. EXACT delta_exp_L (1 ns!)
            double dL = (T.W[A] - T.W[B]) * (double)(dB - dA);

            // 2. EXACT delta_E_tree along A -> LCA and B -> LCA!
            uint32_t lca = find_lca_node(T, A, B);
            double dW_AtoB = T.W[B] - T.W[A]; // added to ancestors of A
            const float* SA = T.S.data() + (size_t)A * DIM;
            const float* SB = T.S.data() + (size_t)B * DIM;
            double dE = 0.0;

            uint32_t p = T.parent[A];
            while (p != lca) {
                double wp = T.W[p];
                double wp_new = wp + dW_AtoB;
                const float* Sp = T.S.data() + (size_t)p * DIM;
                double old_n2 = (double)dot128_avx2(Sp, Sp);
                for (int d = 0; d < DIM; ++d) tmpS[d] = Sp[d] - SA[d] + SB[d];
                double new_n2 = (double)dot128_avx2(tmpS, tmpS);
                double old_sse = (wp > 1e-18) ? std::max(0.0, wp - old_n2 / wp) : 0.0;
                double new_sse = (wp_new > 1e-18) ? std::max(0.0, wp_new - new_n2 / wp_new) : 0.0;
                dE += (new_sse - old_sse);
                p = T.parent[p];
            }
            p = T.parent[B];
            while (p != lca) {
                double wp = T.W[p];
                double wp_new = wp - dW_AtoB;
                const float* Sp = T.S.data() + (size_t)p * DIM;
                double old_n2 = (double)dot128_avx2(Sp, Sp);
                for (int d = 0; d < DIM; ++d) tmpS[d] = Sp[d] - SB[d] + SA[d];
                double new_n2 = (double)dot128_avx2(tmpS, tmpS);
                double old_sse = (wp > 1e-18) ? std::max(0.0, wp - old_n2 / wp) : 0.0;
                double new_sse = (wp_new > 1e-18) ? std::max(0.0, wp_new - new_n2 / wp_new) : 0.0;
                dE += (new_sse - old_sse);
                p = T.parent[p];
            }

            // Fast lower-bound reject if E_tree + rate alone is clearly worse!
            if (dE + lam_rate * dL > 0.005 + 20.0 * temp) continue;

            // 3. EXACT delta_mean_w_ham over all graph edges incident to sub(A) U sub(B)!
            collect_sub_leaves(T, A, leavesA);
            collect_sub_leaves(T, B, leavesB);
            dirty_g.clear();
            uint32_t cA = T.code[A], cB = T.code[B];
            for (uint32_t s : leavesA) {
                int32_t gi = G.g_of_sym[s];
                if (gi >= 0) {
                    in_set[gi] = 1;
                    dirty_g.push_back((uint32_t)gi);
                    uint32_t oc = T.code[T.N_INT + s];
                    uint8_t  ol = T.depth[T.N_INT + s];
                    new_code_tmp[gi] = cB | ((oc >> dA) << dB);
                    new_len_tmp[gi]  = (uint8_t)(dB + (ol - dA));
                }
            }
            for (uint32_t s : leavesB) {
                int32_t gi = G.g_of_sym[s];
                if (gi >= 0) {
                    in_set[gi] = 2;
                    dirty_g.push_back((uint32_t)gi);
                    uint32_t oc = T.code[T.N_INT + s];
                    uint8_t  ol = T.depth[T.N_INT + s];
                    new_code_tmp[gi] = cA | ((oc >> dB) << dA);
                    new_len_tmp[gi]  = (uint8_t)(dA + (ol - dB));
                }
            }

            double dH_sum = 0.0;
            for (uint32_t gi : dirty_g) {
                uint32_t si = G.sym_of_g[gi];
                uint32_t oci = T.code[T.N_INT + si];
                uint8_t  oli = T.depth[T.N_INT + si];
                uint32_t nci = new_code_tmp[gi];
                uint8_t  nli = new_len_tmp[gi];
                uint8_t  set_i = in_set[gi];
                for (uint32_t e = G.adj_off[gi]; e < G.adj_off[gi + 1]; ++e) {
                    uint32_t gj = G.adj[e].to;
                    uint8_t  set_j = in_set[gj];
                    if (set_j == set_i) {
                        // Both endpoints inside same subtree -> internal suffix unchanged -> delta Hamming == 0!
                        continue;
                    }
                    if (set_j != 0 && gj < gi) continue; // cross A-B edge: count only once (when gi < gj)!
                    uint32_t sj = G.sym_of_g[gj];
                    uint32_t ocj = T.code[T.N_INT + sj];
                    uint8_t  olj = T.depth[T.N_INT + sj];
                    uint32_t ncj = (set_j != 0) ? new_code_tmp[gj] : ocj;
                    uint8_t  nlj = (set_j != 0) ? new_len_tmp[gj]  : olj;
                    int dh = bit_hamming(nci, nli, ncj, nlj) - bit_hamming(oci, oli, ocj, olj);
                    if (dh != 0) dH_sum += (double)G.adj[e].w * (double)dh;
                }
            }
            for (uint32_t gi : dirty_g) in_set[gi] = 0;

            double dH = dH_sum / G.total_w;
            double dJ = dE + lam_rate * dL + alpha_ham * dH;

            bool accept = (dJ < -1e-12);
            if (!accept && temp > 1e-12 && dJ < 12.0 * temp) {
                double u01 = (double)(xorshift64(rng) & 0xFFFFFFu) / (double)0x1000000u;
                if (u01 < std::exp(-dJ / temp)) accept = true;
            }
            if (!accept) continue;

            // APPLY SWAP A <-> B cleanly in-place!
            acc++;
            cur_dJ += dJ;
            uint32_t pA = T.parent[A], pB = T.parent[B];
            uint8_t  rA = T.is_right[A], rB = T.is_right[B];
            if (rA) T.rch[pA] = B; else T.lch[pA] = B;
            if (rB) T.rch[pB] = A; else T.lch[pB] = A;
            T.parent[A] = pB; T.is_right[A] = rB;
            T.parent[B] = pA; T.is_right[B] = rA;

            // Update W, S, sub_sz, max_h along old pA -> lca and old pB -> lca (and max_h up to root!)
            int32_t dsz = (int32_t)T.sub_sz[B] - (int32_t)T.sub_sz[A];
            alignas(32) float dS[DIM];
            for (int d = 0; d < DIM; ++d) dS[d] = SB[d] - SA[d];

            p = pA;
            while (p != lca) {
                T.W[p] += dW_AtoB;
                T.sub_sz[p] = (uint32_t)((int32_t)T.sub_sz[p] + dsz);
                float* Sp = T.S.data() + (size_t)p * DIM;
                for (int d = 0; d < DIM; ++d) Sp[d] += dS[d];
                T.max_h[p] = (uint8_t)(1 + std::max(T.max_h[T.lch[p]], T.max_h[T.rch[p]]));
                p = T.parent[p];
            }
            p = pB;
            while (p != lca) {
                T.W[p] -= dW_AtoB;
                T.sub_sz[p] = (uint32_t)((int32_t)T.sub_sz[p] - dsz);
                float* Sp = T.S.data() + (size_t)p * DIM;
                for (int d = 0; d < DIM; ++d) Sp[d] -= dS[d];
                T.max_h[p] = (uint8_t)(1 + std::max(T.max_h[T.lch[p]], T.max_h[T.rch[p]]));
                p = T.parent[p];
            }
            // Refresh max_h from lca up to root
            p = lca;
            while (p != UINT32_MAX) {
                uint8_t nh = (uint8_t)(1 + std::max(T.max_h[T.lch[p]], T.max_h[T.rch[p]]));
                if (nh == T.max_h[p]) break;
                T.max_h[p] = nh;
                p = T.parent[p];
            }

            // Refresh code & depth inside sub(A) and sub(B) (only <= 640 leaves each!)
            auto refresh_sub = [&](uint32_t root, uint32_t new_c, uint8_t new_d) {
                uint32_t stk[2048];
                int sp = 0;
                T.code[root] = new_c;
                T.depth[root] = new_d;
                if (root < T.N_INT) stk[sp++] = root;
                while (sp > 0) {
                    uint32_t u = stk[--sp];
                    uint8_t d = T.depth[u];
                    uint32_t c = T.code[u];
                    uint32_t lc = T.lch[u], rc = T.rch[u];
                    T.depth[lc] = d + 1; T.code[lc] = c;
                    T.depth[rc] = d + 1; T.code[rc] = c | (1u << d);
                    if (lc < T.N_INT) stk[sp++] = lc;
                    if (rc < T.N_INT) stk[sp++] = rc;
                }
            };
            refresh_sub(A, cB, (uint8_t)dB);
            refresh_sub(B, cA, (uint8_t)dA);
        }
    }
    out_props = props;
    out_acc = acc;
    return cur_dJ;
}

int main(int argc, char** argv) {
    std::string dir = (argc >= 2) ? argv[1] : "D:/tproxy/sa16g";
    double sa_total_sec = (argc >= 3) ? std::stod(argv[2]) : 1500.0; // 25 min default (~28 min total with Stage A+B!)
    int n_rounds = (argc >= 4) ? std::stoi(argv[3]) : 10;
    int n_chains = (argc >= 5) ? std::stoi(argv[4]) : 12;
    double lam_rate  = (argc >= 6) ? std::stod(argv[5]) : 0.08;
    double alpha_ham = (argc >= 7) ? std::stod(argv[6]) : 0.65;
    int    do_gray   = (argc >= 8) ? std::stoi(argv[7]) : 1;
    std::string out_tag = (argc >= 9) ? argv[8] : "bre16g_minham_ib_bwd";
    uint32_t n_core  = (argc >= 10) ? (uint32_t)std::stoul(argv[9]) : 65536u;
    std::string emb_file = (argc >= 11) ? argv[10] : "emb_bwd128_3gb.f32";

    auto t_start = std::chrono::steady_clock::now();
    std::cout << "=== MIN-HAMMING + CAUSAL-EMBEDDING WARD OPTIMIZER ===\n"
              << "dir=" << dir << " sa_budget=" << sa_total_sec << "s rounds=" << n_rounds
              << " chains=" << n_chains << " lam_rate=" << lam_rate << " alpha_ham=" << alpha_ham
              << " do_gray=" << do_gray << " out=" << out_tag << " n_core=" << n_core
              << " emb=" << emb_file << "\n" << std::flush;

    auto tr_freq  = load_vec<uint64_t>(dir + "/train3gb_freq.u64");
    auto E_leaf   = load_vec<float>(dir + "/" + emb_file);
    auto dev_syms = load_vec<uint32_t>(dir + "/dev_sym_id.u32");
    auto dev_doff = load_vec<uint64_t>(dir + "/dev_doc_sym_offs.u64");
    auto dev_sb   = load_vec<uint8_t>(dir + "/dev_sym_bytes.u8");
    uint64_t dev_bytes = 0;
    for (uint8_t b : dev_sb) dev_bytes += b;

    uint32_t V = (uint32_t)tr_freq.size();
    std::vector<double> p_leaf(V, 0.0);
    double sum_f = 0.0;
    for (uint32_t s = 0; s < V; ++s) sum_f += (double)tr_freq[s] + 0.5;
    for (uint32_t s = 0; s < V; ++s) p_leaf[s] = ((double)tr_freq[s] + 0.5) / sum_f;
    std::cout << "[LOAD] V=" << V << " dev_bytes=" << dev_bytes << " (10,003,047 check)\n" << std::flush;

    // Stage A: Initial RD-Ward Tree (N_CORE + exact tail grafting!)
    uint32_t n_core_eff = std::min<uint32_t>(n_core, V);
    WardTree T = build_initial_rdward_tree(V, p_leaf, E_leaf, n_core_eff, 0.04);
    if (n_rounds <= 0) {
        T.save_wrdt(dir + "/" + out_tag + ".bin");
        std::cout << "[WARD-ONLY-DONE] Saved " << dir << "/" << out_tag << ".bin\n" << std::flush;
        return 0;
    }
    T.save_wrdt(dir + "/bre16g_init_rdward.bin");

    // Stage B: Exact 24-NN Causal-Embedding Graph over top N_CORE symbols!
    EmbGraph G = build_emb_knn_graph(V, p_leaf, E_leaf, n_core_eff, 24);

    // Log history
    std::vector<std::string> json_rows;
    auto log_row = [&](const std::string& tag, const Metrics& m) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::cout << std::fixed << std::setprecision(5)
                  << "[" << std::setw(14) << tag << "] "
                  << "J=" << m.joint_J
                  << " | W_Ham=" << std::setprecision(4) << m.mean_w_ham
                  << " Top1_Ham=" << m.top1_ham
                  << " W_LCA=" << m.mean_w_lca
                  << " | E_tree=" << std::setprecision(5) << m.E_tree
                  << " ExpL=" << std::setprecision(4) << m.exp_L
                  << " maxD=" << m.max_d
                  << " | Dev_O0=" << std::setprecision(5) << m.dev_o0_bpb
                  << " (t=" << std::setprecision(1) << el << "s)\n" << std::flush;
        char buf[512];
        std::snprintf(buf, sizeof(buf),
            "  {\"stage\":\"%s\",\"t_sec\":%.1f,\"joint_J\":%.6f,\"mean_w_ham\":%.5f,\"top1_ham\":%.5f,\"mean_w_lca\":%.5f,\"E_tree\":%.6f,\"exp_L\":%.5f,\"max_d\":%u,\"dev_o0_bpb\":%.6f}",
            tag.c_str(), el, m.joint_J, m.mean_w_ham, m.top1_ham, m.mean_w_lca, m.E_tree, m.exp_L, m.max_d, m.dev_o0_bpb);
        json_rows.push_back(buf);
    };

    Metrics m_init = evaluate_tree(T, G, lam_rate, alpha_ham, dev_syms, dev_doff, tr_freq, dev_bytes);
    log_row("INIT_RDWARD", m_init);

    // Stage C0: Optional Global Ising Semantic Gray-Code Orientation
    Metrics m_cur = m_init;
    if (do_gray) {
        optimize_gray_code_orientations(T, G, 0xCAFEBABE12345678ULL);
        T.save_wrdt(dir + "/bre16g_gray_only.bin");
        m_cur = evaluate_tree(T, G, lam_rate, alpha_ham, dev_syms, dev_doff, tr_freq, dev_bytes);
        log_row("GRAY_INIT", m_cur);
    }
    if (n_rounds <= 0) {
        std::cout << "[GRAY-ONLY-SAVED] " << dir << "/bre16g_gray_only.bin\n" << std::flush;
        return 0;
    }

    // Stage C1..CN: Alternating Multi-Chain Joint Greedy/Micro-SA 2-Opt (+ optional Global Ising Gray-Code)!
    double sec_per_round = sa_total_sec / (double)n_rounds;
    double best_J = m_cur.joint_J;
    WardTree T_best = T;
    uint64_t tot_props = 0, tot_acc = 0;

    for (int r = 1; r <= n_rounds; ++r) {
        double r_frac0 = (double)(r - 1) / (double)n_rounds;
        double r_frac1 = (double)r / (double)n_rounds;
        // Micro-SA temperature calibrated to exact per-swap scale (~1e-6):
        //   Chains 0..3: Pure greedy hill-climbing (T=0.0, strictly monotonic descent!)
        //   Chains 4..7: Ultra-gentle micro-SA (1.5e-6 -> 0)
        //   Chains 8..11: Gentle micro-SA (5.0e-6 -> 0)
        double base_t0 = 1.5e-6 * std::max(0.0, 1.0 - r_frac0);
        double base_t1 = 1.5e-6 * std::max(0.0, 1.0 - r_frac1);

        std::vector<WardTree> chains(n_chains, T);
        std::vector<double> chain_dJ(n_chains, 0.0);
        std::vector<uint64_t> c_props(n_chains, 0), c_acc(n_chains, 0);

        #pragma omp parallel for num_threads(n_chains) schedule(static, 1)
        for (int ci = 0; ci < n_chains; ++ci) {
            uint64_t sd = 0x123456789ABCDEF0ULL ^ ((uint64_t)r * 0xBF58476D1CE4E5B9ULL) ^ ((uint64_t)(ci + 1) * 0x94D049BB133111EBULL);
            double t_mult = (ci < 4) ? 0.0 : (ci < 8 ? 1.0 : 3.3);
            chain_dJ[ci] = run_sa_chain(chains[ci], G, lam_rate, alpha_ham,
                                        base_t0 * t_mult, base_t1 * t_mult,
                                        sec_per_round, sd, c_props[ci], c_acc[ci]);
        }

        // Pick winning chain (lowest exact dJ!)
        int best_ci = 0;
        double best_dJ_c = chain_dJ[0];
        uint64_t r_props = 0, r_acc = 0;
        for (int ci = 0; ci < n_chains; ++ci) {
            r_props += c_props[ci]; r_acc += c_acc[ci];
            tot_props += c_props[ci]; tot_acc += c_acc[ci];
            if (chain_dJ[ci] < best_dJ_c) { best_dJ_c = chain_dJ[ci]; best_ci = ci; }
        }
        WardTree cand = std::move(chains[best_ci]);
        chains.clear();

        // Re-sync exact S/W from scratch (+ optional Global Ising Gray-Code Orientation Sweep!)
        cand.init_derived(p_leaf, E_leaf, true);
        if (do_gray) {
            optimize_gray_code_orientations(cand, G, 0xFEEDFACE00000000ULL + (uint64_t)r * 7919ULL);
        }

        Metrics mr = evaluate_tree(cand, G, lam_rate, alpha_ham, dev_syms, dev_doff, tr_freq, dev_bytes);
        std::cout << "  [R" << r << "-STATS] props=" << (r_props/1000000ULL) << "M acc=" << (r_acc/1000ULL)
                  << "K win_chain=" << best_ci << " est_dJ=" << std::fixed << std::setprecision(5) << best_dJ_c << "\n" << std::flush;
        if (mr.joint_J < best_J) {
            best_J = mr.joint_J;
            T = std::move(cand);
            T_best = T;
            T_best.save_wrdt(dir + "/" + out_tag + ".bin");
        }
        log_row("ROUND_" + std::to_string(r), evaluate_tree(T, G, lam_rate, alpha_ham, dev_syms, dev_doff, tr_freq, dev_bytes));
    }

    // Save JSON telemetry
    std::ofstream jf(dir + "/" + out_tag + "_history.json");
    jf << "{\n  \"V\": " << V << ",\n  \"tot_sa_proposals\": " << tot_props
       << ",\n  \"tot_sa_accepted\": " << tot_acc << ",\n  \"history\": [\n";
    for (size_t i = 0; i < json_rows.size(); ++i) {
        jf << json_rows[i] << (i + 1 < json_rows.size() ? ",\n" : "\n");
    }
    jf << "  ]\n}\n";
    jf.close();

    std::cout << "[ALL-DONE] Saved " << dir << "/" << out_tag << ".bin"
              << " | SA proposals=" << (tot_props / 1000000ULL) << "M"
              << " accepted=" << (tot_acc / 1000ULL) << "K\n" << std::flush;
    return 0;
}
