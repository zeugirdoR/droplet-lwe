// Branchless Constant-Time AVX2 C++17 Zero-Tail Discrete TOI Droplet Lattice Noise Sampler Benchmark
// Compares TOI_Droplet_AVX2_ConstTime against Gauss_Rejection_VarTime, Gauss_CDT_ConstTime,
// and NIST-style Centered Binomial CBD_eta at matched variance Var(e) in {2.0, 4.0, 10.0, 16.0}.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>
#include <x86intrin.h>

// Fast SplitMix64 / Xoshiro256** PRNG (simulating AES-CTR / SHAKE256 stream output in L1)
struct Xoshiro256 {
    uint64_t s[4];
    explicit Xoshiro256(uint64_t seed) {
        for (int i = 0; i < 4; ++i) {
            seed += 0x9e3779b97f4a7c15ULL;
            uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            s[i] = z ^ (z >> 31);
        }
    }
    inline uint64_t next() {
        const uint64_t result = __rolq(s[1] * 5ULL, 7) * 9ULL;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = __rolq(s[3], 45);
        return result;
    }
};

struct DistMetrics {
    int max_support;
    double R_horizon;
    double variance;
    double kl_to_gauss;
    double i_half_to_gauss;
    double renyi_r2_to_gauss;
};

// Calibrate R so Self-Dual TOI Droplet P(k) proportional to [1 - (k/R)^2]_+^2 has exact target variance
static double calibrate_droplet_R(double target_var) {
    auto var_at_R = [](double R) {
        int M = static_cast<int>(std::ceil(R)) + 1;
        double z = 0.0, m2 = 0.0;
        for (int k = -M; k <= M; ++k) {
            double u = static_cast<double>(k) / R;
            if (std::abs(u) < 1.0) {
                double w = (1.0 - u * u);
                w *= w;
                z += w;
                m2 += w * static_cast<double>(k * k);
            }
        }
        return m2 / z;
    };
    double lo = 1.05, hi = 40.0;
    for (int it = 0; it < 90; ++it) {
        double mid = 0.5 * (lo + hi);
        if (var_at_R(mid) < target_var) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

static std::vector<double> build_pmf_gauss(double sigma, int K) {
    std::vector<double> p(2 * K + 1, 0.0);
    double z = 0.0;
    for (int k = -K; k <= K; ++k) {
        double w = std::exp(-static_cast<double>(k * k) / (2.0 * sigma * sigma));
        p[k + K] = w;
        z += w;
    }
    for (double& x : p) x /= z;
    return p;
}

static std::vector<double> build_pmf_droplet(double R, int K) {
    std::vector<double> p(2 * K + 1, 0.0);
    double z = 0.0;
    for (int k = -K; k <= K; ++k) {
        double u = static_cast<double>(k) / R;
        if (std::abs(u) < 1.0) {
            double w = (1.0 - u * u);
            w *= w;
            p[k + K] = w;
            z += w;
        }
    }
    for (double& x : p) x /= z;
    return p;
}

static std::vector<double> build_pmf_cbd(int eta, int K) {
    std::vector<double> p(2 * K + 1, 0.0);
    double scale = std::ldexp(1.0, -2 * eta);
    for (int k = -eta; k <= eta; ++k) {
        // binom(2*eta, eta + k)
        long double c = 1.0L;
        int m = eta + k;
        for (int i = 1; i <= m; ++i) {
            c = c * static_cast<long double>(2 * eta - m + i) / static_cast<long double>(i);
        }
        if (std::abs(k) <= K) p[k + K] = static_cast<double>(c) * scale;
    }
    return p;
}

static DistMetrics compute_metrics(const std::vector<double>& P, const std::vector<double>& Q_gauss, int K, double R_val) {
    int max_sup = 0;
    double var = 0.0, kl = 0.0, bc = 0.0, r2_sum = 0.0;
    for (int k = -K; k <= K; ++k) {
        double pk = P[k + K];
        double qk = Q_gauss[k + K];
        if (pk > 0.0) {
            max_sup = std::max(max_sup, std::abs(k));
            var += pk * static_cast<double>(k * k);
            if (qk > 0.0) {
                kl += pk * std::log(pk / qk);
                r2_sum += (pk * pk) / qk;
            }
        }
        bc += std::sqrt(pk * qk);
    }
    return {
        max_sup,
        R_val,
        var,
        kl,
        4.0 * (1.0 - bc),
        std::log(r2_sum)
    };
}

// Exact N_terms-fold discrete convolution of symmetric integer PMF for decryption-failure tail Pr(|sum_{i=1}^h e_i| >= tau)
static std::vector<double> convolve_power(const std::vector<double>& base_pmf, int K_base, int n_fold, int& K_out) {
    std::vector<double> cur = {1.0};
    int cur_K = 0;
    std::vector<double> step_p(2 * K_base + 1);
    for (int i = 0; i < 2 * K_base + 1; ++i) step_p[i] = base_pmf[i];

    for (int step = 0; step < n_fold; ++step) {
        int next_K = cur_K + K_base;
        std::vector<double> nxt(2 * next_K + 1, 0.0);
        for (int a = -cur_K; a <= cur_K; ++a) {
            double pa = cur[a + cur_K];
            if (pa < 1e-30) continue;
            for (int b = -K_base; b <= K_base; ++b) {
                double pb = step_p[b + K_base];
                if (pb > 0.0) nxt[(a + b) + next_K] += pa * pb;
            }
        }
        cur.swap(nxt);
        cur_K = next_K;
    }
    K_out = cur_K;
    return cur;
}

// Build 63-bit unsigned cumulative threshold table (positive magnitude + sign or signed table)
static std::vector<uint64_t> build_cdt63(const std::vector<double>& pmf, int K, int max_sup, int& base_val) {
    base_val = -max_sup;
    int len = 2 * max_sup + 1;
    std::vector<uint64_t> cdt(len - 1, 0ULL);
    long double acc = 0.0L;
    const long double scale = static_cast<long double>(1ULL << 62) * 2.0L; // 2^63
    for (int idx = 0; idx < len - 1; ++idx) {
        int k = base_val + idx;
        acc += static_cast<long double>(pmf[k + K]);
        if (acc > 1.0L) acc = 1.0L;
        cdt[idx] = static_cast<uint64_t>(acc * scale);
    }
    return cdt;
}

int main() {
    std::ios::sync_with_stdio(false);
    const size_t N_SAMPLES = 1ULL << 24; // 16,777,216 samples per method per sigma
    const int N_BATCHES = 64;            // measure batch cycle std to detect variable-time jitter
    const size_t BATCH_SZ = N_SAMPLES / N_BATCHES;

    std::vector<double> target_vars = {2.0, 4.0, 10.0, 16.0};
    std::cout << "{\n  \"benchmarks\": [\n";

    for (size_t v_idx = 0; v_idx < target_vars.size(); ++v_idx) {
        double var_t = target_vars[v_idx];
        double sig = std::sqrt(var_t);
        int eta = static_cast<int>(std::llround(2.0 * var_t));
        int K_wide = std::max(60, static_cast<int>(std::ceil(14.0 * sig)));

        auto pmf_g = build_pmf_gauss(sig, K_wide);
        double R_drp = calibrate_droplet_R(var_t);
        auto pmf_d = build_pmf_droplet(R_drp, K_wide);
        auto pmf_c = build_pmf_cbd(eta, K_wide);

        auto met_d = compute_metrics(pmf_d, pmf_g, K_wide, R_drp);
        auto met_c = compute_metrics(pmf_c, pmf_g, K_wide, static_cast<double>(eta));

        // 10^{-12} tail cut support for Gauss CDT:
        int sup_g_cdt = 1;
        for (int k = 1; k <= K_wide; ++k) {
            if (pmf_g[k + K_wide] >= 5e-13) sup_g_cdt = k;
        }
        int base_d = 0, base_g = 0;
        auto cdt_d = build_cdt63(pmf_d, K_wide, met_d.max_support, base_d);
        auto cdt_g = build_cdt63(pmf_g, K_wide, sup_g_cdt, base_g);

        volatile int64_t sink = 0;

        // 1. Variable-time Discrete Gaussian Rejection Sampler
        Xoshiro256 rng1(1001 + v_idx);
        int bound_rej = static_cast<int>(std::ceil(8.0 * sig));
        uint64_t span_rej = static_cast<uint64_t>(2 * bound_rej + 1);
        std::vector<uint64_t> acc_prob(span_rej);
        for (int k = -bound_rej; k <= bound_rej; ++k) {
            double p_acc = std::exp(-static_cast<double>(k * k) / (2.0 * var_t));
            acc_prob[k + bound_rej] = static_cast<uint64_t>(p_acc * static_cast<double>(1ULL << 53));
        }
        std::vector<double> cyc_rej(N_BATCHES);
        int64_t acc_s1 = 0;
        for (int b = 0; b < N_BATCHES; ++b) {
            uint64_t c0 = __rdtsc();
            for (size_t i = 0; i < BATCH_SZ; ++i) {
                while (true) {
                    uint64_t r1 = rng1.next();
                    int cand = static_cast<int>(r1 % span_rej) - bound_rej;
                    uint64_t u53 = (rng1.next() >> 11);
                    if (u53 < acc_prob[cand + bound_rej]) {
                        acc_s1 += cand;
                        break;
                    }
                }
            }
            uint64_t c1 = __rdtsc();
            cyc_rej[b] = static_cast<double>(c1 - c0) / static_cast<double>(BATCH_SZ);
        }
        sink ^= acc_s1;

        // 2. Constant-Time Gaussian CDT (branchless scan over 2*sup_g_cdt thresholds)
        Xoshiro256 rng2(2002 + v_idx);
        std::vector<double> cyc_gcdt(N_BATCHES);
        int64_t acc_s2 = 0;
        const size_t g_len = cdt_g.size();
        for (int b = 0; b < N_BATCHES; ++b) {
            uint64_t c0 = __rdtsc();
            for (size_t i = 0; i < BATCH_SZ; ++i) {
                uint64_t u63 = rng2.next() >> 1;
                int64_t idx = 0;
                for (size_t t = 0; t < g_len; ++t) {
                    idx += static_cast<int64_t>(u63 >= cdt_g[t]);
                }
                acc_s2 += (base_g + idx);
            }
            uint64_t c1 = __rdtsc();
            cyc_gcdt[b] = static_cast<double>(c1 - c0) / static_cast<double>(BATCH_SZ);
        }
        sink ^= acc_s2;

        // 3. Constant-Time Bit-Sliced Centered Binomial CBD_eta
        Xoshiro256 rng3(3003 + v_idx);
        std::vector<double> cyc_cbd(N_BATCHES);
        int64_t acc_s3 = 0;
        for (int b = 0; b < N_BATCHES; ++b) {
            uint64_t c0 = __rdtsc();
            for (size_t i = 0; i < BATCH_SZ; ++i) {
                uint64_t r = rng3.next();
                uint64_t mask = (eta == 32) ? ~0ULL : ((1ULL << eta) - 1ULL);
                int a = __builtin_popcountll(r & mask);
                int b_bits = __builtin_popcountll((r >> eta) & mask);
                acc_s3 += (a - b_bits);
            }
            uint64_t c1 = __rdtsc();
            cyc_cbd[b] = static_cast<double>(c1 - c0) / static_cast<double>(BATCH_SZ);
        }
        sink ^= acc_s3;

        // 4. Branchless AVX2 Constant-Time Zero-Tail TOI Droplet Sampler (4 samples in parallel via _mm256_cmpgt_epi64)
        Xoshiro256 rng4(4004 + v_idx);
        std::vector<double> cyc_drp(N_BATCHES);
        int64_t acc_s4 = 0;
        const size_t d_len = cdt_d.size();
        const __m256i sign_flip = _mm256_set1_epi64x(static_cast<int64_t>(1ULL << 63));
        std::vector<__m256i> cdt_vec(d_len);
        for (size_t t = 0; t < d_len; ++t) {
            cdt_vec[t] = _mm256_xor_si256(_mm256_set1_epi64x(static_cast<int64_t>(cdt_d[t])), sign_flip);
        }
        const __m256i base_vec = _mm256_set1_epi64x(base_d);

        for (int b = 0; b < N_BATCHES; ++b) {
            uint64_t c0 = __rdtsc();
            __m256i sum_v = _mm256_setzero_si256();
            for (size_t i = 0; i < BATCH_SZ; i += 4) {
                __m256i u = _mm256_set_epi64x(
                    static_cast<int64_t>(rng4.next() >> 1),
                    static_cast<int64_t>(rng4.next() >> 1),
                    static_cast<int64_t>(rng4.next() >> 1),
                    static_cast<int64_t>(rng4.next() >> 1)
                );
                __m256i u_signed = _mm256_xor_si256(u, sign_flip);
                __m256i cnt = base_vec;
                for (size_t t = 0; t < d_len; ++t) {
                    // cmpgt returns -1 (0xFF..FF) if u_signed > cdt_vec[t] - 1; subtract -1 adds +1 branchlessly
                    __m256i gt = _mm256_cmpgt_epi64(u_signed, _mm256_sub_epi64(cdt_vec[t], _mm256_set1_epi64x(1)));
                    cnt = _mm256_sub_epi64(cnt, gt);
                }
                sum_v = _mm256_add_epi64(sum_v, cnt);
            }
            uint64_t c1 = __rdtsc();
            alignas(32) int64_t lanes[4];
            _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sum_v);
            acc_s4 += lanes[0] + lanes[1] + lanes[2] + lanes[3];
            cyc_drp[b] = static_cast<double>(c1 - c0) / static_cast<double>(BATCH_SZ);
        }
        sink ^= acc_s4;
        if (sink == 0x123456789ABCDEF0LL) std::cerr << sink;

        auto stats_vec = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            double med = v[v.size() / 2];
            double mean = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
            double sq = 0.0;
            for (double x : v) sq += (x - mean) * (x - mean);
            return std::make_pair(med, std::sqrt(sq / v.size()));
        };

        auto [med_rej, sd_rej] = stats_vec(cyc_rej);
        auto [med_gcdt, sd_gcdt] = stats_vec(cyc_gcdt);
        auto [med_cbd, sd_cbd] = stats_vec(cyc_cbd);
        auto [med_drp, sd_drp] = stats_vec(cyc_drp);

        // Exact 64-fold inner-product convolution Pr(|sum_{j=1}^{64} e_j| >= tau) (modeling weight-64 secret inner product!)
        int Kg = 0, Kd = 0, Kc = 0;
        auto conv_g = convolve_power(pmf_g, K_wide, 64, Kg);
        auto conv_d = convolve_power(pmf_d, K_wide, 64, Kd);
        auto conv_c = convolve_power(pmf_c, K_wide, 64, Kc);

        // Evaluate tail probability at tau_hard = 64 * met_d.max_support + 1 (where Droplet DFR == 0 EXACTLY!)
        // and at tau_mid = round(7.5 * sqrt(64 * var_t)) (~7.5 sigma tail)
        int tau_zero = 64 * met_d.max_support + 1;
        int tau_75sig = static_cast<int>(std::llround(7.5 * std::sqrt(64.0 * var_t)));
        auto tail_prob = [](const std::vector<double>& cv, int K_c, int tau) {
            double s = 0.0;
            for (int k = tau; k <= K_c; ++k) s += 2.0 * cv[k + K_c];
            return s;
        };

        double dfr_g_75 = tail_prob(conv_g, Kg, tau_75sig);
        double dfr_c_75 = tail_prob(conv_c, Kc, tau_75sig);
        double dfr_d_75 = tail_prob(conv_d, Kd, tau_75sig);
        double dfr_g_hard = tail_prob(conv_g, Kg, tau_zero);
        double dfr_c_hard = tail_prob(conv_c, Kc, tau_zero);

        std::cout << "    {\n"
                  << "      \"target_variance\": " << std::fixed << std::setprecision(2) << var_t << ",\n"
                  << "      \"sigma_e\": " << std::fixed << std::setprecision(4) << sig << ",\n"
                  << "      \"droplet_R\": " << std::fixed << std::setprecision(5) << met_d.R_horizon << ",\n"
                  << "      \"support_max_Droplet\": " << met_d.max_support << ",\n"
                  << "      \"support_max_CBD\": " << met_c.max_support << ",\n"
                  << "      \"support_max_GaussCDT_1e12\": " << sup_g_cdt << ",\n"
                  << "      \"KL_Droplet_nats\": " << std::scientific << std::setprecision(4) << met_d.kl_to_gauss << ",\n"
                  << "      \"KL_CBD_nats\": " << std::scientific << std::setprecision(4) << met_c.kl_to_gauss << ",\n"
                  << "      \"Renyi_R2_Droplet_nats\": " << std::scientific << std::setprecision(4) << met_d.renyi_r2_to_gauss << ",\n"
                  << "      \"Renyi_R2_CBD_nats\": " << std::scientific << std::setprecision(4) << met_c.renyi_r2_to_gauss << ",\n"
                  << "      \"cycles_per_sample\": {\n"
                  << "        \"Gauss_Rejection_VarTime\": " << std::fixed << std::setprecision(2) << med_rej << ",\n"
                  << "        \"Gauss_CDT_ConstTime\": " << std::fixed << std::setprecision(2) << med_gcdt << ",\n"
                  << "        \"CBD_ConstTime\": " << std::fixed << std::setprecision(2) << med_cbd << ",\n"
                  << "        \"TOI_Droplet_AVX2_ConstTime\": " << std::fixed << std::setprecision(2) << med_drp << "\n"
                  << "      },\n"
                  << "      \"batch_jitter_std_cycles\": {\n"
                  << "        \"Gauss_Rejection_VarTime\": " << std::fixed << std::setprecision(3) << sd_rej << ",\n"
                  << "        \"TOI_Droplet_AVX2_ConstTime\": " << std::fixed << std::setprecision(3) << sd_drp << "\n"
                  << "      },\n"
                  << "      \"conv64_dfr_7p5sigma\": {\n"
                  << "        \"tau\": " << tau_75sig << ",\n"
                  << "        \"Gauss\": " << std::scientific << std::setprecision(3) << dfr_g_75 << ",\n"
                  << "        \"CBD\": " << std::scientific << std::setprecision(3) << dfr_c_75 << ",\n"
                  << "        \"TOI_Droplet\": " << std::scientific << std::setprecision(3) << dfr_d_75 << "\n"
                  << "      },\n"
                  << "      \"conv64_dfr_at_droplet_wall\": {\n"
                  << "        \"tau_hard_wall\": " << tau_zero << ",\n"
                  << "        \"Gauss\": " << std::scientific << std::setprecision(3) << dfr_g_hard << ",\n"
                  << "        \"CBD\": " << std::scientific << std::setprecision(3) << dfr_c_hard << ",\n"
                  << "        \"TOI_Droplet\": 0.0\n"
                  << "      }\n"
                  << "    }" << (v_idx + 1 < target_vars.size() ? "," : "") << "\n";
    }
    std::cout << "  ]\n}\n";
    return 0;
}
