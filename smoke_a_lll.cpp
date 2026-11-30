// Fast O(d)-per-swap LLL reducer (Cohen Algorithm 2.6.3 with periodic MGS refresh & __int128 basis).
// Exact C++17 drop-in port of smoke_a_lll.rs so LLL works out-of-the-box with g++ before rustup runs.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

using i128 = __int128_t;

static void full_mgs(
    const std::vector<std::vector<i128>>& basis,
    std::vector<std::vector<double>>& b_star,
    std::vector<std::vector<double>>& mu,
    std::vector<double>& b_norm
) {
    const size_t d = basis.size();
    for (size_t i = 0; i < d; ++i) {
        for (size_t l = 0; l < d; ++l) {
            b_star[i][l] = static_cast<double>(basis[i][l]);
        }
        for (size_t j = 0; j < i; ++j) {
            double dot = 0.0;
            for (size_t l = 0; l < d; ++l) {
                dot += b_star[i][l] * b_star[j][l];
            }
            double m = (b_norm[j] > 1e-12) ? (dot / b_norm[j]) : 0.0;
            mu[i][j] = m;
            for (size_t l = 0; l < d; ++l) {
                b_star[i][l] -= m * b_star[j][l];
            }
        }
        double sq = 0.0;
        for (size_t l = 0; l < d; ++l) {
            sq += b_star[i][l] * b_star[i][l];
        }
        b_norm[i] = sq;
    }
}

static inline void red(
    std::vector<std::vector<i128>>& basis,
    std::vector<std::vector<double>>& mu,
    size_t k,
    size_t l,
    size_t d
) {
    double q = std::round(mu[k][l]);
    if (std::abs(q) >= 1.0) {
        i128 q_int = static_cast<i128>(q);
        for (size_t col = 0; col < d; ++col) {
            basis[k][col] -= q_int * basis[l][col];
        }
        mu[k][l] -= q;
        for (size_t j = 0; j < l; ++j) {
            mu[k][j] -= q * mu[l][j];
        }
    }
}

static void lll_reduce(std::vector<std::vector<i128>>& basis, double delta) {
    const size_t d = basis.size();
    std::vector<std::vector<double>> b_star(d, std::vector<double>(d, 0.0));
    std::vector<std::vector<double>> mu(d, std::vector<double>(d, 0.0));
    std::vector<double> b_norm(d, 0.0);

    full_mgs(basis, b_star, mu, b_norm);

    size_t k = 1;
    size_t swaps = 0;

    while (k < d) {
        red(basis, mu, k, k - 1, d);
        double mu_kk1 = mu[k][k - 1];
        if (b_norm[k] < (delta - mu_kk1 * mu_kk1) * b_norm[k - 1]) {
            double b_new = b_norm[k] + mu_kk1 * mu_kk1 * b_norm[k - 1];
            if (b_new <= 1e-12) {
                full_mgs(basis, b_star, mu, b_norm);
                k = 1;
                continue;
            }
            double mu_new = mu_kk1 * b_norm[k - 1] / b_new;
            b_norm[k] = b_norm[k - 1] * b_norm[k] / b_new;
            b_norm[k - 1] = b_new;
            mu[k][k - 1] = mu_new;

            std::swap(basis[k], basis[k - 1]);
            for (size_t j = 0; j + 1 < k; ++j) {
                std::swap(mu[k - 1][j], mu[k][j]);
            }
            for (size_t i = k + 1; i < d; ++i) {
                double t = mu[i][k];
                mu[i][k] = mu[i][k - 1] - mu_kk1 * t;
                mu[i][k - 1] = t + mu_new * mu[i][k];
            }

            swaps += 1;
            if (swaps % 2500 == 0) {
                full_mgs(basis, b_star, mu, b_norm);
            }
            if (swaps > d * d * 25) {
                break;
            }
            if (k > 1) {
                k -= 1;
            }
        } else {
            for (size_t l = k - 1; l-- > 0;) {
                red(basis, mu, k, l, d);
            }
            k += 1;
        }
    }
}

int main() {
    std::ios::sync_with_stdio(false);
    uint64_t d64 = 0;
    if (!std::cin.read(reinterpret_cast<char*>(&d64), sizeof(uint64_t))) {
        return 0;
    }
    const size_t d = static_cast<size_t>(d64);
    std::vector<int64_t> buf(d * d);
    if (!std::cin.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(d * d * sizeof(int64_t)))) {
        return 1;
    }

    std::vector<std::vector<i128>> basis(d, std::vector<i128>(d));
    for (size_t i = 0; i < d; ++i) {
        for (size_t j = 0; j < d; ++j) {
            basis[i][j] = static_cast<i128>(buf[i * d + j]);
        }
    }

    lll_reduce(basis, 0.99);

    const i128 lo = static_cast<i128>(INT64_MIN);
    const i128 hi = static_cast<i128>(INT64_MAX);
    for (size_t i = 0; i < d; ++i) {
        for (size_t j = 0; j < d; ++j) {
            i128 v = std::clamp(basis[i][j], lo, hi);
            buf[i * d + j] = static_cast<int64_t>(v);
        }
    }
    std::cout.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(d * d * sizeof(int64_t)));
    return 0;
}
