#!/usr/bin/env python3
"""
Smoke Test B2: Declustered Extreme Value Theory on Haar U(N) & zeta(1/2 + it)
Strictly follows PREREGISTRATION.md (creative-diffusion GPD + Ferro-Segers extremal index + KS vs Gumbel).
"""
import json
import subprocess
import time
import numpy as np
from scipy import stats

import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ZETA_BIN = os.path.join(BASE_DIR, "smoke_b2_zeta")


def sample_haar_un_maxima(N, n_matrices=12000, n_grid=128, seed=42):
    """Exact Mezzadri Haar U(N) eigenvalues -> log |det(I - e^{-i theta} U)| on [0, 2pi)."""
    rng = np.random.default_rng(seed + N * 100)
    # Process in memory-safe batches of 2000 matrices (< 40 MB RAM!)
    batch = 2000
    thetas = np.linspace(0.0, 2.0 * np.pi, n_grid, endpoint=False)  # (G,)
    all_maxima = []
    sample_trajs = []

    for start in range(0, n_matrices, batch):
        b = min(batch, n_matrices - start)
        Z = (rng.standard_normal((b, N, N)) + 1j * rng.standard_normal((b, N, N))) / np.sqrt(2.0)
        Q, R = np.linalg.qr(Z)
        diag = np.diagonal(R, axis1=-2, axis2=-1)
        ph = diag / np.abs(diag)
        U = Q * ph[:, None, :]
        eigvals = np.linalg.eigvals(U)  # (b, N) on unit circle
        angles = np.angle(eigvals)  # (b, N)
        # diff: (b, N, G)
        diff = angles[:, :, None] - thetas[None, None, :]
        # |1 - e^{i diff}| = 2 |sin(diff / 2)|
        vals = np.sum(np.log(np.maximum(1e-12, 2.0 * np.abs(np.sin(0.5 * diff)))), axis=1)  # (b, G)
        all_maxima.append(np.max(vals, axis=1))
        if len(sample_trajs) < 2:
            sample_trajs.append(vals)

    trajs = np.vstack(sample_trajs)  # (4000, G) for extremal-index & declustered GPD
    maxima = np.concatenate(all_maxima)  # (n_matrices,)
    return maxima, trajs


def ferro_segers_extremal_index(series_1d, quantile=0.95):
    """Ferro & Segers (2003) intervals estimator of extremal index theta in (0, 1]."""
    u = np.quantile(series_1d, quantile)
    exc = np.flatnonzero(series_1d > u)
    n_exc = len(exc)
    if n_exc < 10:
        return 1.0, u, np.array([])
    T_i = np.diff(exc)
    if np.max(T_i) <= 2:
        theta = 2.0 * (np.sum(T_i) ** 2) / ((n_exc - 1) * np.sum(T_i ** 2))
    else:
        theta = 2.0 * (np.sum(T_i - 1.0) ** 2) / ((n_exc - 1) * np.sum((T_i - 1.0) * (T_i - 2.0)))
    theta = float(np.clip(theta, 0.01, 1.0))

    # Runs declustering with run length r = ceil(1 / theta) + 1
    run_gap = max(2, int(np.ceil(1.0 / theta)) + 1)
    clusters = []
    cur_max = series_1d[exc[0]]
    for k in range(1, n_exc):
        if exc[k] - exc[k - 1] <= run_gap:
            if series_1d[exc[k]] > cur_max:
                cur_max = series_1d[exc[k]]
        else:
            clusters.append(cur_max)
            cur_max = series_1d[exc[k]]
    clusters.append(cur_max)
    return theta, float(u), np.array(clusters) - u


def fit_gpd_with_bootstrap(exceedances, n_boot=120, seed=7):
    """MLE Generalized Pareto fit (shape xi) + bootstrap 95% CI."""
    c_hat, _, scale_hat = stats.genpareto.fit(exceedances, floc=0.0)
    rng = np.random.default_rng(seed)
    boots = []
    n = len(exceedances)
    for _ in range(n_boot):
        sub = exceedances[rng.integers(0, n, size=n)]
        cb, _, _ = stats.genpareto.fit(sub, floc=0.0)
        boots.append(cb)
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    return float(c_hat), float(ci_lo), float(ci_hi), float(scale_hat)


def eval_zeta_blocks(T_start, n_blocks=6000, pts_per_block=64):
    proc = subprocess.run(
        [ZETA_BIN, str(T_start), str(n_blocks), str(pts_per_block)],
        capture_output=True,
        check=True,
    )
    arr = np.frombuffer(proc.stdout, dtype="<f8").reshape((n_blocks, pts_per_block))
    return np.max(arr, axis=1), arr


def main():
    t0 = time.time()
    report = {"cue_un": {}, "zeta": {}}

    print("=== Part 1: Haar U(N) Characteristic Polynomial Extremes ===")
    print(f"{'N':>4} | {'Wall N*ln2':>10} | {'ObsMax':>7} | {'ExtIdx theta':>12} | {'Declust GPD xi [95% CI]':>28} | {'GEV xi':>8}")
    print("-" * 82)
    cue_standardized = {}
    for N in (4, 6, 8, 12):
        maxima, trajs = sample_haar_un_maxima(N, n_matrices=12000, n_grid=128)
        theta_hat, u_thr, decl_exc = ferro_segers_extremal_index(trajs.ravel(), quantile=0.95)
        xi_gpd, lo, hi, _ = fit_gpd_with_bootstrap(decl_exc, n_boot=100, seed=N)
        # Note: in scipy.stats.genextreme, shape c = -xi_EVT!
        c_gev, loc_gev, scale_gev = stats.genextreme.fit(maxima)
        xi_gev = -float(c_gev)
        wall = N * np.log(2.0)
        obs_max = float(np.max(maxima))
        cue_standardized[N] = (maxima - np.mean(maxima)) / np.std(maxima)
        report["cue_un"][str(N)] = {
            "wall_N_ln2": round(wall, 3),
            "obs_max": round(obs_max, 3),
            "extremal_index_theta": round(theta_hat, 3),
            "gpd_xi": round(xi_gpd, 4),
            "gpd_ci95": [round(lo, 4), round(hi, 4)],
            "gev_xi": round(xi_gev, 4),
        }
        print(f"{N:>4} | {wall:>10.3f} | {obs_max:>7.3f} | {theta_hat:>12.3f} | {xi_gpd:>+7.3f} [{lo:>+6.3f}, {hi:>+6.3f}] | {xi_gev:>+8.3f}")

    print("\n=== Part 2: Critical Line log|zeta(1/2 + it)| Short-Interval Maxima ===")
    print(f"{'T_start':>9} | {'N_eff':>5} | {'ExtIdx':>7} | {'Declust GPD xi':>15} | {'KS(Gumbel)':>11} | {'KS(WeibullGEV)':>14} | {'KS(CUE N=4)':>12} | {'RelImpr%':>8}")
    print("-" * 98)
    for T_val, n_blk in [(1e5, 6000), (1e7, 6000), (1e8, 4000)]:
        N_eff = np.log(T_val / (2.0 * np.pi)) / (2.0 * np.pi)
        z_max, z_trajs = eval_zeta_blocks(T_val, n_blocks=n_blk, pts_per_block=64)
        theta_z, _, decl_exc_z = ferro_segers_extremal_index(z_trajs.ravel(), quantile=0.95)
        xi_z, lo_z, hi_z, _ = fit_gpd_with_bootstrap(decl_exc_z, n_boot=80, seed=int(np.log10(T_val)))

        # Fit 1: Pure i.i.d. Gumbel (xi = 0, right-skewed Gumbel_r)
        loc_g, scale_g = stats.gumbel_r.fit(z_max)
        ks_gumbel = float(stats.kstest(z_max, "gumbel_r", args=(loc_g, scale_g)).statistic)

        # Fit 2: Finite-scale Weibull-crossover GEV (train on first half, evaluate KS on held-out second half to prevent overfitting!)
        half = len(z_max) // 2
        z_train, z_test = z_max[:half], z_max[half:]
        loc_g_tr, scale_g_tr = stats.gumbel_r.fit(z_train)
        ks_gumbel_oos = float(stats.kstest(z_test, "gumbel_r", args=(loc_g_tr, scale_g_tr)).statistic)

        c_gev_tr, loc_gev_tr, scale_gev_tr = stats.genextreme.fit(z_train)
        ks_gev_oos = float(stats.kstest(z_test, "genextreme", args=(c_gev_tr, loc_gev_tr, scale_gev_tr)).statistic)

        # Fit 3: Standardized 2-sample KS against finite-N CUE U(4) (zero shape parameters!)
        z_std = (z_test - np.mean(z_train)) / np.std(z_train)
        ks_cue4 = float(stats.ks_2samp(z_std, cue_standardized[4]).statistic)

        rel_impr = (ks_gumbel_oos - ks_gev_oos) / ks_gumbel_oos * 100.0
        report["zeta"][f"{T_val:.0e}"] = {
            "N_eff": round(float(N_eff), 3),
            "extremal_index_theta": round(theta_z, 3),
            "gpd_xi": round(xi_z, 4),
            "gpd_ci95": [round(lo_z, 4), round(hi_z, 4)],
            "gev_xi_train": round(-float(c_gev_tr), 4),
            "ks_gumbel_oos": round(ks_gumbel_oos, 4),
            "ks_weibull_gev_oos": round(ks_gev_oos, 4),
            "ks_cue_N4_std": round(ks_cue4, 4),
            "rel_ks_improvement_pct": round(rel_impr, 1),
        }
        print(
            f"{T_val:>9.0e} | {N_eff:>5.2f} | {theta_z:>7.3f} | {xi_z:>+6.3f} [{lo_z:>+5.2f},{hi_z:>+5.2f}] | "
            f"{ks_gumbel_oos:>11.4f} | {ks_gev_oos:>14.4f} | {ks_cue4:>12.4f} | {rel_impr:>+7.1f}%"
        )

    report["elapsed_sec"] = round(time.time() - t0, 2)
    with open(os.path.join(BASE_DIR, "results_smoke_b2.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSmoke Test B2 completed in {report['elapsed_sec']}s")


if __name__ == "__main__":
    main()
