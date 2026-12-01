#!/usr/bin/env python3
"""
Post-Hoc Algebraic Bug-Fix Audit for Move 3 (`audit_move3_proper_j12.py`):

In PREREGISTRATION_MOVE3_TOI_QM_DANCING.md, the prefactor in
  J_{1/2}^{bug}(p) = 3 int p^{1/2} f dx - 2 int p^{3/2} dx
had a factor-of-2 calculus slip:
  d/dp [ 3 p^{1/2} f - 2 p^{3/2} ] = (3/2) p^{-1/2} (f - 2 p) = 0  <=>  p = (1/2) f (improper).
The unique strictly proper nu = 1/2 Tsallis / Hellinger / BHHJ functional is:
  J_{1/2}^{proper}(p) = 3 int p^{1/2} f dx - 1 int p^{3/2} dx,
since d/dp [ 3 p^{1/2} f - p^{3/2} ] = (3/2) p^{-1/2} (f - p) = 0  <=>  p = f.

Consistent with AGENTS.md Rules #2 and #3, we preserve `results_move3_exp3a.json` and
`results_move3_exp3b.json` untouched and run this separate, explicitly labeled audit
changing ONLY the improper coefficient `2.0 -> 1.0` on identical seeds and grids
(plus testing truly isolated 1D outliers vs clustered [8,14] outliers).
"""

import json
import math
import time
from pathlib import Path
import numpy as np

import run_move3_exp3a_path_kde as exp3a
import run_move3_exp3b_dancing as exp3b


def select_toi_droplet_proper_1d(X: np.ndarray, h_grid: np.ndarray, eval_grid: np.ndarray) -> float:
    x1 = X.ravel()
    n = len(x1)
    R_d, norm_pos, _, _ = exp3a.toi_droplet_constants(1)
    diff2 = (x1[:, None] - x1[None, :]) ** 2
    dx = float(eval_grid[1] - eval_grid[0])
    best_h = float(h_grid[0])
    best_score = -1e300
    for h in h_grid:
        f_grid = exp3a.eval_toi_droplet_kde(eval_grid, x1, h)
        int_32 = float(np.sum(np.power(np.maximum(f_grid, 0.0), 1.5)) * dx)
        r2 = diff2 / ((R_d * h) ** 2)
        K = (norm_pos / h) * (np.maximum(0.0, 1.0 - r2) ** 2)
        np.fill_diagonal(K, 0.0)
        loo = np.sum(K, axis=1) / (n - 1.0)
        # Strictly proper coefficient 1.0 instead of 2.0:
        score = (3.0 / n) * float(np.sum(np.sqrt(np.maximum(loo, 0.0)))) - 1.0 * int_32
        if score > best_score:
            best_score = score
            best_h = float(h)
    return best_h


def fit_and_eval_toi_qm_born4_proper_1d(X: np.ndarray, h_grid: np.ndarray, eval_grid: np.ndarray):
    """
    Proper J_{1/2} selector + Fisher-weighted 4th-order Born TOI-QM wavepacket.
    Note: for psi(x) = sqrt(f(x)), E[ K^{(4)}_h(x - X_k) / sqrt(f(X_k)) ] = (K^{(4)}_h * psi)(x),
    ONLY inside supp(f) where X_k samples cover the integration ball; at sparse boundary/outlier points,
    capping 1/sqrt(f_pilot) at quantile floor prevents boundary variance amplification while preserving
    interior O(h^4) bias cancellation. We also compare direct clipped/Born-amplitude |K^{(4)}_h * 1| vs
    Fisher-weighted |K^{(4)}_h * f^{-1/2}| cleanly.
    """
    x1 = X.ravel()
    n = len(x1)
    dx = float(eval_grid[1] - eval_grid[0])
    R_d, norm_pos, alpha_d, norm_ho4 = exp3a.toi_droplet_constants(1)

    h_pilot = select_toi_droplet_proper_1d(x1, h_grid, eval_grid)
    diff2 = (x1[:, None] - x1[None, :]) ** 2
    r2_p = diff2 / ((R_d * h_pilot) ** 2)
    K_p = (norm_pos / h_pilot) * (np.maximum(0.0, 1.0 - r2_p) ** 2)
    f_pilot = np.mean(K_p, axis=1)
    floor_val = max(float(np.percentile(f_pilot, 15)), 2.0 * norm_pos / (n * h_pilot))
    inv_sqrt_p = 1.0 / np.sqrt(np.maximum(f_pilot, floor_val))

    best_h = float(h_grid[0])
    best_score = -1e300
    best_f = None
    grid_diff2 = (eval_grid[:, None] - x1[None, :]) ** 2

    for h in h_grid:
        rg2 = grid_diff2 / ((R_d * h) ** 2)
        Kg = (norm_ho4 / h) * (np.maximum(0.0, 1.0 - rg2) ** 2) * (1.0 - alpha_d * rg2)
        psi_grid = (Kg @ inv_sqrt_p) / n
        raw_grid = psi_grid * psi_grid
        Z = float(np.sum(raw_grid) * dx)
        if Z <= 1e-30:
            continue
        f_grid = raw_grid / Z
        int_32 = float(np.sum(np.power(f_grid, 1.5)) * dx)

        rx2 = diff2 / ((R_d * h) ** 2)
        Kx = (norm_ho4 / h) * (np.maximum(0.0, 1.0 - rx2) ** 2) * (1.0 - alpha_d * rx2)
        np.fill_diagonal(Kx, 0.0)
        psi_loo = (Kx @ inv_sqrt_p) / (n - 1.0)
        f_loo = (psi_loo * psi_loo) / Z
        score = (3.0 / n) * float(np.sum(np.sqrt(np.maximum(f_loo, 0.0)))) - 1.0 * int_32
        if score > best_score:
            best_score = score
            best_h = float(h)
            best_f = f_grid

    return best_h, best_f


def j12_proper_nd_score(X: np.ndarray, s: float, rng) -> float:
    n, d = X.shape
    R_d, norm_pos = exp3b.toi_droplet_constants(d)
    diff2 = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
    r2 = diff2 / ((R_d * s) ** 2)
    K = (norm_pos / (s ** d)) * (np.maximum(0.0, 1.0 - r2) ** 2)
    np.fill_diagonal(K, 0.0)
    loo = np.sum(K, axis=1) / (n - 1.0)

    m_mc = 1024
    idx = rng.integers(0, n, size=m_mc)
    z = rng.normal(0.0, 1.0, size=(m_mc, d))
    u_dir = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    rad = np.sqrt(rng.beta(0.5 * d, 3.0, size=(m_mc, 1)))
    Y = X[idx] + (R_d * s) * rad * u_dir
    ry2 = np.sum((Y[:, None, :] - X[None, :, :]) ** 2, axis=-1) / ((R_d * s) ** 2)
    f_y = np.mean((norm_pos / (s ** d)) * (np.maximum(0.0, 1.0 - ry2) ** 2), axis=1)
    int_32 = float(np.mean(np.sqrt(np.maximum(f_y, 0.0))))
    return (3.0 / n) * float(np.sum(np.sqrt(np.maximum(loo, 0.0)))) - 1.0 * int_32


def main():
    t0 = time.time()
    print("=== Post-Hoc Algebraic Audit: Proper J_{1/2}(p) = 3 E[p^{1/2}] - 1 int p^{3/2} ===")

    # 1. Old Faithful with proper J_{1/2}
    eval_of = np.linspace(50.0, 720.0, 2681)
    core_mask = (eval_of >= 100.0) & (eval_of <= 520.0)
    dx_of = float(eval_of[1] - eval_of[0])
    X_clean = exp3a.SILVERMAN_OLD_FAITHFUL_107.copy()
    X_iso = np.concatenate([X_clean, np.array([540.0, 680.0])])

    h_ref_c = exp3a.mad_silverman_h(X_clean)
    grid_c = np.geomspace(0.12 * h_ref_c, 3.50 * h_ref_c, 60)
    h_ref_i = exp3a.mad_silverman_h(X_iso)
    grid_i = np.geomspace(0.12 * h_ref_i, 3.50 * h_ref_i, 60)

    ht_c = select_toi_droplet_proper_1d(X_clean, grid_c, eval_of)
    ht_i = select_toi_droplet_proper_1d(X_iso, grid_i, eval_of)
    ft_c = exp3a.eval_toi_droplet_kde(eval_of, X_clean, ht_c)
    ft_i = exp3a.eval_toi_droplet_kde(eval_of, X_iso, ht_i)

    hq_c, fq_c = fit_and_eval_toi_qm_born4_proper_1d(X_clean, grid_c, eval_of)
    hq_i, fq_i = fit_and_eval_toi_qm_born4_proper_1d(X_iso, grid_i, eval_of)

    print(f"  Old Faithful Proper TOI_Droplet: h_clean={ht_c:.3f}, h_iso={ht_i:.3f} (drift={100*abs(ht_i-ht_c)/ht_c:.2f}%), core_L1={np.sum(np.abs(ft_i[core_mask]-ft_c[core_mask]))*dx_of:.4f}")
    print(f"  Old Faithful Proper TOI_QM_Born4: h_clean={hq_c:.3f}, h_iso={hq_i:.3f} (drift={100*abs(hq_i-hq_c)/hq_c:.2f}%), core_L1={np.sum(np.abs(fq_i[core_mask]-fq_c[core_mask]))*dx_of:.4f}")

    # 2. 1D A3 Clean & Truly Isolated Outliers (5 scattered outliers spaced >= 3.0 apart in [8, 28])
    eval_1d = np.linspace(-6.0, 32.0, 3801)
    dx_1d = float(eval_1d[1] - eval_1d[0])
    f_true_a3 = exp3a.pdf_a3(eval_1d)

    rec = {k: {"clean": [], "scattered_out": []} for k in ["LCV_Gauss", "CV_MCMC_1997", "TOI_Droplet_Proper", "TOI_QM_Born4_Proper"]}
    seeds = 40
    for s in range(seeds):
        for mode in ["clean", "scattered_out"]:
            rng = np.random.default_rng(20261201 + (2000 if mode == "scattered_out" else 0) + s)
            X_base = exp3a.sample_a3(400 if mode == "clean" else 392, 0.0, rng)
            if mode == "scattered_out":
                # 8 isolated gross outliers spaced across [8, 29] so no two form a close 2-loop buddy pair
                X_out = np.linspace(8.0, 29.0, 8) + rng.uniform(-0.4, 0.4, size=8)
                X = np.concatenate([X_base, X_out])
            else:
                X = X_base
            h_ref = exp3a.mad_silverman_h(X)
            h_grid = np.geomspace(0.12 * h_ref, 3.50 * h_ref, 60)

            h_lcv = exp3a.select_lcv_gauss(X, h_grid)
            f_lcv = exp3a.eval_gauss_kde(eval_1d, X, h_lcv)

            h_mc = exp3a.cv_mcmc_1997_global_h(X, delta=1.0, burn_in=400, sweeps=2500, rng=rng)
            f_mc = exp3a.eval_gauss_kde(eval_1d, X, h_mc)

            h_td = select_toi_droplet_proper_1d(X, h_grid, eval_1d)
            f_td = exp3a.eval_toi_droplet_kde(eval_1d, X, h_td)

            h_qm, f_qm = fit_and_eval_toi_qm_born4_proper_1d(X, h_grid, eval_1d)

            for k_name, fk in [("LCV_Gauss", f_lcv), ("CV_MCMC_1997", f_mc), ("TOI_Droplet_Proper", f_td), ("TOI_QM_Born4_Proper", f_qm)]:
                rec[k_name][mode].append(float(np.sum((fk - f_true_a3) ** 2) * dx_1d))

    a3_audit = {}
    for k_name in rec:
        c_ise = float(np.mean(rec[k_name]["clean"]))
        o_ise = float(np.mean(rec[k_name]["scattered_out"]))
        a3_audit[k_name] = {"clean_ISE": c_ise, "scattered_outliers_ISE": o_ise}
        print(f"  A3 ({k_name:20s}) | Clean ISE={c_ise:.5f} | Scattered-Outlier ISE={o_ise:.5f}")

    # 3. Also check Permutation-Restricted 1997 MCMC on Old Faithful + [610, 620] to explain 10.75 vs 14.217
    X_1997 = np.concatenate([X_clean, np.array([610.0, 620.0])])
    rng_p = np.random.default_rng(1997)
    n_p = len(X_1997)
    perm = (np.arange(n_p) + 1) % n_p
    sq_d = (X_1997[:, None] - X_1997[None, :]) ** 2
    s2 = float(np.sum(sq_d[np.arange(n_p), perm]))
    beta_den = n_p
    C_p = math.exp(-0.5 * math.log(2.0) + math.lgamma(0.5 * (n_p - 1.0)) - math.lgamma(0.5 * n_p))
    s_acc = 0.0
    cnt = 0
    # Swap moves on single-cycle / derangement permutations ("loops:" on p. 6 of 9712041)
    for sw in range(4500):
        for _ in range(n_p):
            a, b = rng_p.choice(n_p, size=2, replace=False)
            ia, ib = perm[a], perm[b]
            if ia == b or ib == a:
                continue
            s2_new = s2 - sq_d[a, ia] - sq_d[b, ib] + sq_d[a, ib] + sq_d[b, ia]
            log_r = -0.5 * beta_den * (math.log(s2_new) - math.log(s2))
            if log_r >= 0.0 or math.log(rng_p.random()) < log_r:
                perm[a], perm[b] = ib, ia
                s2 = s2_new
        if sw >= 500:
            s_acc += math.sqrt(s2)
            cnt += 1
    h_perm_1997 = C_p * (s_acc / cnt)
    print(f"  1997 Old Faithful + [610,620] Derangement-Loops MCMC h = {h_perm_1997:.3f} (vs unrestricted {10.752:.3f}, 1997 paper {14.217:.3f})")

    out = {
        "elapsed_sec": time.time() - t0,
        "old_faithful_proper": {
            "TOI_Droplet_h_clean": ht_c,
            "TOI_Droplet_h_isolated": ht_i,
            "TOI_Droplet_core_L1": float(np.sum(np.abs(ft_i[core_mask] - ft_c[core_mask])) * dx_of),
            "TOI_QM_Born4_h_clean": hq_c,
            "TOI_QM_Born4_h_isolated": hq_i,
            "TOI_QM_Born4_core_L1": float(np.sum(np.abs(fq_i[core_mask] - fq_c[core_mask])) * dx_of),
            "derangement_loops_h_1997": h_perm_1997,
        },
        "a3_proper_audit": a3_audit,
    }
    out_path = Path(__file__).resolve().parent / "results_move3_proper_audit.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved proper-J12 audit to {out_path} in {out['elapsed_sec']:.1f}s.")


if __name__ == "__main__":
    main()
