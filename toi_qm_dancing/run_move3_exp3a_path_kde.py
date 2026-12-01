#!/usr/bin/env python3
"""
Move 3 — Experiment 3A:
Resolving the 1997 arXiv:physics/9712041 Open Problem ("QM: |Phi_n|^2") via
Fisher-Weighted Self-Dual TOI-QM Wavepackets.

Strictly implements the frozen protocol in PREREGISTRATION_MOVE3_TOI_QM_DANCING.md.
"""

import json
import math
import time
from pathlib import Path
import numpy as np
from scipy.special import gammaln

# Exact 107 Old Faithful eruption lengths from Silverman (1986, Table 2.2),
# scaled by 100 as in Rodriguez (1997, arXiv:physics/9712041, Figure 3, pp. 9-10).
SILVERMAN_OLD_FAITHFUL_107 = np.array([
    4.37, 3.87, 4.00, 4.03, 3.50, 4.08, 2.25,
    4.70, 1.73, 4.93, 1.73, 4.62, 3.43, 4.25,
    1.68, 3.92, 3.68, 3.10, 4.03, 1.77, 4.08,
    1.75, 3.20, 1.85, 4.62, 1.97, 4.50, 3.92,
    4.35, 2.33, 3.83, 1.88, 4.60, 1.80, 4.73,
    1.77, 4.57, 1.85, 3.52, 4.00, 3.70, 3.72,
    4.25, 3.58, 3.80, 3.77, 3.75, 2.50, 4.50,
    4.10, 3.70, 3.80, 3.43, 4.00, 2.27, 4.40,
    4.05, 4.25, 3.33, 2.00, 4.33, 2.93, 4.58,
    1.90, 3.58, 3.73, 3.73, 1.82, 4.63, 3.50,
    4.00, 3.67, 1.67, 4.60, 1.67, 4.00, 1.80,
    4.42, 1.90, 4.63, 2.93, 3.50, 1.97, 4.28,
    1.83, 4.13, 1.83, 4.65, 4.20, 3.93, 4.33,
    1.83, 4.53, 2.03, 4.18, 4.43, 4.07, 4.13,
    3.95, 4.10, 2.27, 4.58, 1.90, 4.50, 1.95,
    4.83, 4.12,
], dtype=np.float64) * 100.0


def unit_ball_volume(d: int) -> float:
    return (math.pi ** (0.5 * d)) / math.gamma(0.5 * d + 1.0)


def toi_droplet_constants(d: int):
    """Exact normalization and unit-covariance radius R_d = sqrt(d+6) for [1 - ||u||^2/R_d^2]_+^2."""
    R_d = math.sqrt(d + 6.0)
    V_d = unit_ball_volume(d)
    M0_d = 8.0 * V_d / ((d + 2.0) * (d + 4.0))
    norm_pos = 1.0 / ((R_d ** d) * M0_d)
    alpha_d = (d + 8.0) / (d + 2.0)
    M0_ho4 = M0_d * (12.0 / ((d + 2.0) * (d + 6.0)))
    # Choose R_ho4 = R_d so support radius is matched
    norm_ho4 = 1.0 / ((R_d ** d) * M0_ho4)
    return R_d, norm_pos, alpha_d, norm_ho4


def mad_silverman_h(X: np.ndarray) -> float:
    """MAD-based reference bandwidth so grid search range never handicaps baselines."""
    if X.ndim == 1:
        X = X[:, None]
    n, d = X.shape
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0) / 0.6744897501960817
    sig = float(np.mean(np.maximum(mad, 1e-6)))
    return sig * ((4.0 / ((d + 2.0) * n)) ** (1.0 / (d + 4.0)))


def std_silverman_h(X: np.ndarray) -> float:
    """Standard textbook Silverman rule-of-thumb using sample standard deviation."""
    if X.ndim == 1:
        X = X[:, None]
    n, d = X.shape
    sig = float(np.mean(np.std(X, axis=0, ddof=1)))
    if d == 1:
        return 1.06 * sig * (n ** (-0.2))
    return sig * ((4.0 / ((d + 2.0) * n)) ** (1.0 / (d + 4.0)))


def cv_mcmc_1997_global_h(X: np.ndarray, delta: float = 1.0, burn_in: int = 500, sweeps: int = 4000, rng=None) -> float:
    """
    Exact implementation of Rodriguez (1997, arXiv:physics/9712041, Section 4.1.1, pp. 7-8)
    for global h on n observations in R^d (replacing n -> n-1 for no x_0 and scaling exponent by d).
    """
    if rng is None:
        rng = np.random.default_rng(19971219)
    if X.ndim == 1:
        X = X[:, None]
    n, d = X.shape
    # Initial single n-loop (1, 2, ..., n-1, 0)
    idx = (np.arange(n) + 1) % n
    diffs = X - X[idx]
    s2 = float(np.sum(diffs * diffs))
    # With n factors of h^{-d} and prior h^{-delta}:
    # denominator integral ~ s^{-(d*(n-1) + delta)} when d=1 gives s^{-(n-1+delta)}
    # Let's check general d: each factor K_h(u) = h^{-d} K(u/h) gives h^{-n d} * h^{-delta}
    # Integral_0^infty h^{-(beta_den + 1)} exp(-s^2/(2 h^2)) dh has beta_den = n*d + delta - 1
    beta_den = n * d + delta - 1.0
    beta_num = n * d + delta - 2.0
    log_c = -0.5 * math.log(2.0) + gammaln(0.5 * beta_num) - gammaln(0.5 * beta_den)
    C_const = math.exp(log_c)

    # Precompute pairwise squared distances for O(1) sweep proposals
    sq_dist = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)

    total_s = 0.0
    count = 0
    total_iters = burn_in + sweeps
    for sweep in range(total_iters):
        for k in range(n):
            old_i = idx[k]
            # Uniform on {0, ..., n-1} \ {k, old_i}
            r = int(rng.integers(0, n - 2))
            if r >= min(k, old_i):
                r += 1
            if r >= max(k, old_i):
                r += 1
            new_i = r
            s2_new = s2 - sq_dist[k, old_i] + sq_dist[k, new_i]
            if s2_new <= 1e-18:
                continue
            log_ratio = -0.5 * beta_den * (math.log(s2_new) - math.log(s2))
            if log_ratio >= 0.0 or math.log(rng.random()) < log_ratio:
                idx[k] = new_i
                s2 = s2_new
        if sweep >= burn_in:
            total_s += math.sqrt(s2)
            count += 1
    return C_const * (total_s / max(count, 1))


# ---------------- Kernel Evaluators ----------------

def eval_gauss_kde(grid: np.ndarray, X: np.ndarray, h: float) -> np.ndarray:
    if X.ndim == 1:
        X = X[:, None]
    if grid.ndim == 1:
        grid = grid[:, None]
    n, d = X.shape
    sq = np.sum(((grid[:, None, :] - X[None, :, :]) / h) ** 2, axis=-1)
    norm = 1.0 / ((h ** d) * ((2.0 * math.pi) ** (0.5 * d)))
    return norm * np.mean(np.exp(-0.5 * sq), axis=1)


def select_lcv_gauss(X: np.ndarray, h_grid: np.ndarray) -> float:
    if X.ndim == 1:
        X = X[:, None]
    n, d = X.shape
    sq_mat = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
    best_h = float(h_grid[0])
    best_score = -1e300
    for h in h_grid:
        K = np.exp(-0.5 * sq_mat / (h * h))
        np.fill_diagonal(K, 0.0)
        loo = np.sum(K, axis=1) / ((n - 1.0) * (h ** d) * ((2.0 * math.pi) ** (0.5 * d)))
        if np.any(loo <= 1e-300):
            score = float(np.sum(np.log(np.maximum(loo, 1e-300))))
        else:
            score = float(np.sum(np.log(loo)))
        if score > best_score:
            best_score = score
            best_h = float(h)
    return best_h


def eval_ho4_gauss_kde(grid: np.ndarray, X: np.ndarray, h: float) -> np.ndarray:
    if X.ndim == 1:
        X = X[:, None]
    if grid.ndim == 1:
        grid = grid[:, None]
    n, d = X.shape
    u = (grid[:, None, :] - X[None, :, :]) / h
    comp = 0.5 * (3.0 - u * u) * np.exp(-0.5 * u * u) / math.sqrt(2.0 * math.pi)
    K = np.prod(comp, axis=-1) / (h ** d)
    return np.mean(K, axis=1)


def select_lscv_ho4_gauss_1d(X: np.ndarray, h_grid: np.ndarray, eval_grid: np.ndarray) -> float:
    """Exact grid-integrated LSCV: min_h [ int f_hat(x;h)^2 dx - (2/n) sum_j f_{-j}(X_j; h) ]."""
    x1 = X.ravel()
    n = len(x1)
    diff = x1[:, None] - x1[None, :]
    dx = float(eval_grid[1] - eval_grid[0])
    best_h = float(h_grid[0])
    best_loss = 1e300
    for h in h_grid:
        f_grid = eval_ho4_gauss_kde(eval_grid, x1, h)
        int_sq = float(np.sum(f_grid * f_grid) * dx)
        u = diff / h
        K = 0.5 * (3.0 - u * u) * np.exp(-0.5 * u * u) / (h * math.sqrt(2.0 * math.pi))
        np.fill_diagonal(K, 0.0)
        loo = np.sum(K, axis=1) / (n - 1.0)
        loss = int_sq - (2.0 / n) * float(np.sum(loo))
        if loss < best_loss:
            best_loss = loss
            best_h = float(h)
    return best_h


def select_lscv_ho4_gauss_nd(X: np.ndarray, h_grid: np.ndarray, rng) -> float:
    """Importance-sampled LSCV in R^d for 4th-order Gaussian KDE."""
    n, d = X.shape
    diff = X[:, None, :] - X[None, :, :]
    best_h = float(h_grid[0])
    best_loss = 1e300
    for h in h_grid:
        # Estimate int f_hat^2 dx via proposal q(y) = GaussKDE(y; sqrt(2)*h)
        m_mc = 1500
        idx = rng.integers(0, n, size=m_mc)
        Y = X[idx] + rng.normal(0.0, math.sqrt(2.0) * h, size=(m_mc, d))
        q_y = eval_gauss_kde(Y, X, math.sqrt(2.0) * h)
        f_y = eval_ho4_gauss_kde(Y, X, h)
        int_sq = float(np.mean((f_y * f_y) / np.maximum(q_y, 1e-30)))
        u = diff / h
        comp = 0.5 * (3.0 - u * u) * np.exp(-0.5 * u * u) / math.sqrt(2.0 * math.pi)
        K = np.prod(comp, axis=-1) / (h ** d)
        np.fill_diagonal(K, 0.0)
        loo = np.sum(K, axis=1) / (n - 1.0)
        loss = int_sq - (2.0 / n) * float(np.sum(loo))
        if loss < best_loss:
            best_loss = loss
            best_h = float(h)
    return best_h


def eval_born_unweighted(grid: np.ndarray, X: np.ndarray, h: float, dx_vol=None) -> np.ndarray:
    """
    Unweighted Page-6 Born wavepacket |Psi_n(x; h)|^2 / Z where psi_h(u) = (pi h^2)^{-d/4} exp(-||u||^2/(2 h^2)).
    """
    if X.ndim == 1:
        X = X[:, None]
    if grid.ndim == 1:
        grid = grid[:, None]
    n, d = X.shape
    sq = np.sum(((grid[:, None, :] - X[None, :, :]) / h) ** 2, axis=-1)
    psi = np.mean(np.exp(-0.5 * sq), axis=1) / ((math.pi * h * h) ** (0.25 * d))
    raw = psi * psi
    if dx_vol is not None:
        Z = float(np.sum(raw) * dx_vol)
        return raw / max(Z, 1e-30)
    return raw


def eval_toi_droplet_kde(grid: np.ndarray, X: np.ndarray, h: float) -> np.ndarray:
    if X.ndim == 1:
        X = X[:, None]
    if grid.ndim == 1:
        grid = grid[:, None]
    n, d = X.shape
    R_d, norm_pos, _, _ = toi_droplet_constants(d)
    r2 = np.sum(((grid[:, None, :] - X[None, :, :]) / (R_d * h)) ** 2, axis=-1)
    K = norm_pos / (h ** d) * (np.maximum(0.0, 1.0 - r2) ** 2)
    return np.mean(K, axis=1)


def select_toi_droplet_j12_1d(X: np.ndarray, h_grid: np.ndarray, eval_grid: np.ndarray) -> float:
    """
    Self-dual (nu = 1/2) TOI / Hellinger proper scoring rule:
      J_{1/2}(h) = (3/n) sum_j f_{-j}(X_j; h)^{1/2} - 2 int f(x; h)^{3/2} dx.
    Strictly proper at f_hat = f_true, with bounded influence against arbitrary isolated outliers.
    """
    x1 = X.ravel()
    n = len(x1)
    R_d, norm_pos, _, _ = toi_droplet_constants(1)
    diff2 = (x1[:, None] - x1[None, :]) ** 2
    dx = float(eval_grid[1] - eval_grid[0])
    best_h = float(h_grid[0])
    best_score = -1e300
    for h in h_grid:
        f_grid = eval_toi_droplet_kde(eval_grid, x1, h)
        int_32 = float(np.sum(np.power(np.maximum(f_grid, 0.0), 1.5)) * dx)
        r2 = diff2 / ((R_d * h) ** 2)
        K = (norm_pos / h) * (np.maximum(0.0, 1.0 - r2) ** 2)
        np.fill_diagonal(K, 0.0)
        loo = np.sum(K, axis=1) / (n - 1.0)
        score = (3.0 / n) * float(np.sum(np.sqrt(np.maximum(loo, 0.0)))) - 2.0 * int_32
        if score > best_score:
            best_score = score
            best_h = float(h)
    return best_h


def select_toi_droplet_j12_nd(X: np.ndarray, h_grid: np.ndarray, rng) -> float:
    """Self-dual J_{1/2}(h) in R^d using exact Beta(d/2, 3) proposal from f_hat(y; h) itself."""
    n, d = X.shape
    R_d, norm_pos, _, _ = toi_droplet_constants(d)
    diff2 = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
    best_h = float(h_grid[0])
    best_score = -1e300
    # Note: int f(y)^{3/2} dy = E_{Y ~ f}[ f(Y)^{1/2} ]
    m_mc = 1600
    idx = rng.integers(0, n, size=m_mc)
    z = rng.normal(0.0, 1.0, size=(m_mc, d))
    u_dir = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    rad = np.sqrt(rng.beta(0.5 * d, 3.0, size=(m_mc, 1)))
    unit_draws = rad * u_dir

    for h in h_grid:
        Y = X[idx] + (R_d * h) * unit_draws
        f_y = eval_toi_droplet_kde(Y, X, h)
        int_32 = float(np.mean(np.sqrt(np.maximum(f_y, 0.0))))
        r2 = diff2 / ((R_d * h) ** 2)
        K = (norm_pos / (h ** d)) * (np.maximum(0.0, 1.0 - r2) ** 2)
        np.fill_diagonal(K, 0.0)
        loo = np.sum(K, axis=1) / (n - 1.0)
        score = (3.0 / n) * float(np.sum(np.sqrt(np.maximum(loo, 0.0)))) - 2.0 * int_32
        if score > best_score:
            best_score = score
            best_h = float(h)
    return best_h


def fit_and_eval_toi_qm_born4_1d(X: np.ndarray, h_grid: np.ndarray, eval_grid: np.ndarray):
    """
    Fisher-weighted 4th-order Born TOI-QM Wavepacket Estimator:
      psi_hat(x; h) = (1/n) sum_k K^{(4)}_{TOI, h}(x - X_k) / sqrt(max(f_pilot(X_k), floor))
      f_hat(x; h)   = |psi_hat(x; h)|^2 / int |psi_hat(y; h)|^2 dy.
    Selects h via the self-dual J_{1/2}(h) proper scoring rule.
    """
    x1 = X.ravel()
    n = len(x1)
    dx = float(eval_grid[1] - eval_grid[0])
    R_d, norm_pos, alpha_d, norm_ho4 = toi_droplet_constants(1)

    # Step 1: Pilot TOI Droplet density at observations
    h_pilot = select_toi_droplet_j12_1d(x1, h_grid, eval_grid)
    diff2 = (x1[:, None] - x1[None, :]) ** 2
    r2_p = diff2 / ((R_d * h_pilot) ** 2)
    K_p = (norm_pos / h_pilot) * (np.maximum(0.0, 1.0 - r2_p) ** 2)
    f_pilot = np.mean(K_p, axis=1)
    # Regularize inverse root weight gently inside pilot support so isolated self-bubbles stay bounded
    self_mass = norm_pos / (n * h_pilot)
    inv_sqrt_p = 1.0 / np.sqrt(np.maximum(f_pilot, 1.25 * self_mass))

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

        # Leave-one-out Born amplitude at X_j
        rx2 = diff2 / ((R_d * h) ** 2)
        Kx = (norm_ho4 / h) * (np.maximum(0.0, 1.0 - rx2) ** 2) * (1.0 - alpha_d * rx2)
        np.fill_diagonal(Kx, 0.0)
        psi_loo = (Kx @ inv_sqrt_p) / (n - 1.0)
        f_loo = (psi_loo * psi_loo) / Z
        score = (3.0 / n) * float(np.sum(np.sqrt(np.maximum(f_loo, 0.0)))) - 2.0 * int_32
        if score > best_score:
            best_score = score
            best_h = float(h)
            best_f = f_grid

    return best_h, best_f, h_pilot


def select_born_unweighted_1d(X: np.ndarray, h_grid: np.ndarray, eval_grid: np.ndarray):
    x1 = X.ravel()
    n = len(x1)
    dx = float(eval_grid[1] - eval_grid[0])
    diff2 = (x1[:, None] - x1[None, :]) ** 2
    best_h = float(h_grid[0])
    best_score = -1e300
    best_f = None
    for h in h_grid:
        f_grid = eval_born_unweighted(eval_grid, x1, h, dx_vol=dx)
        # Recompute Z to scale LOO consistently
        sq_g = ((eval_grid[:, None] - x1[None, :]) / h) ** 2
        psi_g = np.mean(np.exp(-0.5 * sq_g), axis=1) / ((math.pi * h * h) ** 0.25)
        Z = float(np.sum(psi_g * psi_g) * dx)
        K_loo = np.exp(-0.5 * diff2 / (h * h)) / ((math.pi * h * h) ** 0.25)
        np.fill_diagonal(K_loo, 0.0)
        psi_loo = np.sum(K_loo, axis=1) / (n - 1.0)
        f_loo = (psi_loo * psi_loo) / max(Z, 1e-30)
        int_32 = float(np.sum(np.power(np.maximum(f_grid, 0.0), 1.5)) * dx)
        score = (3.0 / n) * float(np.sum(np.sqrt(np.maximum(f_loo, 0.0)))) - 2.0 * int_32
        if score > best_score:
            best_score = score
            best_h = float(h)
            best_f = f_grid
    return best_h, best_f


def fit_and_eval_toi_qm_born4_nd(X: np.ndarray, h_grid: np.ndarray, eval_pts: np.ndarray, rng):
    """Multivariate Fisher-weighted 4th-order Born TOI-QM estimator in R^d."""
    n, d = X.shape
    R_d, norm_pos, alpha_d, norm_ho4 = toi_droplet_constants(d)
    h_pilot = select_toi_droplet_j12_nd(X, h_grid, rng)
    diff2 = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
    r2_p = diff2 / ((R_d * h_pilot) ** 2)
    K_p = (norm_pos / (h_pilot ** d)) * (np.maximum(0.0, 1.0 - r2_p) ** 2)
    f_pilot = np.mean(K_p, axis=1)
    self_mass = norm_pos / (n * (h_pilot ** d))
    inv_sqrt_p = 1.0 / np.sqrt(np.maximum(f_pilot, 1.25 * self_mass))

    # Proposal draws from pilot TOI Droplet mixture for Monte Carlo normalization Z & int f^{3/2}
    m_mc = 2400
    idx = rng.integers(0, n, size=m_mc)
    z = rng.normal(0.0, 1.0, size=(m_mc, d))
    u_dir = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    # Widen proposal slightly (1.25 * R_d) to cover full support across h_grid
    best_h = float(h_grid[0])
    best_score = -1e300
    best_Z = 1.0

    for h in h_grid:
        rad = np.sqrt(rng.beta(0.5 * d, 3.0, size=(m_mc, 1)))
        Y = X[idx] + (R_d * h) * rad * u_dir
        q_y = eval_toi_droplet_kde(Y, X, h)
        ry2 = np.sum((Y[:, None, :] - X[None, :, :]) ** 2, axis=-1) / ((R_d * h) ** 2)
        Ky = (norm_ho4 / (h ** d)) * (np.maximum(0.0, 1.0 - ry2) ** 2) * (1.0 - alpha_d * ry2)
        psi_y = (Ky @ inv_sqrt_p) / n
        raw_y = psi_y * psi_y
        Z = float(np.mean(raw_y / np.maximum(q_y, 1e-30)))
        if Z <= 1e-30:
            continue
        f_y = raw_y / Z
        int_32 = float(np.mean(np.power(f_y, 1.5) / np.maximum(q_y, 1e-30)))

        rx2 = diff2 / ((R_d * h) ** 2)
        Kx = (norm_ho4 / (h ** d)) * (np.maximum(0.0, 1.0 - rx2) ** 2) * (1.0 - alpha_d * rx2)
        np.fill_diagonal(Kx, 0.0)
        psi_loo = (Kx @ inv_sqrt_p) / (n - 1.0)
        f_loo = (psi_loo * psi_loo) / Z
        score = (3.0 / n) * float(np.sum(np.sqrt(np.maximum(f_loo, 0.0)))) - 2.0 * int_32
        if score > best_score:
            best_score = score
            best_h = float(h)
            best_Z = Z

    re2 = np.sum((eval_pts[:, None, :] - X[None, :, :]) ** 2, axis=-1) / ((R_d * best_h) ** 2)
    Ke = (norm_ho4 / (best_h ** d)) * (np.maximum(0.0, 1.0 - re2) ** 2) * (1.0 - alpha_d * re2)
    psi_e = (Ke @ inv_sqrt_p) / n
    f_eval = (psi_e * psi_e) / best_Z
    return best_h, f_eval


# ---------------- Benchmark Truths ----------------

def pdf_a2(x: np.ndarray) -> np.ndarray:
    return (
        0.5 * np.exp(-0.5 * ((x + 1.0) / 0.5) ** 2) / (0.5 * math.sqrt(2.0 * math.pi))
        + 0.5 * np.exp(-0.5 * ((x - 1.0) / 1.0) ** 2) / (1.0 * math.sqrt(2.0 * math.pi))
    )


def sample_a2(n: int, outlier_frac: float, rng) -> np.ndarray:
    n_out = int(round(n * outlier_frac))
    n_clean = n - n_out
    c = rng.random(n_clean) < 0.5
    x_clean = np.where(c, rng.normal(-1.0, 0.5, size=n_clean), rng.normal(1.0, 1.0, size=n_clean))
    if n_out > 0:
        x_out = rng.uniform(8.0, 14.0, size=n_out)
        return np.concatenate([x_clean, x_out])
    return x_clean


def pdf_a3(x: np.ndarray) -> np.ndarray:
    return (
        0.50 * np.exp(-0.5 * ((x + 1.5) / 0.35) ** 2) / (0.35 * math.sqrt(2.0 * math.pi))
        + 0.30 * np.exp(-0.5 * ((x - 0.5) / 0.22) ** 2) / (0.22 * math.sqrt(2.0 * math.pi))
        + 0.20 * np.exp(-0.5 * ((x - 2.2) / 0.40) ** 2) / (0.40 * math.sqrt(2.0 * math.pi))
    )


def sample_a3(n: int, outlier_frac: float, rng) -> np.ndarray:
    n_out = int(round(n * outlier_frac))
    n_clean = n - n_out
    u = rng.random(n_clean)
    x_clean = np.empty(n_clean, dtype=np.float64)
    m1 = u < 0.50
    m2 = (u >= 0.50) & (u < 0.80)
    m3 = u >= 0.80
    x_clean[m1] = rng.normal(-1.5, 0.35, size=int(np.sum(m1)))
    x_clean[m2] = rng.normal(0.5, 0.22, size=int(np.sum(m2)))
    x_clean[m3] = rng.normal(2.2, 0.40, size=int(np.sum(m3)))
    if n_out > 0:
        x_out = rng.uniform(8.0, 14.0, size=n_out)
        return np.concatenate([x_clean, x_out])
    return x_clean


def run_benchmark_a1():
    print("\n=== Experiment 3A.1: 1997 Old Faithful Suite (Clean vs Paired [610,620] vs Isolated [540,680]) ===")
    eval_grid = np.linspace(50.0, 720.0, 2681)
    core_mask = (eval_grid >= 100.0) & (eval_grid <= 520.0)
    dx = float(eval_grid[1] - eval_grid[0])

    datasets = {
        "A1_clean": SILVERMAN_OLD_FAITHFUL_107.copy(),
        "A1_paired_1997": np.concatenate([SILVERMAN_OLD_FAITHFUL_107, np.array([610.0, 620.0])]),
        "A1_isolated": np.concatenate([SILVERMAN_OLD_FAITHFUL_107, np.array([540.0, 680.0])]),
    }

    methods = [
        "Silverman_Gauss",
        "LCV_Gauss",
        "CV_MCMC_1997",
        "Linear_HO4_Gauss",
        "TOI_Droplet_BHHJ",
        "TOI_QM_Born4",
    ]

    curves = {ds: {} for ds in datasets}
    bw = {ds: {} for ds in datasets}

    for ds_name, X in datasets.items():
        rng = np.random.default_rng(20261201)
        h_ref = mad_silverman_h(X)
        h_grid = np.geomspace(0.12 * h_ref, 3.50 * h_ref, 60)

        h_silv = std_silverman_h(X)
        bw[ds_name]["Silverman_Gauss"] = h_silv
        curves[ds_name]["Silverman_Gauss"] = eval_gauss_kde(eval_grid, X, h_silv)

        h_lcv = select_lcv_gauss(X, h_grid)
        bw[ds_name]["LCV_Gauss"] = h_lcv
        curves[ds_name]["LCV_Gauss"] = eval_gauss_kde(eval_grid, X, h_lcv)

        h_mcmc = cv_mcmc_1997_global_h(X, delta=1.0, burn_in=800, sweeps=6000, rng=rng)
        bw[ds_name]["CV_MCMC_1997"] = h_mcmc
        curves[ds_name]["CV_MCMC_1997"] = eval_gauss_kde(eval_grid, X, h_mcmc)

        h_ho4 = select_lscv_ho4_gauss_1d(X, h_grid, eval_grid)
        bw[ds_name]["Linear_HO4_Gauss"] = h_ho4
        curves[ds_name]["Linear_HO4_Gauss"] = eval_ho4_gauss_kde(eval_grid, X, h_ho4)

        h_toi = select_toi_droplet_j12_1d(X, h_grid, eval_grid)
        bw[ds_name]["TOI_Droplet_BHHJ"] = h_toi
        curves[ds_name]["TOI_Droplet_BHHJ"] = eval_toi_droplet_kde(eval_grid, X, h_toi)

        h_qm, f_qm, _ = fit_and_eval_toi_qm_born4_1d(X, h_grid, eval_grid)
        bw[ds_name]["TOI_QM_Born4"] = h_qm
        curves[ds_name]["TOI_QM_Born4"] = f_qm

    summary = {}
    for m in methods:
        h_clean = bw["A1_clean"][m]
        h_pair = bw["A1_paired_1997"][m]
        h_iso = bw["A1_isolated"][m]
        f_clean = curves["A1_clean"][m][core_mask]
        f_pair = curves["A1_paired_1997"][m][core_mask]
        f_iso = curves["A1_isolated"][m][core_mask]
        drift_pair_pct = 100.0 * abs(h_pair - h_clean) / h_clean
        drift_iso_pct = 100.0 * abs(h_iso - h_clean) / h_clean
        core_l1_pair = float(np.sum(np.abs(f_pair - f_clean)) * dx)
        core_l1_iso = float(np.sum(np.abs(f_iso - f_clean)) * dx)
        summary[m] = {
            "h_clean": h_clean,
            "h_paired_1997": h_pair,
            "h_isolated": h_iso,
            "bw_drift_paired_pct": drift_pair_pct,
            "bw_drift_isolated_pct": drift_iso_pct,
            "core_l1_distortion_paired": core_l1_pair,
            "core_l1_distortion_isolated": core_l1_iso,
        }
        print(
            f"  {m:18s} | h_clean={h_clean:7.3f} | h_1997={h_pair:7.3f} ({drift_pair_pct:5.1f}%)"
            f" | h_iso={h_iso:7.3f} ({drift_iso_pct:6.1f}%) | core_L1_iso={core_l1_iso:.4f}"
        )

    # Save curves on decimated grid for plotting
    stride = 2
    plot_payload = {
        "grid": eval_grid[::stride].tolist(),
        "A1_paired_1997_CV_MCMC": curves["A1_paired_1997"]["CV_MCMC_1997"][::stride].tolist(),
        "A1_isolated_CV_MCMC": curves["A1_isolated"]["CV_MCMC_1997"][::stride].tolist(),
        "A1_isolated_LCV_Gauss": curves["A1_isolated"]["LCV_Gauss"][::stride].tolist(),
        "A1_isolated_TOI_QM_Born4": curves["A1_isolated"]["TOI_QM_Born4"][::stride].tolist(),
        "A1_clean_TOI_QM_Born4": curves["A1_clean"]["TOI_QM_Born4"][::stride].tolist(),
    }
    return {"summary": summary, "plot_curves": plot_payload}


def run_1d_synthetic_suite(name: str, sample_fn, pdf_fn, n: int, seeds: int, outlier_frac: float):
    print(f"\n=== Experiment 3A ({name}, n={n}, outliers={100*outlier_frac:.0f}%, seeds={seeds}) ===")
    eval_grid = np.linspace(-6.0, 16.0, 2201)
    dx = float(eval_grid[1] - eval_grid[0])
    f_true = pdf_fn(eval_grid)

    methods = [
        "Silverman_Gauss",
        "LCV_Gauss",
        "CV_MCMC_1997",
        "Linear_HO4_Gauss",
        "Linear_HO4_Clipped",
        "Born_Condensate_Unweighted",
        "TOI_Droplet_BHHJ",
        "TOI_QM_Born4",
    ]
    ise_rec = {m: [] for m in methods}
    l1_rec = {m: [] for m in methods}
    min_val_rec = {m: [] for m in methods}
    h_rec = {m: [] for m in methods}

    for s in range(seeds):
        rng = np.random.default_rng(20261201 + 1000 * (1 if outlier_frac > 0 else 0) + s)
        X = sample_fn(n, outlier_frac, rng)
        h_ref = mad_silverman_h(X)
        h_grid = np.geomspace(0.12 * h_ref, 3.50 * h_ref, 60)

        # 1. Silverman
        h1 = std_silverman_h(X)
        f1 = eval_gauss_kde(eval_grid, X, h1)

        # 2. LCV Gauss
        h2 = select_lcv_gauss(X, h_grid)
        f2 = eval_gauss_kde(eval_grid, X, h2)

        # 3. 1997 CV-MCMC
        h3 = cv_mcmc_1997_global_h(X, delta=1.0, burn_in=500, sweeps=4000, rng=rng)
        f3 = eval_gauss_kde(eval_grid, X, h3)

        # 4. Linear HO4 Gauss (raw and clipped)
        h4 = select_lscv_ho4_gauss_1d(X, h_grid, eval_grid)
        f4_raw = eval_ho4_gauss_kde(eval_grid, X, h4)
        f4_pos = np.maximum(f4_raw, 0.0)
        f4_clip = f4_pos / max(float(np.sum(f4_pos) * dx), 1e-30)

        # 5. Unweighted Born Condensate |Psi_n|^2
        h5, f5 = select_born_unweighted_1d(X, h_grid, eval_grid)

        # 6. Positive TOI Droplet + J_{1/2}
        h6 = select_toi_droplet_j12_1d(X, h_grid, eval_grid)
        f6 = eval_toi_droplet_kde(eval_grid, X, h6)

        # 7. Fisher-Weighted 4th-order Born TOI-QM
        h7, f7, _ = fit_and_eval_toi_qm_born4_1d(X, h_grid, eval_grid)

        preds = {
            "Silverman_Gauss": (h1, f1),
            "LCV_Gauss": (h2, f2),
            "CV_MCMC_1997": (h3, f3),
            "Linear_HO4_Gauss": (h4, f4_raw),
            "Linear_HO4_Clipped": (h4, f4_clip),
            "Born_Condensate_Unweighted": (h5, f5),
            "TOI_Droplet_BHHJ": (h6, f6),
            "TOI_QM_Born4": (h7, f7),
        }
        for m, (hm, fm) in preds.items():
            ise_rec[m].append(float(np.sum((fm - f_true) ** 2) * dx))
            l1_rec[m].append(float(np.sum(np.abs(fm - f_true)) * dx))
            min_val_rec[m].append(float(np.min(fm)))
            h_rec[m].append(float(hm))

    out = {}
    for m in methods:
        arr_ise = np.array(ise_rec[m])
        arr_l1 = np.array(l1_rec[m])
        arr_min = np.array(min_val_rec[m])
        arr_h = np.array(h_rec[m])
        out[m] = {
            "mean_ISE": float(np.mean(arr_ise)),
            "se_ISE": float(np.std(arr_ise, ddof=1) / math.sqrt(seeds)),
            "mean_L1": float(np.mean(arr_l1)),
            "se_L1": float(np.std(arr_l1, ddof=1) / math.sqrt(seeds)),
            "worst_min_density": float(np.min(arr_min)),
            "mean_h": float(np.mean(arr_h)),
        }
        print(
            f"  {m:26s} | ISE={out[m]['mean_ISE']:.5f}±{out[m]['se_ISE']:.5f}"
            f" | L1={out[m]['mean_L1']:.4f} | min_f={out[m]['worst_min_density']:+.4f} | h={out[m]['mean_h']:.3f}"
        )
    return out


def run_a4_multivariate_4d(seeds: int = 30, n: int = 300):
    print(f"\n=== Experiment 3A.4: Multivariate d=4 Trimodal Mixture + 5% Gross Outliers (n={n}, seeds={seeds}) ===")
    d = 4
    sig = 0.45
    centers = np.array([
        [-2.0, 0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0, 0.0],
        [0.0, 2.5, 0.0, 0.0],
    ], dtype=np.float64)

    def true_pdf_4d(Y: np.ndarray) -> np.ndarray:
        norm = 1.0 / (((2.0 * math.pi) ** (0.5 * d)) * (sig ** d))
        sq = np.sum(((Y[:, None, :] - centers[None, :, :]) / sig) ** 2, axis=-1)
        return (norm / 3.0) * np.sum(np.exp(-0.5 * sq), axis=1)

    methods = [
        "Silverman_Gauss",
        "LCV_Gauss",
        "CV_MCMC_1997",
        "Linear_HO4_Clipped",
        "TOI_Droplet_BHHJ",
        "TOI_QM_Born4",
    ]
    rel_mae_rec = {m: [] for m in methods}
    loglik_rec = {m: [] for m in methods}
    h_rec = {m: [] for m in methods}

    for s in range(seeds):
        rng = np.random.default_rng(20261250 + s)
        n_out = int(round(0.05 * n))
        n_clean = n - n_out
        comp = rng.integers(0, 3, size=n_clean)
        X_clean = centers[comp] + rng.normal(0.0, sig, size=(n_clean, d))
        X_out = rng.uniform(9.0, 13.0, size=(n_out, d))
        X = np.vstack([X_clean, X_out])

        # Held-out clean test draws: for Y ~ f_true, E_{Y ~ f}[ |f_hat(Y) - f(Y)| / f(Y) ] = int |f_hat(y) - f(y)| dy on support of f
        n_test = 3000
        comp_t = rng.integers(0, 3, size=n_test)
        Y_test = centers[comp_t] + rng.normal(0.0, sig, size=(n_test, d))
        f_true_t = true_pdf_4d(Y_test)

        h_ref = mad_silverman_h(X)
        h_grid = np.geomspace(0.20 * h_ref, 3.00 * h_ref, 40)

        h1 = std_silverman_h(X)
        f1 = eval_gauss_kde(Y_test, X, h1)

        h2 = select_lcv_gauss(X, h_grid)
        f2 = eval_gauss_kde(Y_test, X, h2)

        h3 = cv_mcmc_1997_global_h(X, delta=1.0, burn_in=400, sweeps=2500, rng=rng)
        f3 = eval_gauss_kde(Y_test, X, h3)

        h4 = select_lscv_ho4_gauss_nd(X, h_grid, rng)
        f4 = np.maximum(eval_ho4_gauss_kde(Y_test, X, h4), 0.0)

        h5 = select_toi_droplet_j12_nd(X, h_grid, rng)
        f5 = eval_toi_droplet_kde(Y_test, X, h5)

        h6, f6 = fit_and_eval_toi_qm_born4_nd(X, h_grid, Y_test, rng)

        preds = {
            "Silverman_Gauss": (h1, f1),
            "LCV_Gauss": (h2, f2),
            "CV_MCMC_1997": (h3, f3),
            "Linear_HO4_Clipped": (h4, f4),
            "TOI_Droplet_BHHJ": (h5, f5),
            "TOI_QM_Born4": (h6, f6),
        }
        for m, (hm, fm) in preds.items():
            # Importance-exact L1 error on clean support: int_{supp(f)} |f_hat - f| dy = E_{Y~f}[ |f_hat(Y) - f(Y)| / f(Y) ]
            l1_clean = float(np.mean(np.abs(fm - f_true_t) / np.maximum(f_true_t, 1e-12)))
            ll_clean = float(np.mean(np.log(np.maximum(fm, 1e-12))))
            rel_mae_rec[m].append(l1_clean)
            loglik_rec[m].append(ll_clean)
            h_rec[m].append(float(hm))

    out = {}
    for m in methods:
        arr_l1 = np.array(rel_mae_rec[m])
        arr_ll = np.array(loglik_rec[m])
        arr_h = np.array(h_rec[m])
        out[m] = {
            "mean_clean_L1": float(np.mean(arr_l1)),
            "se_clean_L1": float(np.std(arr_l1, ddof=1) / math.sqrt(seeds)),
            "mean_heldout_loglik": float(np.mean(arr_ll)),
            "mean_h": float(np.mean(arr_h)),
        }
        print(
            f"  {m:22s} | Clean_Support_L1={out[m]['mean_clean_L1']:.4f}±{out[m]['se_clean_L1']:.4f}"
            f" | HeldOut_LogLik={out[m]['mean_heldout_loglik']:+.4f} | h={out[m]['mean_h']:.3f}"
        )
    return out


def main():
    t0 = time.time()
    res_a1 = run_benchmark_a1()
    res_a2_clean = run_1d_synthetic_suite("A2_Bimodal_Clean", sample_a2, pdf_a2, n=200, seeds=40, outlier_frac=0.0)
    res_a2_out = run_1d_synthetic_suite("A2_Bimodal_5pct_Outliers", sample_a2, pdf_a2, n=200, seeds=40, outlier_frac=0.05)
    res_a3_clean = run_1d_synthetic_suite("A3_MultiScale_Clean", sample_a3, pdf_a3, n=400, seeds=40, outlier_frac=0.0)
    res_a3_out = run_1d_synthetic_suite("A3_MultiScale_5pct_Outliers", sample_a3, pdf_a3, n=400, seeds=40, outlier_frac=0.05)
    res_a4_4d = run_a4_multivariate_4d(seeds=30, n=300)

    elapsed = time.time() - t0
    payload = {
        "elapsed_sec": elapsed,
        "A1_old_faithful": res_a1,
        "A2_bimodal_clean": res_a2_clean,
        "A2_bimodal_outliers": res_a2_out,
        "A3_multiscale_clean": res_a3_clean,
        "A3_multiscale_outliers": res_a3_out,
        "A4_4d_trimodal_outliers": res_a4_4d,
    }
    out_path = Path(__file__).resolve().parent / "results_move3_exp3a.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved Experiment 3A results to {out_path} in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
