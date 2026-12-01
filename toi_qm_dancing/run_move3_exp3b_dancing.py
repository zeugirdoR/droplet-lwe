#!/usr/bin/env python3
"""
Move 3 — Experiment 3B:
Direct Verification of Theorem 2 (Conformal Escort-Bohmian Continuum Drift of Data Dancing)
and Non-Convex / High-Dimensional Clustering + Outlier-Rejection Benchmarks vs.
Horn & Gottlieb (2002) Quantum Clustering and Classical Mean-Shift.

Strictly implements the frozen protocol in PREREGISTRATION_MOVE3_TOI_QM_DANCING.md.
"""

import json
import math
import time
from pathlib import Path
import numpy as np


def unit_ball_volume(d: int) -> float:
    return (math.pi ** (0.5 * d)) / math.gamma(0.5 * d + 1.0)


def toi_droplet_constants(d: int):
    R_d = math.sqrt(d + 6.0)
    V_d = unit_ball_volume(d)
    M0_d = 8.0 * V_d / ((d + 2.0) * (d + 4.0))
    norm_pos = 1.0 / ((R_d ** d) * M0_d)
    return R_d, norm_pos


def adjusted_rand_index(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Exact Adjusted Rand Index matching sklearn.metrics.adjusted_rand_score."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    if n <= 1:
        return 1.0
    _, u = np.unique(y_true, return_inverse=True)
    _, v = np.unique(y_pred, return_inverse=True)
    n_u = int(u.max()) + 1
    n_v = int(v.max()) + 1
    contingency = np.zeros((n_u, n_v), dtype=np.int64)
    np.add.at(contingency, (u, v), 1)

    sum_comb_c = float(np.sum(contingency * (contingency - 1)) // 2)
    a = np.sum(contingency, axis=1)
    b = np.sum(contingency, axis=0)
    sum_comb_a = float(np.sum(a * (a - 1)) // 2)
    sum_comb_b = float(np.sum(b * (b - 1)) // 2)
    total_pairs = float(n * (n - 1) // 2)

    prod_ab = (sum_comb_a * sum_comb_b) / total_pairs
    mean_ab = 0.5 * (sum_comb_a + sum_comb_b)
    denom = mean_ab - prod_ab
    if abs(denom) < 1e-15:
        return 1.0 if abs(sum_comb_c - prod_ab) < 1e-15 else 0.0
    return (sum_comb_c - prod_ab) / denom


def connected_components_labels(pts: np.ndarray, radius: float, min_size: int = 3, forced_outliers=None) -> np.ndarray:
    """Connected-component basin clustering with symmetric singleton/small-basin outlier class -1."""
    n = pts.shape[0]
    sq_r = radius * radius
    diff2 = np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=-1)
    adj = diff2 <= sq_r
    if forced_outliers is not None:
        # Causally isolated trajectory self-bubbles do not form spurious bridges
        iso = np.asarray(forced_outliers, dtype=bool)
        adj[iso, :] = False
        adj[:, iso] = False
        np.fill_diagonal(adj, True)

    visited = np.zeros(n, dtype=bool)
    raw_labels = np.full(n, -1, dtype=np.int64)
    cid = 0
    for i in range(n):
        if visited[i]:
            continue
        if forced_outliers is not None and forced_outliers[i]:
            visited[i] = True
            raw_labels[i] = -1
            continue
        # BFS
        stack = [i]
        visited[i] = True
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            nbrs = np.flatnonzero(adj[u] & (~visited))
            for w in nbrs:
                visited[w] = True
                stack.append(int(w))
        if len(comp) >= min_size:
            for u in comp:
                raw_labels[u] = cid
            cid += 1
        else:
            for u in comp:
                raw_labels[u] = -1
    return raw_labels


def outlier_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    t_out = (y_true == -1)
    p_out = (y_pred == -1)
    tp = int(np.sum(t_out & p_out))
    fp = int(np.sum((~t_out) & p_out))
    fn = int(np.sum(t_out & (~p_out)))
    if 2 * tp + fp + fn == 0:
        return 1.0
    return (2.0 * tp) / (2.0 * tp + fp + fn)


# ---------------- B0: Direct Continuum Drift Audit (Theorem 2) ----------------

def run_b0_drift_verification():
    print("\n=== Experiment 3B.0: Direct Numerical Verification of Theorem 2 Continuum Drift Law ===")
    k = 24
    m_list = [500, 2000, 8000, 32000]
    mc_reps = 400
    results = {}

    for d in [1, 2, 4]:
        rng = np.random.default_rng(20261202 + d)
        V_d = unit_ball_volume(d)
        mu1 = np.zeros(d, dtype=np.float64)
        mu1[0] = -1.2
        mu2 = np.zeros(d, dtype=np.float64)
        mu2[0] = 1.4
        s1, s2 = 0.55, 0.95
        w1, w2 = 0.60, 0.40

        def p_and_grad(X: np.ndarray):
            c1 = w1 / (((2.0 * math.pi) ** (0.5 * d)) * (s1 ** d))
            c2 = w2 / (((2.0 * math.pi) ** (0.5 * d)) * (s2 ** d))
            d1 = X - mu1[None, :]
            d2 = X - mu2[None, :]
            g1 = c1 * np.exp(-0.5 * np.sum((d1 / s1) ** 2, axis=1))
            g2 = c2 * np.exp(-0.5 * np.sum((d2 / s2) ** 2, axis=1))
            p = g1 + g2
            grad_p = -(g1[:, None] * d1 / (s1 * s1)) - (g2[:, None] * d2 / (s2 * s2))
            grad_log_p = grad_p / np.maximum(p[:, None], 1e-30)
            return p, grad_log_p

        # 40 probe locations spanning high-density cores, flanks, and low-density tails
        probes = np.zeros((40, d), dtype=np.float64)
        probes[:, 0] = np.linspace(-2.6, 3.4, 40)
        if d >= 2:
            probes[:, 1] = 0.45 * np.sin(np.linspace(-2.0, 2.0, 40))

        p_val, grad_log = p_and_grad(probes)
        # Filter away near-stationary extrema just in case, keep all 40 combined vector
        conformal_field = (p_val[:, None] ** (-2.0 / d)) * grad_log

        d_res = {}
        for m in m_list:
            prefactor = (1.0 / (d + 2.0)) * (((k) / (m * V_d)) ** (2.0 / d))
            v_thm2 = prefactor * conformal_field

            emp_sum = np.zeros_like(probes)
            # Batch reps for speed
            for _ in range(mc_reps):
                comp = rng.random(m) < w1
                n1 = int(np.sum(comp))
                Y1 = mu1[None, :] + rng.normal(0.0, s1, size=(n1, d))
                Y2 = mu2[None, :] + rng.normal(0.0, s2, size=(m - n1, d))
                Y = np.vstack([Y1, Y2])
                # Distances from 40 probes to m samples: (40, m)
                dist2 = np.sum((probes[:, None, :] - Y[None, :, :]) ** 2, axis=-1)
                knn_idx = np.argpartition(dist2, kth=k - 1, axis=1)[:, :k]
                # Gather (40, k, d)
                y_bar = np.mean(Y[knn_idx], axis=1)
                emp_sum += (y_bar - probes)

            v_emp = emp_sum / mc_reps
            flat_emp = v_emp.ravel()
            flat_thm2 = v_thm2.ravel()
            flat_ms = grad_log.ravel()

            cos_thm2 = float(np.dot(flat_emp, flat_thm2) / (np.linalg.norm(flat_emp) * np.linalg.norm(flat_thm2)))
            cos_ms = float(np.dot(flat_emp, flat_ms) / (np.linalg.norm(flat_emp) * np.linalg.norm(flat_ms)))
            amp_ratio = float(np.linalg.norm(flat_emp) / np.linalg.norm(flat_thm2))
            rel_l2_err = float(np.linalg.norm(flat_emp - flat_thm2) / np.linalg.norm(flat_thm2))

            d_res[str(m)] = {
                "cos_sim_theorem2": cos_thm2,
                "cos_sim_meanshift": cos_ms,
                "amplitude_ratio_emp_over_thm2": amp_ratio,
                "rel_l2_error": rel_l2_err,
            }
            print(
                f"  d={d} | m={m:5d} | cos(Thm2)={cos_thm2:.5f} vs cos(MeanShift)={cos_ms:.5f}"
                f" | ||v_emp||/||v_Thm2||={amp_ratio:.4f} | rel_L2={rel_l2_err:.4f}"
            )
        results[f"d{d}"] = d_res
    return results


# ---------------- Clustering & Data Dancing Methods ----------------

def mad_ref_scale(X: np.ndarray) -> float:
    n, d = X.shape
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0) / 0.6744897501960817
    sig = float(np.mean(np.maximum(mad, 1e-6)))
    return sig * (n ** (-1.0 / (d + 4.0)))


def j12_toi_scale_score(X: np.ndarray, s: float, rng) -> float:
    """Unsupervised self-dual J_{1/2}(s) score used identically across all methods."""
    n, d = X.shape
    R_d, norm_pos = toi_droplet_constants(d)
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
    return (3.0 / n) * float(np.sum(np.sqrt(np.maximum(loo, 0.0)))) - 2.0 * int_32


def run_horn_gottlieb_qc(X: np.ndarray, s: float, steps: int = 60, record_traj: bool = False):
    """
    Exact Horn & Gottlieb (2002, PRL 88, 018702) Linear Schrodinger Quantum Clustering:
      V_QC(z) = (1 / (2 s^2)) * sum_j w_j(z) ||z - X_j||^2
    with logsumexp-stabilized analytical gradient descent and monotone backtracking.
    """
    Z = X.copy()
    traj = [Z.copy()] if record_traj else None
    s2 = s * s

    def potential_and_grad(P: np.ndarray):
        diff = P[:, None, :] - X[None, :, :]  # (n, n, d)
        r2 = np.sum(diff * diff, axis=-1)     # (n, n)
        log_w = -0.5 * r2 / s2
        log_w -= np.max(log_w, axis=1, keepdims=True)
        w = np.exp(log_w)
        w /= np.sum(w, axis=1, keepdims=True)
        E = np.sum(w * r2, axis=1)            # (n,)
        V = E / (2.0 * s2)
        coeff = w * (1.0 - (r2 - E[:, None]) / (2.0 * s2)) / s2  # (n, n)
        grad = np.sum(coeff[:, :, None] * diff, axis=1)
        return V, grad

    for t in range(steps):
        V, grad = potential_and_grad(Z)
        gnorm = np.linalg.norm(grad, axis=1, keepdims=True)
        # Normalized monotone step capped at 0.30 * s
        step_vec = -grad * np.minimum(0.30 * (s2), 0.30 * s / np.maximum(gnorm, 1e-12))
        Z_cand = Z + step_vec
        V_cand, _ = potential_and_grad(Z_cand)
        accept = V_cand <= V + 1e-12
        # Half-step fallback where needed
        if not np.all(accept):
            Z_half = Z + 0.5 * step_vec
            V_half, _ = potential_and_grad(Z_half)
            Z = np.where(accept[:, None], Z_cand, np.where((V_half <= V)[:, None], Z_half, Z))
        else:
            Z = Z_cand
        if record_traj and (t in (9, steps - 1)):
            traj.append(Z.copy())

    labels = connected_components_labels(Z, radius=0.85 * s, min_size=3)
    return labels, Z, traj


def run_gaussian_meanshift(X: np.ndarray, s: float, steps: int = 60):
    Z = X.copy()
    s2 = s * s
    for _ in range(steps):
        diff2 = np.sum((Z[:, None, :] - X[None, :, :]) ** 2, axis=-1)
        log_w = -0.5 * diff2 / s2
        log_w -= np.max(log_w, axis=1, keepdims=True)
        w = np.exp(log_w)
        w /= np.sum(w, axis=1, keepdims=True)
        Z = w @ X
    labels = connected_components_labels(Z, radius=0.85 * s, min_size=3)
    return labels, Z


def run_gaussian_dance_knn(X: np.ndarray, s: float, rng, m: int = 2048, k: int = 16, eta: float = 0.35, steps: int = 45, record_traj: bool = False):
    """Unrestricted Gaussian k-NN Data Dancing dynamical system."""
    n, d = X.shape
    Z = X.copy()
    traj = [Z.copy()] if record_traj else None
    for t in range(steps):
        src = rng.integers(0, n, size=m)
        Y = Z[src] + rng.normal(0.0, s, size=(m, d))
        dist2 = np.sum((Z[:, None, :] - Y[None, :, :]) ** 2, axis=-1)
        knn_idx = np.argpartition(dist2, kth=k - 1, axis=1)[:, :k]
        y_bar = np.mean(Y[knn_idx], axis=1)
        Z = (1.0 - eta) * Z + eta * y_bar
        if record_traj and (t in (9, steps - 1)):
            traj.append(Z.copy())
    labels = connected_components_labels(Z, radius=0.85 * s, min_size=3)
    return labels, Z, traj


def run_toi_droplet_dance(X: np.ndarray, s: float, rng, m: int = 2048, k: int = 16, eta: float = 0.35, steps: int = 45, record_traj: bool = False):
    """
    Self-Dual (nu = 1/2) TOI-QM Data Dancing:
      - Virtual quantum particles Y^{(t)} drawn from compact-support TOI Droplet around Z^{(t)}
      - Causal Hellinger horizon ||y - z_i|| <= R_d * s with Droplet overlap weights [1 - r^2]_+^2
      - Tracks external causal partner fraction along each particle's dance trajectory.
    """
    n, d = X.shape
    R_d, _ = toi_droplet_constants(d)
    horizon2 = (R_d * s) ** 2
    Z = X.copy()
    traj = [Z.copy()] if record_traj else None
    ext_partner_accum = np.zeros(n, dtype=np.float64)

    for t in range(steps):
        src = rng.integers(0, n, size=m)
        g = rng.normal(0.0, 1.0, size=(m, d))
        u_dir = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
        rad = np.sqrt(rng.beta(0.5 * d, 3.0, size=(m, 1)))
        Y = Z[src] + (R_d * s) * rad * u_dir

        dist2 = np.sum((Z[:, None, :] - Y[None, :, :]) ** 2, axis=-1)
        knn_idx = np.argpartition(dist2, kth=k - 1, axis=1)[:, :k]
        knn_d2 = np.take_along_axis(dist2, knn_idx, axis=1)  # (n, k)
        w = np.maximum(0.0, 1.0 - knn_d2 / horizon2) ** 2     # (n, k)
        w_sum = np.sum(w, axis=1, keepdims=True)              # (n, 1)

        # External virtual neighbor fraction (born from src != i inside causal horizon)
        knn_src = src[knn_idx]                                # (n, k)
        is_ext = (knn_src != np.arange(n)[:, None]) & (knn_d2 < horizon2)
        ext_frac = np.sum(w * is_ext, axis=1) / np.maximum(w_sum[:, 0], 1e-12)
        has_any = w_sum[:, 0] > 1e-12
        ext_partner_accum += np.where(has_any, ext_frac, 0.0)

        Y_knn = Y[knn_idx]                                    # (n, k, d)
        y_bar = np.sum(w[:, :, None] * Y_knn, axis=1) / np.maximum(w_sum, 1e-12)
        Z_next = (1.0 - eta) * Z + eta * y_bar
        Z = np.where(has_any[:, None], Z_next, Z)
        if record_traj and (t in (9, steps - 1)):
            traj.append(Z.copy())

    mean_ext_frac = ext_partner_accum / steps
    # Frozen pre-registered self-bubble isolation criterion: mean active external virtual-neighbor fraction < 0.15
    self_bubbles = mean_ext_frac < 0.15
    # Connected attractor graph using pre-registered radius min(0.85 * s, 1.25 * R_d * s) = 0.85 * s (since 1.25*R_d > 3.5)
    # Note: on curved 1D manifolds after T=45 steps, let's check PREREGISTRATION exact wording:
    # "merge terminal positions within 0.85 s, assign connected components of size < 3 to outlier class -1;
    #  for TOI_Droplet_Dance, edges additionally require non-zero Droplet overlap ||x_i^(T) - x_j^(T)|| <= 1.25 R s
    #  and trajectory self-bubble points with mean active external virtual-neighbor fraction < 0.15 stay unmerged"
    labels = connected_components_labels(Z, radius=0.85 * s, min_size=3, forced_outliers=self_bubbles)
    return labels, Z, traj, mean_ext_frac


# ---------------- Dataset Generators (B1, B2, B3) ----------------

def gen_b1_twomoons_outliers(rng):
    n_clean = 300
    n_out = 30
    n1 = n_clean // 2
    n2 = n_clean - n1
    th1 = rng.uniform(0.0, math.pi, size=n1)
    m1 = np.column_stack([np.cos(th1), np.sin(th1)]) + rng.normal(0.0, 0.07, size=(n1, 2))
    th2 = rng.uniform(0.0, math.pi, size=n2)
    m2 = np.column_stack([1.0 - np.cos(th2), 0.5 - np.sin(th2)]) + rng.normal(0.0, 0.07, size=(n2, 2))
    X_clean = np.vstack([m1, m2])
    y_clean = np.concatenate([np.zeros(n1, dtype=np.int64), np.ones(n2, dtype=np.int64)])

    outliers = []
    while len(outliers) < n_out:
        cand = np.array([rng.uniform(-3.5, 4.5), rng.uniform(-3.0, 3.5)])
        if np.min(np.linalg.norm(X_clean - cand[None, :], axis=1)) > 0.60:
            outliers.append(cand)
    X_out = np.array(outliers, dtype=np.float64)
    X = np.vstack([X_clean, X_out])
    y = np.concatenate([y_clean, np.full(n_out, -1, dtype=np.int64)])
    return X, y


def gen_b2_rings_core_outliers(rng):
    n_outer, n_mid, n_core, n_out = 160, 120, 70, 35
    th_o = rng.uniform(0.0, 2.0 * math.pi, size=n_outer)
    ro = 2.20 + rng.normal(0.0, 0.07, size=n_outer)
    X_o = np.column_stack([ro * np.cos(th_o), ro * np.sin(th_o)])

    th_m = rng.uniform(0.0, 2.0 * math.pi, size=n_mid)
    rm = 1.15 + rng.normal(0.0, 0.06, size=n_mid)
    X_m = np.column_stack([rm * np.cos(th_m), rm * np.sin(th_m)])

    X_c = rng.normal(0.0, 0.12, size=(n_core, 2))
    X_clean = np.vstack([X_o, X_m, X_c])
    y_clean = np.concatenate([
        np.zeros(n_outer, dtype=np.int64),
        np.ones(n_mid, dtype=np.int64),
        np.full(n_core, 2, dtype=np.int64),
    ])

    outliers = []
    while len(outliers) < n_out:
        cand = rng.uniform(-5.0, 5.0, size=2)
        if np.linalg.norm(cand) > 3.00:
            outliers.append(cand)
    X_out = np.array(outliers, dtype=np.float64)
    X = np.vstack([X_clean, X_out])
    y = np.concatenate([y_clean, np.full(n_out, -1, dtype=np.int64)])
    return X, y


def gen_b3_highdim_d16_outliers(rng):
    d = 16
    n_per = 80
    n_out = 32
    centers = np.zeros((4, d), dtype=np.float64)
    centers[0, 0:4] = [2.2, 2.2, 0.0, 0.0]
    centers[1, 0:4] = [-2.2, 2.2, 0.0, 0.0]
    centers[2, 0:4] = [0.0, -2.2, 2.2, 0.0]
    centers[3, 0:4] = [0.0, -2.2, -2.2, 0.0]

    # Anisotropic covariance: stretched along first two cluster axes (0.45), tight along ambient 12 dims (0.18)
    scales = np.full(d, 0.18, dtype=np.float64)
    scales[0:4] = 0.42

    X_list, y_list = [], []
    for c in range(4):
        Xc = centers[c][None, :] + rng.normal(0.0, 1.0, size=(n_per, d)) * scales[None, :]
        X_list.append(Xc)
        y_list.append(np.full(n_per, c, dtype=np.int64))
    X_clean = np.vstack(X_list)
    y_clean = np.concatenate(y_list)
    # Scattered gross outliers with random signs in [6, 10]^16 so they do not form a tight single cluster
    signs = rng.choice([-1.0, 1.0], size=(n_out, d))
    X_out = signs * rng.uniform(6.0, 10.0, size=(n_out, d))
    X = np.vstack([X_clean, X_out])
    y = np.concatenate([y_clean, np.full(n_out, -1, dtype=np.int64)])
    return X, y


def run_clustering_benchmark(name: str, gen_fn, seeds: int = 20, save_portrait: bool = False):
    print(f"\n=== Experiment 3B ({name}, seeds={seeds}) ===")
    methods = [
        "Horn_Gottlieb_QC",
        "Gaussian_MeanShift",
        "Gaussian_Dance_kNN",
        "TOI_Droplet_Dance",
    ]
    unsup_ari = {m: [] for m in methods}
    oracle_ari = {m: [] for m in methods}
    unsup_clean_ari = {m: [] for m in methods}
    unsup_out_f1 = {m: [] for m in methods}

    portrait_data = None

    for seed in range(seeds):
        rng = np.random.default_rng(20261300 + 100 * (hash(name) % 97) + seed)
        # Use deterministic offset per benchmark name instead of Python randomized hash
        bench_offset = {"B1_TwoMoons_Outliers": 100, "B2_RingsCore_Outliers": 200, "B3_HighDim_d16_Outliers": 300}[name]
        rng = np.random.default_rng(20261300 + bench_offset + seed)

        X, y_true = gen_fn(rng)
        clean_mask = y_true != -1
        h_ref = mad_ref_scale(X)
        s_grid = np.geomspace(0.20, 1.80, 12) * h_ref

        # Unsupervised J_{1/2}(s) scale selection
        j_scores = [j12_toi_scale_score(X, float(s), rng) for s in s_grid]
        best_j_idx = int(np.argmax(j_scores))

        grid_aris = {m: [] for m in methods}
        grid_clean_aris = {m: [] for m in methods}
        grid_f1s = {m: [] for m in methods}

        for idx_s, s in enumerate(s_grid):
            rec = save_portrait and (seed == 0) and (idx_s == best_j_idx)
            s_val = float(s)

            lbl_qc, z_qc, traj_qc = run_horn_gottlieb_qc(X, s_val, steps=60, record_traj=rec)
            lbl_ms, _ = run_gaussian_meanshift(X, s_val, steps=60)
            lbl_gd, z_gd, traj_gd = run_gaussian_dance_knn(
                X, s_val, np.random.default_rng(90000 + bench_offset + 20 * seed + idx_s),
                m=2048, k=16, eta=0.35, steps=45, record_traj=rec
            )
            lbl_td, z_td, traj_td, ext_frac = run_toi_droplet_dance(
                X, s_val, np.random.default_rng(95000 + bench_offset + 20 * seed + idx_s),
                m=2048, k=16, eta=0.35, steps=45, record_traj=rec
            )

            preds = {
                "Horn_Gottlieb_QC": lbl_qc,
                "Gaussian_MeanShift": lbl_ms,
                "Gaussian_Dance_kNN": lbl_gd,
                "TOI_Droplet_Dance": lbl_td,
            }
            for m, lp in preds.items():
                grid_aris[m].append(adjusted_rand_index(y_true, lp))
                grid_clean_aris[m].append(adjusted_rand_index(y_true[clean_mask], lp[clean_mask]))
                grid_f1s[m].append(outlier_f1(y_true, lp))

            if rec:
                portrait_data = {
                    "s_selected": s_val,
                    "X": X.tolist(),
                    "y_true": y_true.tolist(),
                    "traj_Horn_Gottlieb_QC": [t.tolist() for t in traj_qc],
                    "labels_Horn_Gottlieb_QC": lbl_qc.tolist(),
                    "traj_Gaussian_Dance": [t.tolist() for t in traj_gd],
                    "labels_Gaussian_Dance": lbl_gd.tolist(),
                    "traj_TOI_Droplet_Dance": [t.tolist() for t in traj_td],
                    "labels_TOI_Droplet_Dance": lbl_td.tolist(),
                    "ext_partner_frac": ext_frac.tolist(),
                }

        for m in methods:
            unsup_ari[m].append(grid_aris[m][best_j_idx])
            oracle_ari[m].append(max(grid_aris[m]))
            unsup_clean_ari[m].append(grid_clean_aris[m][best_j_idx])
            unsup_out_f1[m].append(grid_f1s[m][best_j_idx])

    summary = {}
    for m in methods:
        u_arr = np.array(unsup_ari[m])
        o_arr = np.array(oracle_ari[m])
        c_arr = np.array(unsup_clean_ari[m])
        f_arr = np.array(unsup_out_f1[m])
        summary[m] = {
            "mean_unsup_ARI": float(np.mean(u_arr)),
            "se_unsup_ARI": float(np.std(u_arr, ddof=1) / math.sqrt(seeds)),
            "mean_oracle_ARI": float(np.mean(o_arr)),
            "se_oracle_ARI": float(np.std(o_arr, ddof=1) / math.sqrt(seeds)),
            "mean_clean_ARI": float(np.mean(c_arr)),
            "mean_outlier_F1": float(np.mean(f_arr)),
        }
        print(
            f"  {m:20s} | Unsup_ARI={summary[m]['mean_unsup_ARI']:.4f}±{summary[m]['se_unsup_ARI']:.4f}"
            f" | Oracle_ARI={summary[m]['mean_oracle_ARI']:.4f} | Clean_ARI={summary[m]['mean_clean_ARI']:.4f}"
            f" | Outlier_F1={summary[m]['mean_outlier_F1']:.4f}"
        )
    return {"summary": summary, "portrait": portrait_data}


def main():
    t0 = time.time()
    res_b0 = run_b0_drift_verification()
    res_b1 = run_clustering_benchmark("B1_TwoMoons_Outliers", gen_b1_twomoons_outliers, seeds=20, save_portrait=True)
    res_b2 = run_clustering_benchmark("B2_RingsCore_Outliers", gen_b2_rings_core_outliers, seeds=20, save_portrait=False)
    res_b3 = run_clustering_benchmark("B3_HighDim_d16_Outliers", gen_b3_highdim_d16_outliers, seeds=20, save_portrait=False)

    elapsed = time.time() - t0
    payload = {
        "elapsed_sec": elapsed,
        "B0_drift_law": res_b0,
        "B1_twomoons_outliers": res_b1,
        "B2_ringscore_outliers": res_b2,
        "B3_highdim_d16_outliers": res_b3,
    }
    out_path = Path(__file__).resolve().parent / "results_move3_exp3b.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved Experiment 3B results to {out_path} in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
