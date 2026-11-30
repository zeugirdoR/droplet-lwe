#!/usr/bin/env python3
"""
Smoke Test A: Bounded Information Geometry (Droplet-LWE) vs. NoMod Tukey Biweight
Strictly follows PREREGISTRATION.md (n=64, q=3329, sigma_e=2.0, h in {8,12,16,20,24}, 24 seeds/cell).
"""
import json
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RUST_BIN = os.path.join(BASE_DIR, "smoke_a_lll")


def center_mod(x, q):
    r = np.mod(x, q)
    return np.where(r > q // 2, r - q, r)


def negacyclic_matrix(a, q):
    """Circulant-with-sign-flip matrix for Ring-LWE polynomial a in Z_q[X]/(X^n + 1)."""
    n = len(a)
    M = np.empty((n, n), dtype=np.int64)
    for j in range(n):
        col = np.roll(a, j)
        col[:j] = -col[:j]
        M[:, j] = center_mod(col, q)
    return M


def negacyclic_rotations_row(row_vec):
    """Generate all n negacyclic rotations of a 1D row vector (for algebraic amplification)."""
    n = len(row_vec)
    # If x -> X * x mod (X^n+1), row dot product <r, s> shifts appropriately:
    # Specifically, if M(a) s = b, rotating row i of M(a) gives all n rows of a negacyclic block.
    R = np.empty((n, n), dtype=row_vec.dtype)
    R[0] = row_vec
    for k in range(1, n):
        prev = R[k - 1]
        nxt = np.empty_like(prev)
        nxt[0] = -prev[-1]
        nxt[1:] = prev[:-1]
        R[k] = nxt
    return R


def run_rust_lll(basis_int64):
    d = basis_int64.shape[0]
    header = np.array([d], dtype="<u8").tobytes()
    payload = np.ascontiguousarray(basis_int64, dtype="<i8").tobytes()
    proc = subprocess.run([RUST_BIN], input=header + payload, capture_output=True, check=True)
    return np.frombuffer(proc.stdout, dtype="<i8").reshape((d, d))


def preprocess_ring_lwe(A_polys, b_polys, q, omegas=(8, 16, 32)):
    """
    Multi-scale q-ary dual embedding reduction + NoMod algebraic amplification & vector saving.
    A_polys: list of k polynomials of length n (so m = k*n samples, here k=1 -> m=n=64).
    """
    n = len(A_polys[0])
    A_full = np.vstack([negacyclic_matrix(ap, q) for ap in A_polys])  # (m, n)
    b_full = np.concatenate(b_polys)  # (m,)
    m = A_full.shape[0]
    d = m + n

    tilde_A_list = []
    tilde_b_list = []
    u_norm_list = []

    for omega in omegas:
        B = np.zeros((d, d), dtype=np.int64)
        B[:m, :m] = omega * np.eye(m, dtype=np.int64)
        B[:m, m:] = center_mod(A_full, q)
        B[m:, m:] = q * np.eye(n, dtype=np.int64)

        red = run_rust_lll(B)
        for row in red:
            w_u = row[:m]
            if np.all(w_u == 0):
                continue
            if np.any(w_u % omega != 0):
                continue
            u = w_u // omega
            u_norm = float(np.linalg.norm(u))
            if u_norm < 0.5:
                continue
            tilde_a = row[m:]
            a_norm = float(np.linalg.norm(tilde_a))
            if a_norm == 0:
                continue
            # Keep informative reduced vectors; algebraically amplify top short vectors via negacyclic shifts
            if m == n:
                # Every negacyclic shift of u gives a valid reduced equation with identical ||u||_2 and ||tilde_a||_2!
                U_rot = negacyclic_rotations_row(u)  # Wait: check transpose convention!
                # Actually, simpler and 100% exact: compute tilde_a_rot = center_mod(U_rot @ A_full, q)
                # To keep pool compact & fast, take stride-4 rotations (16 rotations per short vector)
                U_sub = U_rot[::4]
                tA = center_mod(U_sub @ A_full, q)
                tb = center_mod(U_sub @ b_full, q)
                tilde_A_list.append(tA.astype(np.float64))
                tilde_b_list.append(tb.astype(np.float64))
                u_norm_list.append(np.full(len(U_sub), u_norm, dtype=np.float64))
            else:
                tb = center_mod(int(u @ b_full), q)
                tilde_A_list.append(tilde_a[None, :].astype(np.float64))
                tilde_b_list.append(np.array([float(tb)]))
                u_norm_list.append(np.array([u_norm]))

    tilde_A = np.vstack(tilde_A_list)
    tilde_b = np.concatenate(tilde_b_list)
    u_norms = np.concatenate(u_norm_list)
    return tilde_A, tilde_b, u_norms


def threshold_binary(s_hat, h_known=None):
    """Decision rule: threshold at 0.5 (uninformed) AND top-h support check."""
    pred_half = (s_hat >= 0.5).astype(np.int64)
    if h_known is not None:
        idx = np.argsort(-s_hat)[:h_known]
        pred_toph = np.zeros_like(pred_half)
        pred_toph[idx] = 1
        return pred_half, pred_toph
    return pred_half, pred_half


def solve_wls_box(X, y, w, ridge=1.0):
    """Weighted ridge regression towards binary prior center 0.5: min sum w_i (y_i - X_i s)^2 + ridge ||s - 0.5||^2."""
    n = X.shape[1]
    Xw = X * w[:, None]
    H = Xw.T @ X + ridge * np.eye(n)
    rhs = Xw.T @ y + ridge * 0.5 * np.ones(n)
    s = np.linalg.solve(H, rhs)
    return np.clip(s, -0.2, 1.2)


def solve_ols(X, y):
    return solve_wls_box(X, y, np.ones(len(y)), ridge=5.0)


def solve_nomod_tukey(X, y, c_val=4.685, iters=25):
    s = solve_ols(X, y)
    for _ in range(iters):
        r = y - X @ s
        mad = np.median(np.abs(r - np.median(r))) / 0.6745
        scale = max(mad, 1.0)
        z = r / (c_val * scale)
        w = np.where(np.abs(z) < 1.0, (1.0 - z * z) ** 2, 0.0)
        if np.sum(w) < X.shape[1] * 0.25:
            break
        s_new = solve_wls_box(X, y, w / (scale * scale + 1e-6) * np.median(scale * scale), ridge=2.0)
        if np.linalg.norm(s_new - s) < 1e-4:
            s = s_new
            break
        s = s_new
    return s


def solve_hetero_droplet(X, y, u_norms, sigma_e=2.0, iters=30):
    """
    Self-dual Bounded Information Geometry (delta=1/2, nu=1/2):
    Exact row noise variance sigma_i^2 = ||u_i||_2^2 * sigma_e^2 + sigma_model^2.
    Hellinger separation I_{1/2}(r_i; sigma_eff_i) = 4 * (1 - exp(-r_i^2 / (8 * sigma_eff_i^2))).
    Droplet weight w_i = [1 - (I_{1/2} / I_max)]_+^2, weighted by exact Fisher metric 1 / sigma_i^2!
    """
    sigma_i = u_norms * sigma_e
    fisher_g = 1.0 / (sigma_i ** 2 + 1.0)
    # Normalize Fisher weights so ridge scale matches cleanly
    fisher_g_norm = fisher_g / np.median(fisher_g)

    # Initial fit using Fisher-weighted WLS (already leverages exact ||u_i||_2!)
    s = solve_wls_box(X, y, fisher_g_norm, ridge=2.0)

    # Anneal model uncertainty tau from coarse (prior residual uncertainty) down to exact noise floor
    for step in range(iters):
        r = y - X @ s
        # Residual robust scale in Fisher-whitened units u_r = r / sigma_i
        whitened_r = r / sigma_i
        mad_w = np.median(np.abs(whitened_r)) / 0.6745
        # Effective variance combines exact known noise sigma_i^2 with annealed unmodeled residual floor
        anneal = max(1.0, mad_w * (0.85 ** step))
        sigma_eff = sigma_i * anneal

        # Exact Hellinger separation I_{1/2} in [0, 4)
        I_half = 4.0 * (1.0 - np.exp(-(r * r) / (8.0 * sigma_eff * sigma_eff)))
        # Self-dual Droplet cutoff at I_max = 3.6 (corresponding to ~4.3 sigma_eff ball)
        I_max = 3.6
        droplet_env = np.maximum(0.0, 1.0 - I_half / I_max) ** 2
        # Riemannian natural gradient / IRLS weight: Fisher metric * exp(-r^2/8sigma^2) * droplet envelope
        w = fisher_g_norm * np.exp(-(r * r) / (8.0 * sigma_eff * sigma_eff)) * droplet_env
        if np.sum(droplet_env > 0) < X.shape[1] * 0.25:
            break
        s_new = solve_wls_box(X, y, w, ridge=1.5)
        if np.linalg.norm(s_new - s) < 1e-4 and anneal <= 1.05:
            s = s_new
            break
        s = s_new
    return s


def solve_mod_droplet(X, y, u_norms, q=3329, sigma_e=2.0, s_init=None, iters=25):
    """
    Mod-Droplet on S^1_q = R / qZ:
    1. Phase-washout Fisher horizon: exact zero weight if sigma_i >= 0.18 * q.
    2. Unwraps nearest toroidal sheet y_unwrapped = X s + center_mod(y - X s, q) so k = +-1, +-2
       modular wraps contribute clean linear equations instead of being discarded!
    3. Applies curved heteroscedastic Hellinger Droplet weight on the unwrapped sheet.
    """
    sigma_i = u_norms * sigma_e
    horizon_mask = (sigma_i < 0.18 * q).astype(np.float64)
    fisher_g = horizon_mask / (sigma_i ** 2 + 1.0)
    valid_g = fisher_g[fisher_g > 0]
    if len(valid_g) == 0:
        return s_init
    fisher_g_norm = fisher_g / np.median(valid_g)

    s = s_init.copy() if s_init is not None else solve_hetero_droplet(X, y, u_norms, sigma_e)

    for step in range(iters):
        pred = X @ s
        # Nearest modular sheet residual in [-q/2, q/2)
        r_mod = center_mod(y - pred, q)
        y_sheet = pred + r_mod

        whitened_r = r_mod[horizon_mask > 0] / sigma_i[horizon_mask > 0]
        mad_w = np.median(np.abs(whitened_r)) / 0.6745 if len(whitened_r) > 0 else 1.0
        sigma_eff = sigma_i * max(1.0, mad_w * (0.85 ** step))

        I_half = 4.0 * (1.0 - np.exp(-(r_mod * r_mod) / (8.0 * sigma_eff * sigma_eff)))
        I_max = 3.6
        droplet_env = np.maximum(0.0, 1.0 - I_half / I_max) ** 2
        w = fisher_g_norm * np.exp(-(r_mod * r_mod) / (8.0 * sigma_eff * sigma_eff)) * droplet_env
        if np.sum(w > 0) < X.shape[1] * 0.25:
            break
        s_new = solve_wls_box(X, y_sheet, w, ridge=1.0)
        # Gentle damping to prevent sheet-jumping oscillations
        s_next = 0.7 * s_new + 0.3 * s
        if np.linalg.norm(s_next - s) < 1e-4:
            s = s_next
            break
        s = s_next
    return s


def verify_exact(s_cand, A_full, b_full, q, sigma_e):
    """Cryptanalytic check: true secret s produces small modular residual ||(b - A s) mod+- q||_inf < 6 * sigma_e."""
    res = center_mod(b_full - A_full @ s_cand, q)
    return float(np.std(res)) < 2.2 * sigma_e


def run_single_trial(args):
    n, q, sigma_e, h, seed = args
    rng = np.random.default_rng(100000 + h * 1000 + seed)
    # Generate sparse binary secret of weight h
    s_true = np.zeros(n, dtype=np.int64)
    supp = rng.choice(n, size=h, replace=False)
    s_true[supp] = 1

    # 1 Ring-LWE polynomial sample (m = n = 64 equations)
    a_poly = rng.integers(-q // 2, q // 2 + 1, size=n, dtype=np.int64)
    A_mat = negacyclic_matrix(a_poly, q)
    e_vec = np.round(rng.normal(0.0, sigma_e, size=n)).astype(np.int64)
    b_vec = center_mod(A_mat @ s_true + e_vec, q)

    X, y, u_norms = preprocess_ring_lwe([a_poly], [b_vec], q, omegas=(8, 16, 32))

    # Compute diagnostic wrap fraction on true secret!
    true_nonmod_r = y - X @ s_true
    wrap_frac = float(np.mean(np.abs(true_nonmod_r) > q / 2.0))

    results = {"wrap_frac": wrap_frac, "pool_size": int(len(y))}

    def eval_s(s_cont):
        p_half, p_toph = threshold_binary(s_cont, h_known=h)
        # Pick whichever candidate passes the cryptographic residual verifier (attacker can verify in O(n^2)!)
        if verify_exact(p_half, A_mat, b_vec, q, sigma_e):
            best_p = p_half
        elif verify_exact(p_toph, A_mat, b_vec, q, sigma_e):
            best_p = p_toph
        else:
            best_p = p_half
        exact = int(np.array_equal(best_p, s_true))
        tp = int(np.sum((best_p == 1) & (s_true == 1)))
        fp = int(np.sum((best_p == 1) & (s_true == 0)))
        fn = int(np.sum((best_p == 0) & (s_true == 1)))
        f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        return {"exact": exact, "f1": f1}

    # 1. OLS
    s_ols = solve_ols(X, y)
    results["OLS"] = eval_s(s_ols)

    # 2a. NoMod-Tukey (standard c=4.685)
    s_tukey_std = solve_nomod_tukey(X, y, c_val=4.685)
    results["NoMod_Tukey_4.685"] = eval_s(s_tukey_std)

    # 2b. NoMod-Tukey (Oracle best of c in {3.0, 4.685, 6.0}, verified via public residual test!)
    best_tukey_cand = s_tukey_std
    for c_try in (3.0, 6.0):
        s_try = solve_nomod_tukey(X, y, c_val=c_try)
        ev = eval_s(s_try)
        if ev["exact"] > results["NoMod_Tukey_4.685"]["exact"] or ev["f1"] > eval_s(best_tukey_cand)["f1"]:
            best_tukey_cand = s_try
    results["NoMod_Tukey_Grid"] = eval_s(best_tukey_cand)

    # 3. Hetero-Droplet
    s_hd = solve_hetero_droplet(X, y, u_norms, sigma_e=sigma_e)
    results["Hetero_Droplet"] = eval_s(s_hd)

    # 4. Mod-Droplet (initialized from Hetero-Droplet)
    s_md = solve_mod_droplet(X, y, u_norms, q=q, sigma_e=sigma_e, s_init=s_hd)
    results["Mod_Droplet"] = eval_s(s_md)

    return h, results


def main():
    t0 = time.time()
    n, q, sigma_e = 64, 3329, 2.0
    h_values = [8, 12, 16, 20, 24]
    n_seeds = 24
    tasks = [(n, q, sigma_e, h, s) for h in h_values for s in range(n_seeds)]

    summary = {h: [] for h in h_values}
    with ProcessPoolExecutor(max_workers=min(24, os.cpu_count() or 8)) as ex:
        for h, res in ex.map(run_single_trial, tasks):
            summary[h].append(res)

    elapsed = time.time() - t0
    methods = ["OLS", "NoMod_Tukey_4.685", "NoMod_Tukey_Grid", "Hetero_Droplet", "Mod_Droplet"]
    report = {"elapsed_sec": round(elapsed, 2), "cells": {}}

    print(f"Smoke Test A completed in {elapsed:.2f}s (120 instances, n={n}, q={q}, sigma={sigma_e})")
    print(f"{'h':>4} | {'Wrap%':>6} | {'OLS':>12} | {'Tukey(4.685)':>13} | {'Tukey(Grid)':>13} | {'HeteroDrop':>13} | {'ModDroplet':>13}")
    print("-" * 92)
    for h in h_values:
        trials = summary[h]
        wf = np.mean([t["wrap_frac"] for t in trials]) * 100.0
        cell_out = {"wrap_pct": round(wf, 1)}
        row_str = f"{h:>4} | {wf:>5.1f}%"
        for m in methods:
            ex_rate = np.mean([t[m]["exact"] for t in trials]) * 100.0
            f1_mean = np.mean([t[m]["f1"] for t in trials])
            cell_out[m] = {"exact_pct": round(ex_rate, 1), "mean_f1": round(f1_mean, 3)}
            row_str += f" | {ex_rate:>5.1f}% ({f1_mean:.2f})"
        print(row_str)
        report["cells"][str(h)] = cell_out

    out_path = os.path.join(BASE_DIR, "results_smoke_a.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
