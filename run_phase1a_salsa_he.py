#!/usr/bin/env python3
"""
Phase 1A-II: Scaled Droplet-LWE vs. NoMod in the SALSA / Homomorphic-Encryption Modulus Regime (N=128, 256)
Strictly implements PREREGISTRATION_PHASE1A_SALSA_HE.md:
  - Overflow-safe split-int64 modular arithmetic up to q = 2^30+3
  - Paired public Ring-LWE lattice pools reduced once per trial via flatter + 80-bit longdouble BKZ-20
  - Matched B=64 Multi-Start Hostile Red-Team Ablations across Binary, Ternary, and Exact Ternary-Error LWE
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_FLATTER = os.path.join(BASE_DIR, "bin", "flatter")
LOCAL_STRAT = os.path.join(BASE_DIR, ".local_flatter", "share", "default.json")


def detect_reducers():
    flatter_bin = LOCAL_FLATTER if os.path.isfile(LOCAL_FLATTER) and os.access(LOCAL_FLATTER, os.X_OK) else shutil.which("flatter")
    fplll_bin = shutil.which("fplll")
    return {"flatter": flatter_bin, "fplll": fplll_bin}


def center_mod_np(x, q):
    r = np.mod(x, q)
    return np.where(r > q // 2, r - q, r)


def safe_mod_matmul(U, M_mat, q):
    """
    Exact overflow-safe (U @ M_mat) mod+- q in int64 even when q ~ 2^30 and ||U||_inf ~ 10^8!
    Splits U mod q into 15-bit chunks so each chunk matmul stays < 256 * 32768 * 2^30 < 9e15 << INT64_MAX.
    """
    U_mod = np.mod(U, q).astype(np.int64)
    M_mod = np.mod(M_mat, q).astype(np.int64)
    acc = np.zeros((U.shape[0], M_mat.shape[1]) if M_mat.ndim == 2 else (U.shape[0],), dtype=np.int64)
    shift_mult = 1
    rem = U_mod
    while np.any(rem != 0):
        chunk = rem & 0x7FFF
        rem = rem >> 15
        term = np.mod(chunk @ M_mod, q)
        acc = np.mod(acc + np.mod(term * shift_mult, q), q)
        shift_mult = (shift_mult * 32768) % q
    return np.where(acc > q // 2, acc - q, acc)


def center_mod_torch_f64(x, q):
    qf = float(q)
    r = torch.remainder(x, qf)
    return torch.where(r > (qf * 0.5), r - qf, r)


def negacyclic_matrix(a_poly, q):
    n = len(a_poly)
    M = np.empty((n, n), dtype=np.int64)
    for j in range(n):
        col = np.roll(a_poly, j)
        col[:j] = -col[:j]
        M[:, j] = center_mod_np(col, q)
    return M


def negacyclic_rotations(u_vec, stride=4):
    n = len(u_vec)
    out = []
    curr = u_vec.copy()
    for rot in range(n):
        if rot % stride == 0:
            out.append(curr.copy())
        nxt = np.empty_like(curr)
        nxt[0] = -curr[-1]
        nxt[1:] = curr[:-1]
        curr = nxt
    return np.vstack(out)


def format_fplll_matrix(B):
    lines = ["[" + " ".join(str(int(v)) for v in row) + "]" for row in B]
    return "[\n" + "\n".join(lines) + "\n]\n"


def parse_fplll_matrix(text, d_cols):
    rows = []
    for line in text.splitlines():
        s = line.strip().lstrip("[").rstrip("]").strip()
        if not s:
            continue
        vals = [int(tok) for tok in s.split()]
        if len(vals) == d_cols:
            rows.append(vals)
    return np.array(rows, dtype=np.int64)


def reduce_single_lattice_task(args):
    """Reduces public Ring-LWE matrix A^(trial) across omega scales via flatter + 80-bit BKZ-20."""
    N, q, trial, omegas, bkz_beta, rot_stride, max_pool, omp_threads, reducers = args
    lat_seed = 9000000 + 1000 * N + trial
    rng = np.random.default_rng(lat_seed)
    a_poly = rng.integers(-q // 2, q // 2 + 1, size=N, dtype=np.int64)
    A_orig = negacyclic_matrix(a_poly, q)
    d = 2 * N

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(omp_threads)

    seen_u = set()
    U_list, tA_list, u2_list, u1_list, a2_list = [], [], [], [], []

    for omega in omegas:
        B = np.zeros((d, d), dtype=np.int64)
        B[:N, :N] = omega * np.eye(N, dtype=np.int64)
        B[:N, N:] = A_orig
        B[N:, N:] = q * np.eye(N, dtype=np.int64)

        bases = []
        p_flat = subprocess.run(
            [reducers["flatter"]],
            input=format_fplll_matrix(B),
            text=True,
            capture_output=True,
            env=env,
            check=True,
            timeout=120,
        )
        B_flat = parse_fplll_matrix(p_flat.stdout, d)
        bases.append(B_flat)

        if reducers["fplll"] is not None and bkz_beta > 0:
            cmd = [
                reducers["fplll"],
                "-a", "bkz",
                "-b", str(bkz_beta),
                "-f", "longdouble",
                "-bkzautoabort",
                "-bkzmaxloops", "2",
            ]
            if os.path.isfile(LOCAL_STRAT):
                cmd.extend(["-s", LOCAL_STRAT])
            try:
                p_bkz = subprocess.run(
                    cmd,
                    input=p_flat.stdout,
                    text=True,
                    capture_output=True,
                    env=env,
                    timeout=90,
                )
                if p_bkz.returncode in (0, 8, 9) and "[" in p_bkz.stdout:
                    bases.append(parse_fplll_matrix(p_bkz.stdout, d))
            except subprocess.TimeoutExpired:
                pass

        for red_B in bases:
            for row in red_B:
                w_u = row[:N]
                if np.all(w_u == 0) or np.any(w_u % omega != 0):
                    continue
                u = w_u // omega
                u_norm2 = float(np.linalg.norm(u.astype(np.float64)))
                if u_norm2 < 0.5:
                    continue
                tilde_a = row[N:]
                a_norm2 = float(np.linalg.norm(tilde_a.astype(np.float64)))
                if a_norm2 < 0.5:
                    continue
                nz = np.flatnonzero(u)
                sign_c = 1 if u[nz[0]] > 0 else -1
                key = (u * sign_c).tobytes()
                if key in seen_u:
                    continue
                seen_u.add(key)

                u_norm1 = float(np.sum(np.abs(u.astype(np.float64))))
                U_rot = negacyclic_rotations(u, stride=rot_stride)
                tA = safe_mod_matmul(U_rot, A_orig, q)
                U_list.append(U_rot)
                tA_list.append(tA.astype(np.float64))
                u2_list.append(np.full(len(U_rot), u_norm2, dtype=np.float64))
                u1_list.append(np.full(len(U_rot), u_norm1, dtype=np.float64))
                a2_list.append(np.full(len(U_rot), a_norm2, dtype=np.float64))

    U_pool = np.vstack(U_list)
    X_pool = np.vstack(tA_list)
    u2_pool = np.concatenate(u2_list)
    u1_pool = np.concatenate(u1_list)
    a2_pool = np.concatenate(a2_list)

    # Keep shortest ||tilde_a||_2 vectors (minimizes wrap rate across all estimators equally!)
    if len(u2_pool) > max_pool:
        keep = np.argsort(a2_pool)[:max_pool]
        U_pool = U_pool[keep]
        X_pool = X_pool[keep]
        u2_pool = u2_pool[keep]
        u1_pool = u1_pool[keep]

    return trial, {
        "A_orig": A_orig,
        "U_pool": U_pool,
        "X_pool": X_pool,
        "u_norms2": u2_pool,
        "u_norms1": u1_pool,
    }


def batched_wls_box(X, Y_target, W, prior_mean, clip_lo, clip_hi, ridge_abs):
    """
    Exact Bayesian MAP Weighted Ridge Regression in float64:
    When row weights W are normalized so a typical row has weight ~1 (multiplied by M_scale = median(sigma^2)),
    passing ridge_abs = prior_precision * M_scale keeps the MAP objective 100% invariant across all moduli q!
    """
    B, M = W.shape
    N = X.shape[1]
    col_energy = float(torch.mean(X * X).item()) * (M / float(N))
    ridge_val = max(float(ridge_abs), 1e-8 * col_energy)
    eye = torch.eye(N, device=X.device, dtype=X.dtype).unsqueeze(0)
    chunk = 32 if X.is_cuda else 8
    out_chunks = []
    for start in range(0, B, chunk):
        Wc = W[start : start + chunk]
        Yc = Y_target[start : start + chunk]
        Xw = X.unsqueeze(0) * Wc.unsqueeze(2)
        H = torch.matmul(Xw.transpose(1, 2), X.unsqueeze(0)) + ridge_val * eye
        rhs = torch.matmul(Xw.transpose(1, 2), Yc.unsqueeze(2)).squeeze(2) + (ridge_val * prior_mean)
        Sc = torch.linalg.solve(H, rhs)
        out_chunks.append(torch.clamp(Sc, clip_lo, clip_hi))
    return torch.cat(out_chunks, dim=0)


def quantize_and_verify(S_batch, A_orig_np, b_orig_np, q, stype, etype, h):
    S_np = S_batch.detach().cpu().numpy()
    cands = []
    if stype == 0:
        cands.append((S_np >= 0.5).astype(np.int64))
        idx = np.argsort(-S_np, axis=1)[:, :h]
        c_top = np.zeros_like(S_np, dtype=np.int64)
        np.put_along_axis(c_top, idx, 1, axis=1)
        cands.append(c_top)
    else:
        for thr in (0.35, 0.50):
            cands.append(np.where(S_np >= thr, 1, np.where(S_np <= -thr, -1, 0)).astype(np.int64))
        idx = np.argsort(-np.abs(S_np), axis=1)[:, :h]
        c_top = np.zeros_like(S_np, dtype=np.int64)
        signs = np.where(np.take_along_axis(S_np, idx, axis=1) >= 0.0, 1, -1)
        np.put_along_axis(c_top, idx, signs, axis=1)
        cands.append(c_top)

    C_all = np.vstack(cands)
    pred = safe_mod_matmul(C_all, A_orig_np.T, q)
    res = center_mod_np(b_orig_np[None, :] - pred, q)
    stds = np.std(res.astype(np.float64), axis=1)
    if etype == 1:
        linf = np.max(np.abs(res), axis=1)
        metric = stds + np.where(linf <= 1, 0.0, 1e6 + linf)
        best_idx = int(np.argmin(metric))
    else:
        best_idx = int(np.argmin(stds))
    return C_all[best_idx], float(stds[best_idx])


def build_multistart_seeds(X, y, s_anchor, B, prior_mean, clip_lo, clip_hi, seed, ridge_abs, weights_for_ransac=None):
    device = X.device
    M, N = X.shape
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    S_list = [
        s_anchor.unsqueeze(0),
        torch.full((1, N), prior_mean, device=device, dtype=X.dtype),
    ]
    n_sub = B // 2 - 2
    if n_sub > 0:
        W_sub = torch.zeros((n_sub, M), device=device, dtype=X.dtype)
        probs = (weights_for_ransac / weights_for_ransac.sum()).cpu().to(torch.float32) if weights_for_ransac is not None else torch.ones(M) / M
        for b in range(n_sub):
            idx = torch.multinomial(probs, num_samples=min(M, N), replacement=False, generator=gen).to(device)
            W_sub[b, idx] = weights_for_ransac[idx] if weights_for_ransac is not None else 1.0
        Y_rep = y.unsqueeze(0).expand(n_sub, M)
        S_sub = batched_wls_box(X, Y_rep, W_sub, prior_mean, clip_lo, clip_hi, ridge_abs=2.0 * ridge_abs)
        S_list.append(S_sub)

    n_hop = B - sum(x.shape[0] for x in S_list)
    if n_hop > 0:
        noise = torch.randn((n_hop, N), generator=gen, dtype=torch.float32).to(device=device, dtype=X.dtype)
        scales = torch.linspace(0.18, 0.55, steps=n_hop, device=device, dtype=X.dtype).unsqueeze(1)
        S_hop = torch.clamp(s_anchor.unsqueeze(0) + scales * noise, clip_lo, clip_hi)
        S_list.append(S_hop)

    return torch.cat(S_list, dim=0)


@torch.no_grad()
def solve_single_cell_instance(eval_args):
    suite_name, N, q, stype, etype, h, trial, lat_data, B_multistart, device_str = eval_args
    if device_str == "cpu":
        torch.set_num_threads(1)
    device = torch.device(device_str)

    seed = 5000000 + 10000 * N + 1000 * stype + 500 * etype + 25 * h + trial
    rng = np.random.default_rng(seed)

    s_true = np.zeros(N, dtype=np.int64)
    supp = rng.choice(N, size=h, replace=False)
    if stype == 0:
        s_true[supp] = 1
    else:
        n_pos = h // 2
        perm = rng.permutation(supp)
        s_true[perm[:n_pos]] = 1
        s_true[perm[n_pos:]] = -1

    if etype == 0:
        sigma_e = 2.0
        e_orig = np.round(rng.normal(0.0, sigma_e, size=N)).astype(np.int64)
    else:
        sigma_e = math.sqrt(2.0 / 3.0)
        e_orig = rng.integers(-1, 2, size=N, dtype=np.int64)

    A_orig = lat_data["A_orig"]
    b_orig = center_mod_np(safe_mod_matmul(A_orig, s_true[:, None], q).ravel() + e_orig, q)
    y_np = safe_mod_matmul(lat_data["U_pool"], b_orig[:, None], q).ravel().astype(np.float64)

    X = torch.tensor(lat_data["X_pool"], device=device, dtype=torch.float64)
    y = torch.tensor(y_np, device=device, dtype=torch.float64)
    u_norms2 = torch.tensor(lat_data["u_norms2"], device=device, dtype=torch.float64)
    u_norms1 = torch.tensor(lat_data["u_norms1"], device=device, dtype=torch.float64)
    s_true_t = torch.tensor(s_true, device=device, dtype=torch.float64)

    M = X.shape[0]
    prior_mean = 0.5 if stype == 0 else 0.0
    clip_lo = -0.2 if stype == 0 else -1.2
    clip_hi = 1.2 if stype == 0 else 1.2

    true_nonmod_r = y - (X @ s_true_t)
    wrap_frac = float((torch.abs(true_nonmod_r) > (q / 2.0)).to(torch.float64).mean().item())

    def score_batch(S_b):
        best_p, best_std = quantize_and_verify(S_b, A_orig, b_orig, q, stype, etype, h)
        exact = int(np.array_equal(best_p, s_true))
        nz_pred = best_p != 0
        nz_true = s_true != 0
        tp = int(np.sum((best_p == s_true) & nz_true))
        fp = int(np.sum(nz_pred & (best_p != s_true)))
        fn = int(np.sum(nz_true & (best_p != s_true)))
        f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        return {"exact": exact, "f1": round(f1, 4), "res_std": round(best_std, 3)}

    Y_1 = y.unsqueeze(0)
    ols_scale2 = float(torch.median(y * y).item())
    S_ols = batched_wls_box(X, Y_1, torch.ones((1, M), device=device, dtype=torch.float64), prior_mean, clip_lo, clip_hi, ridge_abs=2.0 * ols_scale2)

    sigma_i = u_norms2 * sigma_e
    fisher_g = 1.0 / (sigma_i * sigma_i + 1.0)
    med_fg = float(torch.median(fisher_g).item())
    med_sig2 = 1.0 / max(med_fg, 1e-18)
    fisher_g_norm = fisher_g / med_fg
    S_fwls = batched_wls_box(X, Y_1, fisher_g_norm.unsqueeze(0), prior_mean, clip_lo, clip_hi, ridge_abs=2.0 * med_sig2)

    def run_tukey_batched(S_init, c_val=4.685, iters=28):
        S = S_init.clone()
        B_cur = S.shape[0]
        Y_b = y.unsqueeze(0).expand(B_cur, M)
        for step in range(iters):
            R = Y_b - torch.matmul(S, X.T)
            med = torch.median(R, dim=1, keepdim=True).values
            mad = torch.median(torch.abs(R - med), dim=1, keepdim=True).values / 0.6745
            scale = torch.clamp(mad, min=1.0)
            med_s2 = float(torch.median(scale * scale).item())
            anneal = max(1.0, 2.2 * (0.85 ** step))
            Z = R / (c_val * scale * anneal)
            W = torch.where(torch.abs(Z) < 1.0, (1.0 - Z * Z) ** 2, torch.zeros_like(Z))
            valid_rows = (W > 0).sum(dim=1) >= max(8, int(N * 0.25))
            if not torch.any(valid_rows):
                break
            W_safe = torch.where(valid_rows.unsqueeze(1), W, torch.ones_like(W) * 1e-4)
            S_new = batched_wls_box(X, Y_b, W_safe, prior_mean, clip_lo, clip_hi, ridge_abs=1.5 * med_s2)
            S = torch.where(valid_rows.unsqueeze(1), S_new, S)
        return S

    S_tukey_grid = torch.cat([run_tukey_batched(S_ols, c_val=c) for c in (3.0, 4.685, 6.0)], dim=0)

    tuk_r = y - (X @ S_tukey_grid[1])
    tuk_mad2 = float((torch.median(torch.abs(tuk_r)) / 0.6745).item() ** 2)
    S_init_tukey64 = build_multistart_seeds(
        X, y, S_tukey_grid[1], B_multistart, prior_mean, clip_lo, clip_hi, seed + 11, ridge_abs=1.5 * max(tuk_mad2, 1.0), weights_for_ransac=None
    )
    b3 = B_multistart // 3
    S_tukey_64 = torch.cat([
        S_tukey_grid,
        run_tukey_batched(S_init_tukey64[:b3], c_val=3.0, iters=26),
        run_tukey_batched(S_init_tukey64[b3 : 2 * b3], c_val=4.685, iters=26),
        run_tukey_batched(S_init_tukey64[2 * b3 :], c_val=6.0, iters=26),
    ], dim=0)

    def run_hetero_droplet_batched(S_init, iters=28):
        S = S_init.clone()
        B_cur = S.shape[0]
        Y_b = y.unsqueeze(0).expand(B_cur, M)
        sig_row = sigma_i.unsqueeze(0)
        l1_row = u_norms1.unsqueeze(0)
        fg_row = fisher_g_norm.unsqueeze(0)
        for step in range(iters):
            R = Y_b - torch.matmul(S, X.T)
            abs_R = torch.abs(R)
            whitened = abs_R / sig_row
            mad_w = torch.median(whitened, dim=1, keepdim=True).values / 0.6745
            anneal = torch.clamp(mad_w * (0.85 ** step), min=1.0)
            sig_eff = sig_row * anneal
            exponent = -(R * R) / (8.0 * sig_eff * sig_eff)
            I_half = 4.0 * (1.0 - torch.exp(exponent))
            droplet_env = torch.clamp(1.0 - I_half / 3.6, min=0.0) ** 2
            if etype == 1:
                l1_wall = l1_row * torch.clamp(anneal, min=1.05) + 0.5
                box_env = torch.clamp(1.0 - (abs_R / l1_wall) ** 2, min=0.0)
                droplet_env = droplet_env * box_env
            W = fg_row * torch.exp(exponent) * droplet_env
            valid_rows = (droplet_env > 0).sum(dim=1) >= max(8, int(N * 0.25))
            if not torch.any(valid_rows):
                break
            W_safe = torch.where(valid_rows.unsqueeze(1), W, fg_row * 1e-4)
            S_new = batched_wls_box(X, Y_b, W_safe, prior_mean, clip_lo, clip_hi, ridge_abs=1.5 * med_sig2)
            S = torch.where(valid_rows.unsqueeze(1), S_new, S)
        return S

    S_hd1 = run_hetero_droplet_batched(S_fwls, iters=28)

    horizon_mask = (sigma_i < 0.18 * q).to(torch.float64)
    fg_mod = horizon_mask / (sigma_i * sigma_i + 1.0)
    pos_fg = fg_mod[fg_mod > 0]
    med_pos_fg = float(torch.median(pos_fg).item()) if len(pos_fg) > 0 else 1.0
    med_mod_sig2 = 1.0 / max(med_pos_fg, 1e-18)
    fg_mod_norm = fg_mod / med_pos_fg

    def run_mod_droplet_batched(S_init, iters=26, use_l1_wall=True):
        if len(pos_fg) == 0:
            return S_init
        S = S_init.clone()
        sig_row = sigma_i.unsqueeze(0)
        l1_row = u_norms1.unsqueeze(0)
        fg_row = fg_mod_norm.unsqueeze(0)
        h_bool = horizon_mask > 0
        for step in range(iters):
            Pred = torch.matmul(S, X.T)
            R_mod = center_mod_torch_f64(y.unsqueeze(0) - Pred, q)
            abs_R = torch.abs(R_mod)
            Y_sheet = Pred + R_mod
            whitened = abs_R[:, h_bool] / sigma_i[h_bool].unsqueeze(0)
            mad_w = torch.median(whitened, dim=1, keepdim=True).values / 0.6745
            anneal = torch.clamp(mad_w * (0.85 ** step), min=1.0)
            sig_eff = sig_row * anneal
            exponent = -(R_mod * R_mod) / (8.0 * sig_eff * sig_eff)
            I_half = 4.0 * (1.0 - torch.exp(exponent))
            droplet_env = torch.clamp(1.0 - I_half / 3.6, min=0.0) ** 2
            if etype == 1 and use_l1_wall:
                l1_wall = l1_row * torch.clamp(anneal, min=1.05) + 0.5
                box_env = torch.clamp(1.0 - (abs_R / l1_wall) ** 2, min=0.0)
                droplet_env = droplet_env * box_env
            W = fg_row * torch.exp(exponent) * droplet_env
            valid_rows = (W > 0).sum(dim=1) >= max(8, int(N * 0.25))
            if not torch.any(valid_rows):
                break
            W_safe = torch.where(valid_rows.unsqueeze(1), W, fg_row * 1e-4)
            S_new = batched_wls_box(X, Y_sheet, W_safe, prior_mean, clip_lo, clip_hi, ridge_abs=1.0 * med_mod_sig2)
            S_damped = 0.72 * S_new + 0.28 * S
            S = torch.where(valid_rows.unsqueeze(1), S_damped, S)
        return S

    S_md1 = run_mod_droplet_batched(S_hd1, iters=26, use_l1_wall=True)

    S_init_drop64 = build_multistart_seeds(
        X, y, S_hd1[0], B_multistart, prior_mean, clip_lo, clip_hi, seed + 29, ridge_abs=1.5 * med_sig2, weights_for_ransac=fisher_g_norm
    )
    S_polished64 = run_hetero_droplet_batched(S_init_drop64, iters=7)
    S_polished_plus = torch.cat([S_hd1, S_polished64[:-1]], dim=0)
    S_md_64_l2 = run_mod_droplet_batched(S_polished_plus, iters=26, use_l1_wall=False)
    S_md_64 = run_mod_droplet_batched(S_polished_plus, iters=26, use_l1_wall=True) if etype == 1 else S_md_64_l2

    return {
        "suite": suite_name,
        "N": N,
        "q": q,
        "h": h,
        "trial": trial,
        "wrap_frac": wrap_frac,
        "median_sigma_over_q": float(torch.median(sigma_i).item() / q),
        "scores": {
            "OLS": score_batch(S_ols),
            "Fisher_WLS": score_batch(S_fwls),
            "NoMod_Tukey_Oracle1": score_batch(S_tukey_grid),
            "NoMod_Tukey_64": score_batch(S_tukey_64),
            "Hetero_Droplet_1": score_batch(S_hd1),
            "Mod_Droplet_1": score_batch(S_md1),
            "Mod_Droplet_64_L2": score_batch(S_md_64_l2),
            "Mod_Droplet_64": score_batch(S_md_64),
        },
    }


def run_tier_campaign(tier_name, N, q, n_trials, omegas, h_list, suites, bkz_beta, max_pool, omp_lat, lat_workers, solve_workers, B_multistart):
    reducers = detect_reducers()
    cuda_ok = torch.cuda.is_available()
    t0 = time.time()

    print(f"\n[{tier_name}] Step 1/2: Reducing {n_trials} public Ring-LWE lattices (N={N}, q={q}, omegas={omegas}, BKZ-{bkz_beta})...", flush=True)
    lat_tasks = [(N, q, tr, omegas, bkz_beta, 4, max_pool, omp_lat, reducers) for tr in range(n_trials)]
    lattices = {}
    with ProcessPoolExecutor(max_workers=lat_workers) as pool:
        for tr, ldata in pool.map(reduce_single_lattice_task, lat_tasks):
            lattices[tr] = ldata
            print(f"  Lattice {len(lattices)}/{n_trials} reduced ({time.time() - t0:.1f}s)", flush=True)

    eval_tasks = []
    dev_str = "cuda:0" if cuda_ok else "cpu"
    for sname, stype, etype in suites:
        for h in h_list:
            for tr in range(n_trials):
                eval_tasks.append((sname, N, q, stype, etype, h, tr, lattices[tr], B_multistart, dev_str))

    print(f"[{tier_name}] Step 2/2: Solving {len(eval_tasks)} pre-registered LWE instances (B={B_multistart})...", flush=True)
    records = []
    if cuda_ok:
        for idx, t in enumerate(eval_tasks, 1):
            records.append(solve_single_cell_instance(t))
    else:
        with ProcessPoolExecutor(max_workers=solve_workers) as pool:
            for idx, rec in enumerate(pool.map(solve_single_cell_instance, eval_tasks), 1):
                records.append(rec)
                if idx % 40 == 0 or idx == len(eval_tasks):
                    print(f"  Solved {idx}/{len(eval_tasks)} instances ({time.time() - t0:.1f}s)", flush=True)

    elapsed = time.time() - t0
    methods = [
        "OLS",
        "Fisher_WLS",
        "NoMod_Tukey_Oracle1",
        "NoMod_Tukey_64",
        "Hetero_Droplet_1",
        "Mod_Droplet_1",
        "Mod_Droplet_64_L2",
        "Mod_Droplet_64",
    ]
    grouped = {}
    for r in records:
        grouped.setdefault((r["suite"], r["h"]), []).append(r)

    out = {"tier": tier_name, "N": N, "q": q, "elapsed_sec": round(elapsed, 2), "suites": {}}
    cur_s = None
    for (sname, h) in sorted(grouped.keys()):
        if sname != cur_s:
            cur_s = sname
            out["suites"][sname] = {}
            sig_q = float(np.mean([x["median_sigma_over_q"] for x in grouped[(sname, h)]]))
            print(f"\n=== {sname} (N={N}, q={q}, median sigma_i/q = {sig_q:.4f}) ===")
            print(
                f"{'h':>4} | {'Wrap%':>6} | {'OLS':>6} | {'FishWLS':>7} | {'Tukey1*':>8} | "
                f"{'Tukey64':>8} | {'HetDrop1':>8} | {'ModDrop1':>8} | {'Mod64_L2':>9} | {'ModDrop64':>10}"
            )
            print("-" * 100)
        rows = grouped[(sname, h)]
        wf = float(np.mean([x["wrap_frac"] for x in rows]) * 100.0)
        cell = {"wrap_pct": round(wf, 1), "n_trials": len(rows)}
        vals = []
        for m in methods:
            ex = float(np.mean([x["scores"][m]["exact"] for x in rows]) * 100.0)
            f1 = float(np.mean([x["scores"][m]["f1"] for x in rows]))
            cell[m] = {"exact_pct": round(ex, 1), "mean_f1": round(f1, 3)}
            vals.append(ex)
        out["suites"][sname][str(h)] = cell
        print(
            f"{h:>4} | {wf:>5.1f}% | {vals[0]:>5.1f}% | {vals[1]:>6.1f}% | {vals[2]:>7.1f}% | "
            f"{vals[3]:>7.1f}% | {vals[4]:>7.1f}% | {vals[5]:>7.1f}% | {vals[6]:>8.1f}% | {vals[7]:>9.1f}%"
        )

    out_path = os.path.join(BASE_DIR, f"results_salsa_he_{tier_name.lower()}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path} in {elapsed:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", choices=["128", "256", "all"], default="128")
    parser.add_argument("--multistart", type=int, default=64)
    args = parser.parse_args()

    if args.tier in ("128", "all"):
        run_tier_campaign(
            tier_name="HE128",
            N=128,
            q=262147,
            n_trials=16,
            omegas=(8, 16, 32),
            h_list=(12, 20, 28, 36, 44),
            suites=[
                ("HE128_Bin_Gauss", 0, 0),
                ("HE128_Tern_Gauss", 1, 0),
                ("HE128_Tern_TernErr", 1, 1),
            ],
            bkz_beta=20,
            max_pool=2048,
            omp_lat=4,
            lat_workers=6,
            solve_workers=22,
            B_multistart=args.multistart,
        )

    if args.tier in ("256", "all"):
        run_tier_campaign(
            tier_name="SALSA256",
            N=256,
            q=1073741827,
            n_trials=12,
            omegas=(16, 32),
            h_list=(12, 20, 28, 36, 48),
            suites=[
                ("SALSA256_Bin_Gauss", 0, 0),
                ("SALSA256_Tern_TernErr", 1, 1),
            ],
            bkz_beta=20,
            max_pool=2560,
            omp_lat=8,
            lat_workers=3,
            solve_workers=20,
            B_multistart=args.multistart,
        )


if __name__ == "__main__":
    main()
