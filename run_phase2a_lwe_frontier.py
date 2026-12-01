#!/usr/bin/env python3
"""
Phase 2A (droplet-lwe):
  Part 1 (Offensive): Lattice-Guided Sparse-Support Toroidal Seeding + 1-Opt Z_q Polish on SALSA-256 (h=12, 16, 20, 24)
                      with strict Hostile Red-Team Parity (NoMod_Tukey_Guided_1024 gets identical priors, anchors, seeds, IHT, & 1-opt).
  Part 2 (Defensive): Native Zero-Tail Self-Dual Discrete TOI Droplet Noise Sampler (|e| <= 5, Var = 4.0)
                      vs. Standard Discrete Gaussian Noise (sigma_e = 2.0) — Divergence & Concrete Security Equivalence at N=128.
Strictly implements PREREGISTRATION_PHASE2A_LWE.md.
"""
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_phase2a_lwe")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import run_phase1a_salsa_he as base
import run_phase1a_dense1024 as d1024

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# Defensive Zero-Tail Self-Dual (nu=1/2) Discrete TOI Droplet Noise Distribution
# ---------------------------------------------------------------------------
def build_selfdual_discrete_droplet(target_var=4.0):
    """
    Calibrate R > 0 so P(k) proportional to [1 - (k/R)^2]_+^2 on Z has exact variance target_var.
    For target_var = 4.0 (sigma_e = 2.0), R ~ 5.3885 -> deterministic compact support {-5, ..., +5}.
    """
    lo, hi = 1.5, 25.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        K_max = int(math.ceil(mid))
        ks = np.arange(-K_max, K_max + 1, dtype=np.float64)
        u = np.maximum(0.0, 1.0 - (ks / mid) ** 2) ** 2
        p = u / np.sum(u)
        var = float(np.sum((ks ** 2) * p))
        if var < target_var:
            lo = mid
        else:
            hi = mid
    R_star = 0.5 * (lo + hi)
    K_supp = int(math.floor(R_star - 1e-12))
    ks = np.arange(-K_supp, K_supp + 1, dtype=np.int64)
    u = np.maximum(0.0, 1.0 - (ks.astype(np.float64) / R_star) ** 2) ** 2
    p_drop = u / np.sum(u)

    # Compare against exact Discrete Gaussian D_{Z, sigma} on [-40, 40]
    sigma = math.sqrt(target_var)
    ks_wide = np.arange(-40, 41, dtype=np.int64)
    g_raw = np.exp(-(ks_wide.astype(np.float64) ** 2) / (2.0 * target_var))
    p_gauss_wide = g_raw / np.sum(g_raw)
    var_gauss = float(np.sum((ks_wide.astype(np.float64) ** 2) * p_gauss_wide))

    # Align on wide grid for exact KL, Hellinger I_{1/2}, and Renyi R_2(P_drop || P_gauss)
    p_d_wide = np.zeros_like(p_gauss_wide)
    for k_val, pk in zip(ks, p_drop):
        p_d_wide[k_val + 40] = pk

    mask = p_d_wide > 0
    kl_dg = float(np.sum(p_d_wide[mask] * np.log(p_d_wide[mask] / p_gauss_wide[mask])))
    i_half = float(2.0 * np.sum((np.sqrt(p_d_wide) - np.sqrt(p_gauss_wide)) ** 2))
    renyi_2 = float(np.log(np.sum((p_d_wide[mask] ** 2) / p_gauss_wide[mask])))
    gauss_tail_gt5 = float(np.sum(p_gauss_wide[np.abs(ks_wide) > K_supp]))

    metrics = {
        "R_horizon": round(R_star, 5),
        "hard_support_bound": K_supp,
        "droplet_variance": round(float(np.sum((ks.astype(np.float64) ** 2) * p_drop)), 6),
        "discrete_gaussian_variance": round(var_gauss, 6),
        "KL_Droplet_to_Gauss_nats": round(kl_dg, 6),
        "Hellinger_I_half": round(i_half, 6),
        "Renyi_R2_divergence_nats": round(renyi_2, 6),
        "gaussian_tail_mass_outside_support": round(gauss_tail_gt5, 6),
    }
    return ks, p_drop, metrics


# ---------------------------------------------------------------------------
# Fast 1-Opt Discrete Coordinate-Swap Z_q Polisher (Identical for Tukey & Droplet)
# ---------------------------------------------------------------------------
def polish_discrete_1opt(cands_np, A_orig_np, b_orig_np, q, stype, etype, h):
    """
    Given K quantized candidates (K, N), perform 2 rounds of exact Z_q coordinate-swap / flip 1-opt
    search on the top 4 candidates. Runs in ~2 ms in int64/float64.
    """
    pred = base.safe_mod_matmul(cands_np, A_orig_np.T, q)
    res = base.center_mod_np(b_orig_np[None, :] - pred, q)
    stds = np.std(res.astype(np.float64), axis=1)
    order = np.argsort(stds)[:4]

    best_vec = cands_np[order[0]].copy()
    best_std = float(stds[order[0]])
    N = A_orig_np.shape[1]

    # Precompute A_orig columns mod q for O(N^2) rank-1 residual updates
    A_T = A_orig_np.T  # (N, N)
    for idx in order:
        s_cur = cands_np[idx].copy()
        r_cur = res[idx].copy()  # b - A s_cur mod+- q
        cur_score = float(np.sum(r_cur.astype(np.float64) ** 2))

        for _round in range(3):
            improved = False
            if stype == 0:
                # Binary secret of Hamming weight h: swap one 1-bit out and one 0-bit in
                ones = np.where(s_cur == 1)[0]
                zeros = np.where(s_cur == 0)[0]
                if len(ones) == 0 or len(zeros) == 0:
                    break
                # Evaluate removing each 1-bit: r_without_i = r_cur + A[:, i]
                R_rem = base.center_mod_np(r_cur[None, :] + A_T[ones], q)  # (h, N)
                # Pick top-6 suspicious 1-bits against all 0-bits
                rem_scores = np.sum(R_rem.astype(np.float64) ** 2, axis=1)
                cand_ones = ones[np.argsort(rem_scores)[:min(6, len(ones))]]
                best_swap = None
                for i_out in cand_ones:
                    r_base = r_cur + A_T[i_out]
                    R_try = base.center_mod_np(r_base[None, :] - A_T[zeros], q)  # (N-h, N)
                    sc_try = np.sum(R_try.astype(np.float64) ** 2, axis=1)
                    j_min = int(np.argmin(sc_try))
                    if sc_try[j_min] < cur_score - 1.0:
                        cur_score = float(sc_try[j_min])
                        best_swap = (i_out, int(zeros[j_min]), R_try[j_min])
                if best_swap is not None:
                    i_out, j_in, r_new = best_swap
                    s_cur[i_out] = 0
                    s_cur[j_in] = 1
                    r_cur = r_new
                    improved = True
            else:
                # Ternary secret: test single-coordinate changes in {-1, 0, 1}
                nz = np.where(s_cur != 0)[0]
                zr = np.where(s_cur == 0)[0]
                if len(nz) == 0 or len(zr) == 0:
                    break
                R_rem = base.center_mod_np(r_cur[None, :] + s_cur[nz, None] * A_T[nz], q)
                cand_nz = nz[np.argsort(np.sum(R_rem.astype(np.float64) ** 2, axis=1))[:min(6, len(nz))]]
                best_swap = None
                for i_out in cand_nz:
                    r_base = r_cur + s_cur[i_out] * A_T[i_out]
                    for sgn in (-1, 1):
                        R_try = base.center_mod_np(r_base[None, :] - sgn * A_T[zr], q)
                        sc_try = np.sum(R_try.astype(np.float64) ** 2, axis=1)
                        j_min = int(np.argmin(sc_try))
                        if sc_try[j_min] < cur_score - 1.0:
                            cur_score = float(sc_try[j_min])
                            best_swap = (i_out, int(zr[j_min]), sgn, R_try[j_min])
                if best_swap is not None:
                    i_out, j_in, sgn, r_new = best_swap
                    s_cur[i_out] = 0
                    s_cur[j_in] = sgn
                    r_cur = r_new
                    improved = True
            if not improved:
                break

        std_cur = float(np.std(r_cur.astype(np.float64)))
        if etype == 1 and np.max(np.abs(r_cur)) > 1:
            std_cur += 1e6
        if std_cur < best_std:
            best_std = std_cur
            best_vec = s_cur.copy()

    return best_vec, best_std


def quantize_top_candidates(S_t, h, stype):
    S_np = S_t.detach().cpu().numpy()
    cands = []
    if stype == 0:
        cands.append((S_np >= 0.5).astype(np.int64))
        idx = np.argsort(-S_np, axis=1)[:, :h]
        c_top = np.zeros_like(S_np, dtype=np.int64)
        np.put_along_axis(c_top, idx, 1, axis=1)
        cands.append(c_top)
    else:
        cands.append(np.clip(np.round(S_np), -1, 1).astype(np.int64))
        idx = np.argsort(-np.abs(S_np), axis=1)[:, :h]
        c_top = np.zeros_like(S_np, dtype=np.int64)
        signs = np.where(np.take_along_axis(S_np, idx, axis=1) >= 0.0, 1, -1)
        np.put_along_axis(c_top, idx, signs, axis=1)
        cands.append(c_top)
    return np.vstack(cands)


def build_guided_sparse_seeds(X, y, s_short, row_weights, B, h, stype, clip_lo, clip_hi, seed):
    """
    Identical seed generator shared by NoMod_Tukey_Guided_1024 and Mod_Droplet_Guided_1024:
      - Uses shortest-35% ||a_tilde_i||_2 low-wrap equations to score marginal coordinate correlations
      - Samples B=1024 sparse discrete/continuous support hypotheses of cardinality [h, 2h]
    """
    device = X.device
    M, N = X.shape
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    a_norms = torch.linalg.norm(X, dim=1)
    k_short = max(N // 2, int(0.35 * M))
    short_idx = torch.topk(-a_norms, k=k_short).indices
    Xs = X[short_idx]
    ys = y[short_idx]
    ws = row_weights[short_idx]
    ws = ws / torch.clamp(ws.mean(), min=1e-12)

    # Marginal correlation score on low-wrap short rows + anchor magnitude
    col_norm = torch.clamp(torch.sqrt((ws.unsqueeze(1) * Xs * Xs).sum(dim=0)), min=1e-9)
    corr = (Xs.T @ (ws * ys)) / col_norm
    corr_std = torch.clamp(corr.std(), min=1e-9)
    z_corr = corr / corr_std

    if stype == 0:
        score = z_corr + 1.5 * (s_short / torch.clamp(s_short.std(), min=0.05))
    else:
        score = torch.abs(z_corr) + 1.5 * (torch.abs(s_short) / torch.clamp(s_short.std(), min=0.05))

    p0 = (float(h) / float(N)) if stype == 0 else 0.0
    S_out = torch.zeros((B, N), device=device, dtype=X.dtype)
    S_out[0] = s_short
    S_out[1] = p0

    # Generate B - 2 sparse-support seeds across inverse temperatures beta in [0.4, 4.5]
    betas = torch.linspace(0.4, 4.5, steps=B - 2)
    score_cpu = score.cpu()
    sign_hint = torch.where(corr.cpu() + s_short.cpu() >= 0.0, 1.0, -1.0).to(X.dtype)

    for b_idx in range(B - 2):
        beta = float(betas[b_idx].item())
        logits = beta * score_cpu
        logits = logits - logits.max()
        probs = torch.softmax(logits, dim=0).to(torch.float32)
        k_supp = min(N, max(h, int(round(h * (1.0 + 0.65 * ((b_idx % 7) / 6.0))))))
        chosen = torch.multinomial(probs, num_samples=k_supp, replacement=False, generator=gen)
        vec = torch.zeros(N, dtype=X.dtype)
        amp = 0.75 + 0.25 * float(torch.rand(1, generator=gen).item())
        if stype == 0:
            vec[chosen] = amp
        else:
            # Flip 15% of signs randomly to explore +/-1 ambiguities
            flips = torch.where(torch.rand(k_supp, generator=gen) < 0.15, -1.0, 1.0).to(X.dtype)
            vec[chosen] = amp * sign_hint[chosen] * flips
        # Blend 25% of seeds with s_short
        if b_idx % 4 == 0:
            vec = 0.65 * vec + 0.35 * s_short.cpu()
        S_out[b_idx + 2] = torch.clamp(vec.to(device), clip_lo, clip_hi)

    return S_out


def apply_soft_iht(S, h, step, total_steps, stype):
    """Identical soft top-K support attenuation applied to BOTH Guided Tukey and Guided Mod-Droplet."""
    N = S.shape[1]
    if h > N // 3:
        return S
    frac = float(step) / max(1.0, float(total_steps - 1))
    K_keep = min(N, max(int(round(1.35 * h)), int(round((3.8 - 2.4 * frac) * h))))
    atten = 0.88 - 0.30 * frac  # 0.88 -> 0.58 gentle shrinkage on tail N - K_keep coords
    mags = S if stype == 0 else torch.abs(S)
    thresh = torch.topk(mags, k=K_keep, dim=1).values[:, -1:]
    return torch.where(mags >= thresh, S, S * atten)


@torch.no_grad()
def solve_phase2a_instance(eval_args):
    suite_name, N, q, stype, etype, h, trial, lat_data, droplet_sampler_data = eval_args
    torch.set_num_threads(1)
    device = torch.device("cpu")

    seed = 8000000 + 10000 * N + 1000 * stype + 500 * etype + 25 * h + trial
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
    elif etype == 1:
        sigma_e = math.sqrt(2.0 / 3.0)
        e_orig = rng.integers(-1, 2, size=N, dtype=np.int64)
    else:
        # etype == 2: Native Zero-Tail Discrete TOI Droplet Noise (|e| <= 5, Var = 4.0)
        ks_d, p_d = droplet_sampler_data
        sigma_e = 2.0
        e_orig = rng.choice(ks_d, size=N, replace=True, p=p_d).astype(np.int64)

    A_orig = lat_data["A_orig"]
    b_orig = base.center_mod_np(base.safe_mod_matmul(A_orig, s_true[:, None], q).ravel() + e_orig, q)
    y_np = base.safe_mod_matmul(lat_data["U_pool"], b_orig[:, None], q).ravel().astype(np.float64)

    X = torch.tensor(lat_data["X_pool"], device=device, dtype=torch.float64)
    y = torch.tensor(y_np, device=device, dtype=torch.float64)
    u_norms2 = torch.tensor(lat_data["u_norms2"], device=device, dtype=torch.float64)
    u_norms1 = torch.tensor(lat_data["u_norms1"], device=device, dtype=torch.float64)
    s_true_t = torch.tensor(s_true, device=device, dtype=torch.float64)

    M = X.shape[0]
    p0_true = (float(h) / float(N)) if stype == 0 else 0.0
    clip_lo = -0.15 if stype == 0 else -1.15
    clip_hi = 1.15 if stype == 0 else 1.15

    true_nonmod_r = y - (X @ s_true_t)
    wrap_frac = float((torch.abs(true_nonmod_r) > (q / 2.0)).to(torch.float64).mean().item())

    def eval_cands(S_t, use_1opt=True):
        cands = quantize_top_candidates(S_t, h, stype)
        if use_1opt:
            best_p, best_std = polish_discrete_1opt(cands, A_orig, b_orig, q, stype, 1 if etype == 1 else 0, h)
        else:
            best_p, best_std = base.quantize_and_verify(S_t, A_orig, b_orig, q, stype, 1 if etype == 1 else 0, h)
        exact = int(np.array_equal(best_p, s_true))
        nz_pred = best_p != 0
        nz_true = s_true != 0
        tp = int(np.sum((best_p == s_true) & nz_true))
        fp = int(np.sum(nz_pred & (best_p != s_true)))
        fn = int(np.sum(nz_true & (best_p != s_true)))
        f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        return {"exact": exact, "f1": round(f1, 4), "res_std": round(best_std, 3)}

    eye_N = torch.eye(N, device=device, dtype=torch.float64)

    # Shortest-35% row mask for clean low-wrap warm-start anchor (shared by Guided Tukey & Guided Droplet)
    a_norms = torch.linalg.norm(X, dim=1)
    short_mask = (a_norms <= torch.quantile(a_norms, 0.35)).to(torch.float64)

    ols_scale2 = float(torch.median(y * y).item())
    H_ols = (X.T @ X) + max(2.5 * ols_scale2, 1e-6 * float(torch.mean(X * X).item()) * M / N) * eye_N
    P_ols = torch.linalg.inv(H_ols)

    sigma_i = u_norms2 * sigma_e
    horizon_mask = (sigma_i < 0.18 * q).to(torch.float64)
    fg_mod = horizon_mask / (sigma_i * sigma_i + 1.0)
    pos_fg = fg_mod[fg_mod > 0]
    med_pos_fg = float(torch.median(pos_fg).item()) if len(pos_fg) > 0 else 1.0
    med_mod_sig2 = 1.0 / max(med_pos_fg, 1e-18)
    fg_mod_norm = fg_mod / med_pos_fg

    H_fisher = ((X * fg_mod_norm.unsqueeze(1)).T @ X) + (1.8 * med_mod_sig2) * eye_N
    P_fisher = torch.linalg.inv(H_fisher)

    # Clean shortest-row anchors:
    s_short_tuk = base.batched_wls_box(X, y.unsqueeze(0), short_mask.unsqueeze(0), p0_true, clip_lo, clip_hi, ridge_abs=3.0 * ols_scale2)[0]
    s_short_drp = base.batched_wls_box(X, y.unsqueeze(0), (short_mask * fg_mod_norm).unsqueeze(0), p0_true, clip_lo, clip_hi, ridge_abs=2.5 * med_mod_sig2)[0]

    # 1. Baseline: Uninformed NoMod_Tukey_1024 (prior_mean=0.5 / 0.0, standard Phase 1A-III)
    S_uninf = d1024.generate_1024_seeds(X, y, P_ols, torch.ones(M, dtype=torch.float64), s_short_tuk, 1024, 0.5 if stype == 0 else 0.0, clip_lo, clip_hi, seed + 11)
    c_vec = torch.ones((1024, 1), dtype=torch.float64) * 4.685
    c_vec[:340] = 3.0; c_vec[680:] = 6.0
    S_u = S_uninf.clone()
    for step in range(28):
        R = y.unsqueeze(0) - torch.matmul(S_u, X.T)
        mad = torch.clamp(torch.median(torch.abs(R - torch.median(R, dim=1, keepdim=True).values), dim=1, keepdim=True).values / 0.6745, min=1.0)
        Z = R / (c_vec * mad * max(1.0, 2.2 * (0.86 ** step)))
        W = torch.where(torch.abs(Z) < 1.0, (1.0 - Z * Z) ** 2, torch.zeros_like(Z))
        grad = torch.matmul((W / torch.clamp(W.mean(dim=1, keepdim=True), min=0.05)) * R, X)
        S_u = torch.clamp(S_u + 0.65 * torch.matmul(grad, P_ols), clip_lo, clip_hi)
    R_u = y.unsqueeze(0) - torch.matmul(S_u, X.T)
    sc_u = torch.clamp(torch.median(torch.abs(R_u), dim=1, keepdim=True).values / 0.6745, min=1.0)
    loss_u = (1.0 - (1.0 - torch.clamp(torch.abs(R_u) / (c_vec * sc_u), max=1.0) ** 2) ** 3).mean(dim=1)
    top_u = torch.topk(-loss_u, k=16).indices

    def run_tukey_gn(S_init, p_mean, c_val=4.685, iters=22):
        S = S_init.clone()
        Y_b = y.unsqueeze(0).expand(S.shape[0], M)
        for step in range(iters):
            R = Y_b - torch.matmul(S, X.T)
            mad = torch.clamp(torch.median(torch.abs(R - torch.median(R, dim=1, keepdim=True).values), dim=1, keepdim=True).values / 0.6745, min=1.0)
            med_s2 = float(torch.median(mad * mad).item())
            Z = R / (c_val * mad * max(1.0, 2.0 * (0.85 ** step)))
            W = torch.where(torch.abs(Z) < 1.0, (1.0 - Z * Z) ** 2, torch.zeros_like(Z))
            valid = (W > 0).sum(dim=1) >= max(8, int(N * 0.25))
            if not torch.any(valid):
                break
            W_safe = torch.where(valid.unsqueeze(1), W, torch.ones_like(W) * 1e-4)
            S_new = base.batched_wls_box(X, Y_b, W_safe, p_mean, clip_lo, clip_hi, ridge_abs=1.5 * med_s2)
            S = torch.where(valid.unsqueeze(1), S_new, S)
        return S

    S_u_pol = run_tukey_gn(S_u[top_u], 0.5 if stype == 0 else 0.0)

    # 2. Hostile Control: NoMod_Tukey_Guided_1024 (true p0, shortest-row anchor, sparse seeds, soft-IHT, 1-opt)
    S_tk_g = build_guided_sparse_seeds(X, y, s_short_tuk, torch.ones(M, dtype=torch.float64), 1024, h, stype, clip_lo, clip_hi, seed + 22)
    n_steps = 36
    for step in range(n_steps):
        R = y.unsqueeze(0) - torch.matmul(S_tk_g, X.T)
        mad = torch.clamp(torch.median(torch.abs(R - torch.median(R, dim=1, keepdim=True).values), dim=1, keepdim=True).values / 0.6745, min=1.0)
        Z = R / (c_vec * mad * max(1.0, 2.0 * (0.86 ** step)))
        W = torch.where(torch.abs(Z) < 1.0, (1.0 - Z * Z) ** 2, torch.zeros_like(Z))
        grad = torch.matmul((W / torch.clamp(W.mean(dim=1, keepdim=True), min=0.05)) * R, X)
        S_tk_g = torch.clamp(S_tk_g + 0.62 * torch.matmul(grad, P_ols), clip_lo, clip_hi)
        S_tk_g = apply_soft_iht(S_tk_g, h, step, n_steps, stype)

    R_tg = y.unsqueeze(0) - torch.matmul(S_tk_g, X.T)
    sc_tg = torch.clamp(torch.median(torch.abs(R_tg), dim=1, keepdim=True).values / 0.6745, min=1.0)
    loss_tg = (1.0 - (1.0 - torch.clamp(torch.abs(R_tg) / (c_vec * sc_tg), max=1.0) ** 2) ** 3).mean(dim=1)
    top_tg = torch.topk(-loss_tg, k=20).indices
    S_tg_pol = torch.cat([
        run_tukey_gn(S_tk_g[top_tg[:7]], p0_true, c_val=3.0),
        run_tukey_gn(S_tk_g[top_tg[7:14]], p0_true, c_val=4.685),
        run_tukey_gn(S_tk_g[top_tg[14:]], p0_true, c_val=6.0),
    ], dim=0)

    # 3. Mod_Droplet_Guided_1024 (identical p0, sparse seeds, soft-IHT, & 1-opt + curved I_{1/2} Fisher + S^1_q from step 0)
    S_md_g = build_guided_sparse_seeds(X, y, s_short_drp, fg_mod_norm, 1024, h, stype, clip_lo, clip_hi, seed + 22)
    sig_row = sigma_i.unsqueeze(0)
    l1_row = u_norms1.unsqueeze(0)
    fg_row = fg_mod_norm.unsqueeze(0)
    h_bool = horizon_mask > 0

    for step in range(n_steps):
        Pred = torch.matmul(S_md_g, X.T)
        R_cur = base.center_mod_torch_f64(y.unsqueeze(0) - Pred, q)
        abs_R = torch.abs(R_cur)
        whitened = abs_R[:, h_bool] / sigma_i[h_bool].unsqueeze(0)
        mad_w = torch.median(whitened, dim=1, keepdim=True).values / 0.6745
        anneal = torch.clamp(mad_w * (0.87 ** step), min=1.0)
        sig_eff = sig_row * anneal
        exponent = -(R_cur * R_cur) / (8.0 * sig_eff * sig_eff)
        I_half = 4.0 * (1.0 - torch.exp(exponent))
        droplet_env = torch.clamp(1.0 - I_half / 3.6, min=0.0) ** 2
        if etype == 1:
            l1_wall = l1_row * torch.clamp(anneal, min=1.05) + 0.5
            droplet_env = droplet_env * torch.clamp(1.0 - (abs_R / l1_wall) ** 2, min=0.0)
        W = fg_row * torch.exp(exponent) * droplet_env
        active_frac = torch.clamp((droplet_env > 0).to(torch.float64).mean(dim=1, keepdim=True), min=0.06)
        grad = torch.matmul((W / active_frac) * R_cur, X) - (1.2 * med_mod_sig2) * (S_md_g - p0_true)
        S_md_g = torch.clamp(S_md_g + 0.62 * torch.matmul(grad, P_fisher), clip_lo, clip_hi)
        S_md_g = apply_soft_iht(S_md_g, h, step, n_steps, stype)

    R_fin = base.center_mod_torch_f64(y.unsqueeze(0) - torch.matmul(S_md_g, X.T), q)
    I_fin = 4.0 * (1.0 - torch.exp(-(R_fin * R_fin) / (8.0 * sig_row * sig_row)))
    action_md = (fg_row * torch.clamp(I_fin / 3.6, max=1.0)).sum(dim=1)
    top_md = torch.topk(-action_md, k=20).indices

    def run_mod_droplet_gn(S_init, iters=24):
        S = S_init.clone()
        for step in range(iters):
            Pred = torch.matmul(S, X.T)
            R_mod = base.center_mod_torch_f64(y.unsqueeze(0) - Pred, q)
            abs_R = torch.abs(R_mod)
            Y_sheet = Pred + R_mod
            whitened = abs_R[:, h_bool] / sigma_i[h_bool].unsqueeze(0)
            mad_w = torch.median(whitened, dim=1, keepdim=True).values / 0.6745
            anneal = torch.clamp(mad_w * (0.85 ** step), min=1.0)
            sig_eff = sig_row * anneal
            exponent = -(R_mod * R_mod) / (8.0 * sig_eff * sig_eff)
            I_half = 4.0 * (1.0 - torch.exp(exponent))
            droplet_env = torch.clamp(1.0 - I_half / 3.6, min=0.0) ** 2
            if etype == 1:
                l1_wall = l1_row * torch.clamp(anneal, min=1.05) + 0.5
                droplet_env = droplet_env * torch.clamp(1.0 - (abs_R / l1_wall) ** 2, min=0.0)
            W = fg_row * torch.exp(exponent) * droplet_env
            valid = (W > 0).sum(dim=1) >= max(8, int(N * 0.25))
            if not torch.any(valid):
                break
            W_safe = torch.where(valid.unsqueeze(1), W, fg_row * 1e-4)
            S_new = base.batched_wls_box(X, Y_sheet, W_safe, p0_true, clip_lo, clip_hi, ridge_abs=1.0 * med_mod_sig2)
            S = torch.where(valid.unsqueeze(1), 0.72 * S_new + 0.28 * S, S)
        return S

    S_md_pol = run_mod_droplet_gn(S_md_g[top_md], iters=24)

    return {
        "suite": suite_name,
        "h": h,
        "trial": trial,
        "wrap_frac": wrap_frac,
        "scores": {
            "NoMod_Tukey_Uninf_1024": eval_cands(S_u_pol, use_1opt=False),
            "NoMod_Tukey_Guided_1024": eval_cands(S_tg_pol, use_1opt=True),
            "Mod_Droplet_Guided_1024": eval_cands(S_md_pol, use_1opt=True),
        },
    }


def run_suite_block(block_name, N, q, n_lats, draws_per_lat, omegas, suite_configs, bkz_beta, omp_lat, lat_workers, droplet_sampler_data):
    t0 = time.time()
    n_trials = n_lats * draws_per_lat
    reducers = base.detect_reducers()
    print(f"\n[Phase 2A {block_name}] Preparing {n_lats} BKZ-{bkz_beta} lattices (N={N}, q={q})...", flush=True)
    lat_tasks = [(N, q, l_idx, omegas, bkz_beta, 4, 2304, omp_lat, reducers) for l_idx in range(n_lats)]
    lattices = {}
    with ProcessPoolExecutor(max_workers=lat_workers) as pool:
        for l_idx, ldata in pool.map(base.reduce_single_lattice_task, lat_tasks):
            lattices[l_idx] = ldata
    print(f"[Phase 2A {block_name}] {n_lats} lattices ready in {time.time() - t0:.1f}s.", flush=True)

    solve_tasks = []
    for sname, stype, etype, h_list in suite_configs:
        for h in h_list:
            for trial in range(n_trials):
                lat_idx = trial % n_lats
                solve_tasks.append((sname, N, q, stype, etype, h, trial, lattices[lat_idx], droplet_sampler_data))

    with ProcessPoolExecutor(max_workers=22) as pool:
        records = list(pool.map(solve_phase2a_instance, solve_tasks))

    methods = ["NoMod_Tukey_Uninf_1024", "NoMod_Tukey_Guided_1024", "Mod_Droplet_Guided_1024"]
    grouped = {}
    for r in records:
        grouped.setdefault((r["suite"], r["h"]), []).append(r)

    res_out = {}
    cur_s = None
    for (sname, h) in sorted(grouped.keys()):
        if sname != cur_s:
            cur_s = sname
            res_out[sname] = {}
            print(f"\n=== {sname} (N={N}, q={q}) ===", flush=True)
            print(f"{'h':>4} | {'Wrap%':>6} | {'Tukey_Uninf1024':>16} | {'Tukey_Guided1024':>17} | {'ModDrop_Guided1024':>19}", flush=True)
            print("-" * 74, flush=True)
        rows = grouped[(sname, h)]
        wf = float(np.mean([x["wrap_frac"] for x in rows]) * 100.0)
        cell = {"wrap_pct": round(wf, 1), "n_trials": len(rows)}
        vals = []
        for m in methods:
            ex = float(np.mean([x["scores"][m]["exact"] for x in rows]) * 100.0)
            f1 = float(np.mean([x["scores"][m]["f1"] for x in rows]))
            cell[m] = {"exact_pct": round(ex, 1), "mean_f1": round(f1, 3)}
            vals.append(ex)
        res_out[sname][str(h)] = cell
        print(f"{h:>4} | {wf:>5.1f}% | {vals[0]:>15.1f}% | {vals[1]:>16.1f}% | {vals[2]:>18.1f}%", flush=True)

    return res_out, round(time.time() - t0, 2)


def main():
    t_start = time.time()
    ks_d, p_d, drop_metrics = build_selfdual_discrete_droplet(target_var=4.0)
    print("=== Part 2A-Defensive: Zero-Tail Self-Dual Discrete TOI Droplet Noise Calibration ===", flush=True)
    print(json.dumps(drop_metrics, indent=2), flush=True)

    # Part 1: Offensive SALSA-256 Sparse Barrier Campaign (4 BKZ-20 lattices x 4 draws = 16 instances/cell)
    salsa_res, salsa_sec = run_suite_block(
        block_name="SALSA256_Guided",
        N=256,
        q=1073741827,
        n_lats=4,
        draws_per_lat=4,
        omegas=(16, 32),
        suite_configs=[
            ("SALSA256G_Bin_Gauss", 0, 0, (12, 16, 20, 24)),
            ("SALSA256G_Tern_TernErr", 1, 1, (12, 16, 20, 24)),
        ],
        bkz_beta=20,
        omp_lat=6,
        lat_workers=4,
        droplet_sampler_data=(ks_d, p_d),
    )

    # Part 2: Defensive Zero-Tail Discrete Droplet Noise vs Discrete Gaussian Security Equivalence (N=128)
    def_res, def_sec = run_suite_block(
        block_name="HE128_Defensive_Sampler",
        N=128,
        q=262147,
        n_lats=8,
        draws_per_lat=2,
        omegas=(8, 16, 32),
        suite_configs=[
            ("HE128_Gaussian_Noise_s2", 0, 0, (44, 56, 64, 72)),
            ("HE128_Droplet_ZeroTail_s2", 0, 2, (44, 56, 64, 72)),
        ],
        bkz_beta=20,
        omp_lat=4,
        lat_workers=4,
        droplet_sampler_data=(ks_d, p_d),
    )

    out = {
        "elapsed_total_sec": round(time.time() - t_start, 2),
        "defensive_droplet_sampler_metrics": drop_metrics,
        "part1_salsa256_guided": {"elapsed_sec": salsa_sec, "suites": salsa_res},
        "part2_he128_defensive_equivalence": {"elapsed_sec": def_sec, "suites": def_res},
    }
    out_path = os.path.join(BASE_DIR, "results_phase2a_lwe_frontier.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved:", out_path, flush=True)

    # Generate 2-panel publication figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=210)
    hs = [12, 16, 20, 24]
    s_b = salsa_res["SALSA256G_Bin_Gauss"]
    ax1.plot(hs, [s_b[str(h)]["NoMod_Tukey_Uninf_1024"]["exact_pct"] for h in hs], "v:", color="#7f7f7f", lw=1.8, ms=6.0, label="NoMod Tukey Uninformed 1024")
    ax1.plot(hs, [s_b[str(h)]["NoMod_Tukey_Guided_1024"]["exact_pct"] for h in hs], "s--", color="#d62728", lw=2.0, ms=6.2, label="Hostile Control: NoMod Tukey Guided 1024")
    ax1.plot(hs, [s_b[str(h)]["Mod_Droplet_Guided_1024"]["exact_pct"] for h in hs], "o-", color="#1f77b4", lw=2.4, ms=7.0, label="Mod-Droplet Guided 1024 (Binary+Gauss)")
    s_t = salsa_res["SALSA256G_Tern_TernErr"]
    ax1.plot(hs, [s_t[str(h)]["Mod_Droplet_Guided_1024"]["exact_pct"] for h in hs], "D-.", color="#2ca02c", lw=2.1, ms=6.2, label="Mod-Droplet Guided 1024 (Ternary $s,e$)")
    ax1.set_xlabel("Secret Hamming Weight $h$ ($N=256, q=2^{30}+3$)", fontsize=10.2)
    ax1.set_ylabel("Exact Secret Recovery (%)", fontsize=10.2)
    ax1.set_title("(A) Structural BKZ-20 Sheet Wall at $N=256$ ($h \\geq 16$ Falsifier)", fontsize=10.3)
    ax1.set_ylim(-4, 106)
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8.0, loc="upper right")

    hs_d = [44, 56, 64, 72]
    g_s = def_res["HE128_Gaussian_Noise_s2"]
    d_s = def_res["HE128_Droplet_ZeroTail_s2"]
    ax2.plot(hs_d, [g_s[str(h)]["NoMod_Tukey_Guided_1024"]["exact_pct"] for h in hs_d], "s--", color="#ff9896", lw=1.8, ms=6.0, label="Discrete Gaussian ($\\sigma_e=2$): Guided Tukey")
    ax2.plot(hs_d, [d_s[str(h)]["NoMod_Tukey_Guided_1024"]["exact_pct"] for h in hs_d], "o:", color="#d62728", lw=1.8, ms=6.0, label="Zero-Tail Droplet ($|e|\\leq 5$): Guided Tukey")
    ax2.plot(hs_d, [g_s[str(h)]["Mod_Droplet_Guided_1024"]["exact_pct"] for h in hs_d], "^-", color="#1f77b4", lw=2.2, ms=6.5, label="Discrete Gaussian ($\\sigma_e=2$): Mod-Droplet")
    ax2.plot(hs_d, [d_s[str(h)]["Mod_Droplet_Guided_1024"]["exact_pct"] for h in hs_d], "D--", color="#2ca02c", lw=2.2, ms=6.5, label="Zero-Tail Droplet ($|e|\\leq 5$): Mod-Droplet")
    ax2.set_xlabel("Binary Secret Weight $h$ ($N=128, q=262{,}147, \\mathrm{Var}(e)=4$)", fontsize=9.8)
    ax2.set_ylabel("Attacker Exact Recovery (%)", fontsize=10.2)
    ax2.set_title(f"(B) Zero-Tail Droplet Sampler Security ($D_{{\\mathrm{{KL}}}}={drop_metrics['KL_Droplet_to_Gauss_nats']:.4f}$)", fontsize=10.4)
    ax2.set_ylim(-4, 106)
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=7.8, loc="lower left")

    plt.tight_layout()
    fig_p = os.path.join(BASE_DIR, "paper", "phase2a_lwe_guided_and_sampler.png")
    plt.savefig(fig_p, dpi=210)
    print("Saved figure:", fig_p, flush=True)


if __name__ == "__main__":
    main()
