#!/usr/bin/env python3
"""
Phase 1A-III: B=1024 Basin Funnel Across Full Dense Ternary LWE (h -> 2N/3) & SALSA-256 Fine Transition
Strictly implements PREREGISTRATION_PHASE1A_DENSE_1024.md using an O(B M N) Fisher-Preconditioned
Riemannian Natural-Gradient -> Top-18 Exact Second-Order Gauss-Newton Funnel (128x faster than naive B-Hessians!).
"""
import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

import run_phase1a_salsa_he as base

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def generate_1024_seeds(X, y, P_prec, w_base, s_anchor, B, prior_mean, clip_lo, clip_hi, seed):
    """
    Fast O(B M N) generation of B=1024 diverse hypotheses using precomputed inverse metric P_prec:
      - Col 0: s_anchor
      - Col 1: uninformed prior_mean
      - Next B//2 - 2 cols: Random subsample stochastic Fisher/OLS projections (3 fast preconditioned steps each!)
      - Remaining B//2 cols: Multi-scale Gaussian + coordinate-flip basin hops around s_anchor
    """
    device = X.device
    M, N = X.shape
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    n_sub = B // 2 - 2
    # Create random subsample binary masks (n_sub, M) with ~35% active equations per mask
    bern = (torch.rand((n_sub, M), generator=gen, dtype=torch.float64).to(device) < 0.35).to(torch.float64)
    W_sub = bern * w_base.unsqueeze(0) * (1.0 / 0.35)
    # Initialize at prior_mean and take 4 fast preconditioned Newton steps on each random subset!
    S_sub = torch.full((n_sub, N), prior_mean, device=device, dtype=X.dtype)
    for _ in range(4):
        R = y.unsqueeze(0) - torch.matmul(S_sub, X.T)
        grad = torch.matmul(W_sub * R, X)
        S_sub = torch.clamp(S_sub + 0.85 * torch.matmul(grad, P_prec), clip_lo, clip_hi)

    n_hop = B - 2 - n_sub
    noise = torch.randn((n_hop, N), generator=gen, dtype=torch.float64).to(device)
    scales = torch.linspace(0.15, 0.75, steps=n_hop, device=device, dtype=X.dtype).unsqueeze(1)
    S_hop = torch.clamp(s_anchor.unsqueeze(0) + scales * noise, clip_lo, clip_hi)

    return torch.cat([
        s_anchor.unsqueeze(0),
        torch.full((1, N), prior_mean, device=device, dtype=X.dtype),
        S_sub,
        S_hop,
    ], dim=0)


@torch.no_grad()
def solve_1024_instance(eval_args):
    suite_name, N, q, stype, etype, h, trial, lat_data, device_str = eval_args
    if device_str == "cpu":
        torch.set_num_threads(1)
    device = torch.device(device_str)

    seed = 7000000 + 10000 * N + 1000 * stype + 500 * etype + 25 * h + trial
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
    b_orig = base.center_mod_np(base.safe_mod_matmul(A_orig, s_true[:, None], q).ravel() + e_orig, q)
    y_np = base.safe_mod_matmul(lat_data["U_pool"], b_orig[:, None], q).ravel().astype(np.float64)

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
        best_p, best_std = base.quantize_and_verify(S_b, A_orig, b_orig, q, stype, etype, h)
        exact = int(np.array_equal(best_p, s_true))
        nz_pred = best_p != 0
        nz_true = s_true != 0
        tp = int(np.sum((best_p == s_true) & nz_true))
        fp = int(np.sum(nz_pred & (best_p != s_true)))
        fn = int(np.sum(nz_true & (best_p != s_true)))
        f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        return {"exact": exact, "f1": round(f1, 4), "res_std": round(best_std, 3)}

    eye_N = torch.eye(N, device=device, dtype=torch.float64)
    Y_1 = y.unsqueeze(0)

    # Precompute shared homoscedastic & Fisher inverse metrics ONCE per instance!
    ols_scale2 = float(torch.median(y * y).item())
    H_ols = (X.T @ X) + max(2.0 * ols_scale2, 1e-6 * float(torch.mean(X * X).item()) * M / N) * eye_N
    P_ols = torch.linalg.inv(H_ols)
    S_ols = torch.clamp((y @ X) @ P_ols + (H_ols[0, 0] - (X[:, 0] @ X[:, 0])) * prior_mean * P_ols.sum(dim=1), clip_lo, clip_hi).unsqueeze(0)
    S_ols = base.batched_wls_box(X, Y_1, torch.ones((1, M), device=device, dtype=torch.float64), prior_mean, clip_lo, clip_hi, ridge_abs=2.0 * ols_scale2)

    sigma_i = u_norms2 * sigma_e
    fisher_g = 1.0 / (sigma_i * sigma_i + 1.0)
    med_fg = float(torch.median(fisher_g).item())
    med_sig2 = 1.0 / max(med_fg, 1e-18)
    fisher_g_norm = fisher_g / med_fg
    S_fwls = base.batched_wls_box(X, Y_1, fisher_g_norm.unsqueeze(0), prior_mean, clip_lo, clip_hi, ridge_abs=2.0 * med_sig2)

    horizon_mask = (sigma_i < 0.18 * q).to(torch.float64)
    fg_mod = horizon_mask / (sigma_i * sigma_i + 1.0)
    pos_fg = fg_mod[fg_mod > 0]
    med_pos_fg = float(torch.median(pos_fg).item()) if len(pos_fg) > 0 else 1.0
    med_mod_sig2 = 1.0 / max(med_pos_fg, 1e-18)
    fg_mod_norm = fg_mod / med_pos_fg

    H_fisher = ((X * fg_mod_norm.unsqueeze(1)).T @ X) + (1.5 * med_mod_sig2) * eye_N
    P_fisher = torch.linalg.inv(H_fisher)

    # Exact Gauss-Newton IRLS helpers (used on anchors & top-18 funnel survivors)
    def run_tukey_gn(S_init, c_val=4.685, iters=24):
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
            S_new = base.batched_wls_box(X, Y_b, W_safe, prior_mean, clip_lo, clip_hi, ridge_abs=1.5 * med_s2)
            S = torch.where(valid_rows.unsqueeze(1), S_new, S)
        return S

    S_tukey_grid = torch.cat([run_tukey_gn(S_ols, c_val=c, iters=26) for c in (3.0, 4.685, 6.0)], dim=0)

    # Stage 1: B=1024 Preconditioned Natural-Gradient Funnel for NoMod Tukey!
    S_seeds_tuk = generate_1024_seeds(
        X, y, P_ols, torch.ones(M, device=device, dtype=torch.float64),
        S_tukey_grid[1], 1024, prior_mean, clip_lo, clip_hi, seed + 101
    )
    # Assign c_val across the 1024 trajectories: 3.0, 4.685, 6.0
    c_vec = torch.ones((1024, 1), device=device, dtype=torch.float64) * 4.685
    c_vec[:340] = 3.0
    c_vec[680:] = 6.0

    S_tk = S_seeds_tuk.clone()
    for step in range(30):
        R = y.unsqueeze(0) - torch.matmul(S_tk, X.T)
        med = torch.median(R, dim=1, keepdim=True).values
        mad = torch.median(torch.abs(R - med), dim=1, keepdim=True).values / 0.6745
        scale = torch.clamp(mad, min=1.0)
        anneal = max(1.0, 2.2 * (0.86 ** step))
        Z = R / (c_vec * scale * anneal)
        W = torch.where(torch.abs(Z) < 1.0, (1.0 - Z * Z) ** 2, torch.zeros_like(Z))
        # Normalize row weight average to ~1 so P_ols step size is unit-calibrated!
        w_mean = torch.clamp(W.mean(dim=1, keepdim=True), min=0.05)
        grad = torch.matmul((W / w_mean) * R, X)
        S_tk = torch.clamp(S_tk + 0.65 * torch.matmul(grad, P_ols), clip_lo, clip_hi)

    # Score Tukey objective on all 1024 basins and polish top 18 + subset 64 via exact Gauss-Newton!
    R_tk = y.unsqueeze(0) - torch.matmul(S_tk, X.T)
    scale_tk = torch.clamp(torch.median(torch.abs(R_tk), dim=1, keepdim=True).values / 0.6745, min=1.0)
    Z_tk = torch.clamp(torch.abs(R_tk) / (c_vec * scale_tk), max=1.0)
    loss_tk = (1.0 - (1.0 - Z_tk * Z_tk) ** 3).mean(dim=1)

    top6_64 = torch.topk(-loss_tk[:64], k=12).indices
    S_tuk64_pol = torch.cat([S_tukey_grid, run_tukey_gn(S_tk[top6_64], c_val=4.685, iters=20)], dim=0)

    top18_1024 = torch.topk(-loss_tk, k=18).indices
    S_tuk1024_pol = torch.cat([
        S_tuk64_pol,
        run_tukey_gn(S_tk[top18_1024[:6]], c_val=3.0, iters=22),
        run_tukey_gn(S_tk[top18_1024[6:12]], c_val=4.685, iters=22),
        run_tukey_gn(S_tk[top18_1024[12:]], c_val=6.0, iters=22),
    ], dim=0)

    # Droplet Anchors & Exact Gauss-Newton Polishers
    def run_hetero_droplet_gn(S_init, iters=26):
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
                droplet_env = droplet_env * torch.clamp(1.0 - (abs_R / l1_wall) ** 2, min=0.0)
            W = fg_row * torch.exp(exponent) * droplet_env
            valid_rows = (droplet_env > 0).sum(dim=1) >= max(8, int(N * 0.25))
            if not torch.any(valid_rows):
                break
            W_safe = torch.where(valid_rows.unsqueeze(1), W, fg_row * 1e-4)
            S_new = base.batched_wls_box(X, Y_b, W_safe, prior_mean, clip_lo, clip_hi, ridge_abs=1.5 * med_sig2)
            S = torch.where(valid_rows.unsqueeze(1), S_new, S)
        return S

    def run_mod_droplet_gn(S_init, iters=24):
        if len(pos_fg) == 0:
            return S_init
        S = S_init.clone()
        sig_row = sigma_i.unsqueeze(0)
        l1_row = u_norms1.unsqueeze(0)
        fg_row = fg_mod_norm.unsqueeze(0)
        h_bool = horizon_mask > 0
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
            valid_rows = (W > 0).sum(dim=1) >= max(8, int(N * 0.25))
            if not torch.any(valid_rows):
                break
            W_safe = torch.where(valid_rows.unsqueeze(1), W, fg_row * 1e-4)
            S_new = base.batched_wls_box(X, Y_sheet, W_safe, prior_mean, clip_lo, clip_hi, ridge_abs=1.0 * med_mod_sig2)
            S_damped = 0.72 * S_new + 0.28 * S
            S = torch.where(valid_rows.unsqueeze(1), S_damped, S)
        return S

    S_hd1 = run_hetero_droplet_gn(S_fwls, iters=26)
    S_md1 = run_mod_droplet_gn(S_hd1, iters=24)

    # Stage 1: B=1024 Fisher-Preconditioned Toroidal Natural-Gradient Funnel for Mod-Droplet!
    S_seeds_drop = generate_1024_seeds(
        X, y, P_fisher, fg_mod_norm, S_hd1[0], 1024, prior_mean, clip_lo, clip_hi, seed + 202
    )
    S_md = S_seeds_drop.clone()
    sig_row = sigma_i.unsqueeze(0)
    l1_row = u_norms1.unsqueeze(0)
    fg_row = fg_mod_norm.unsqueeze(0)
    h_bool = horizon_mask > 0

    # First 8 steps non-modular Hetero-Droplet warm-in, then 26 steps toroidal S^1_q sheet locking!
    for step in range(34):
        Pred = torch.matmul(S_md, X.T)
        if step < 8:
            R_cur = y.unsqueeze(0) - Pred
            anneal_mul = 0.85 ** step
        else:
            R_cur = base.center_mod_torch_f64(y.unsqueeze(0) - Pred, q)
            anneal_mul = 0.86 ** (step - 8)
        abs_R = torch.abs(R_cur)
        whitened = abs_R[:, h_bool] / sigma_i[h_bool].unsqueeze(0)
        mad_w = torch.median(whitened, dim=1, keepdim=True).values / 0.6745
        anneal = torch.clamp(mad_w * anneal_mul, min=1.0)
        sig_eff = sig_row * anneal
        exponent = -(R_cur * R_cur) / (8.0 * sig_eff * sig_eff)
        I_half = 4.0 * (1.0 - torch.exp(exponent))
        droplet_env = torch.clamp(1.0 - I_half / 3.6, min=0.0) ** 2
        if etype == 1:
            l1_wall = l1_row * torch.clamp(anneal, min=1.05) + 0.5
            droplet_env = droplet_env * torch.clamp(1.0 - (abs_R / l1_wall) ** 2, min=0.0)
        W = fg_row * torch.exp(exponent) * droplet_env
        active_frac = torch.clamp((droplet_env > 0).to(torch.float64).mean(dim=1, keepdim=True), min=0.08)
        grad = torch.matmul((W / active_frac) * R_cur, X) - (1.0 * med_mod_sig2) * (S_md - prior_mean)
        S_md = torch.clamp(S_md + 0.62 * torch.matmul(grad, P_fisher), clip_lo, clip_hi)

    # Evaluate toroidalBounded Information Action (Droplet energy) across all 1024 basins!
    R_final = base.center_mod_torch_f64(y.unsqueeze(0) - torch.matmul(S_md, X.T), q)
    I_fin = 4.0 * (1.0 - torch.exp(-(R_final * R_final) / (8.0 * sig_row * sig_row)))
    # Lower bounded action = more equations locked inside the compact Hellinger ball!
    action_md = (fg_row * torch.clamp(I_fin / 3.6, max=1.0)).sum(dim=1)

    top12_from_64 = torch.topk(-action_md[:64], k=12).indices
    S_md64_pol = torch.cat([S_md1, run_mod_droplet_gn(S_md[top12_from_64], iters=22)], dim=0)

    top18_from_1024 = torch.topk(-action_md, k=18).indices
    S_md1024_pol = torch.cat([S_md64_pol, run_mod_droplet_gn(S_md[top18_from_1024], iters=24)], dim=0)

    return {
        "suite": suite_name,
        "N": N,
        "q": q,
        "h": h,
        "trial": trial,
        "wrap_frac": wrap_frac,
        "scores": {
            "NoMod_Tukey_Oracle1": score_batch(S_tukey_grid),
            "NoMod_Tukey_64": score_batch(S_tuk64_pol),
            "NoMod_Tukey_1024": score_batch(S_tuk1024_pol),
            "Hetero_Droplet_1": score_batch(S_hd1),
            "Mod_Droplet_1": score_batch(S_md1),
            "Mod_Droplet_64": score_batch(S_md64_pol),
            "Mod_Droplet_1024": score_batch(S_md1024_pol),
        },
    }


def run_dense_campaign(tier_name, N, q, n_trials, omegas, suite_configs, bkz_beta, max_pool, omp_lat, lat_workers, solve_workers):
    reducers = base.detect_reducers()
    cuda_ok = torch.cuda.is_available()
    t0 = time.time()

    print(f"\n[{tier_name}] Step 1/2: Reducing {n_trials} public Ring-LWE lattices (N={N}, q={q})...", flush=True)
    lat_tasks = [(N, q, tr, omegas, bkz_beta, 4, max_pool, omp_lat, reducers) for tr in range(n_trials)]
    lattices = {}
    with ProcessPoolExecutor(max_workers=lat_workers) as pool:
        for tr, ldata in pool.map(base.reduce_single_lattice_task, lat_tasks):
            lattices[tr] = ldata
            print(f"  Lattice {len(lattices)}/{n_trials} reduced ({time.time() - t0:.1f}s)", flush=True)

    dev_str = "cuda:0" if cuda_ok else "cpu"
    eval_tasks = []
    for sname, stype, etype, h_list in suite_configs:
        for h in h_list:
            for tr in range(n_trials):
                eval_tasks.append((sname, N, q, stype, etype, h, tr, lattices[tr], dev_str))

    print(f"[{tier_name}] Step 2/2: Solving {len(eval_tasks)} instances with B=1024 -> Top-18 Funnel...", flush=True)
    records = []
    if cuda_ok:
        for rec in map(solve_1024_instance, eval_tasks):
            records.append(rec)
    else:
        with ProcessPoolExecutor(max_workers=solve_workers) as pool:
            for idx, rec in enumerate(pool.map(solve_1024_instance, eval_tasks), 1):
                records.append(rec)
                if idx % 40 == 0 or idx == len(eval_tasks):
                    print(f"  Solved {idx}/{len(eval_tasks)} instances ({time.time() - t0:.1f}s)", flush=True)

    elapsed = time.time() - t0
    methods = [
        "NoMod_Tukey_Oracle1",
        "NoMod_Tukey_64",
        "NoMod_Tukey_1024",
        "Hetero_Droplet_1",
        "Mod_Droplet_1",
        "Mod_Droplet_64",
        "Mod_Droplet_1024",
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
            print(f"\n=== {sname} (N={N}, q={q}, B=1024 Funnel) ===")
            print(
                f"{'h':>4} | {'Wrap%':>6} | {'Tukey1*':>8} | {'Tukey64':>8} | {'Tukey1024':>9} | "
                f"{'HetDrop1':>8} | {'ModDrop1':>8} | {'ModDrop64':>9} | {'ModDrop1024':>11}"
            )
            print("-" * 92)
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
            f"{h:>4} | {wf:>5.1f}% | {vals[0]:>7.1f}% | {vals[1]:>7.1f}% | {vals[2]:>8.1f}% | "
            f"{vals[3]:>7.1f}% | {vals[4]:>7.1f}% | {vals[5]:>8.1f}% | {vals[6]:>10.1f}%"
        )

    out_path = os.path.join(BASE_DIR, f"results_dense1024_{tier_name.lower()}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path} in {elapsed:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", choices=["128", "256", "all"], default="128")
    args = parser.parse_args()

    if args.tier in ("128", "all"):
        run_dense_campaign(
            tier_name="HE128_Dense",
            N=128,
            q=262147,
            n_trials=16,
            omegas=(8, 16, 32),
            suite_configs=[
                ("HE128D_Bin_Gauss", 0, 0, (44, 52, 60, 64, 72)),
                ("HE128D_Tern_Gauss", 1, 0, (48, 56, 64, 74, 85)),
                ("HE128D_Tern_TernErr", 1, 1, (48, 56, 64, 74, 85)),
            ],
            bkz_beta=20,
            max_pool=2048,
            omp_lat=4,
            lat_workers=6,
            solve_workers=22,
        )

    if args.tier in ("256", "all"):
        run_dense_campaign(
            tier_name="SALSA256_Fine",
            N=256,
            q=1073741827,
            n_trials=12,
            omegas=(16, 32),
            suite_configs=[
                ("SALSA256F_Bin_Gauss", 0, 0, (12, 14, 16, 18, 20)),
                ("SALSA256F_Tern_TernErr", 1, 1, (12, 14, 16, 18, 20)),
            ],
            bkz_beta=20,
            max_pool=2560,
            omp_lat=8,
            lat_workers=3,
            solve_workers=20,
        )


if __name__ == "__main__":
    main()
