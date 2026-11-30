#!/usr/bin/env python3
"""
Red-Team Ablation Audit for Smoke Test A:
Isolates Optimizer Annealing vs. Known Heteroscedastic Fisher Metric vs. Bounded Droplet Cutoff vs. Toroidal Sheet Unwrapping.
"""
import json
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import run_smoke_a as base


def solve_fisher_wls_only(X, y, u_norms, sigma_e=2.0):
    """Ablation 1: Exact heteroscedastic Fisher metric 1/||u_i||^2 ONLY (unbounded Gaussian, NO outlier cutoff!)."""
    sigma_i = u_norms * sigma_e
    fisher_g = 1.0 / (sigma_i ** 2 + 1.0)
    fisher_g_norm = fisher_g / np.median(fisher_g)
    return base.solve_wls_box(X, y, fisher_g_norm, ridge=1.5)


def solve_annealed_tukey(X, y, c_val=4.685, iters=30):
    """Ablation 2: Homoscedastic NoMod Tukey GIVEN THE EXACT SAME graduated annealing schedule & ridge=1.5 as Hetero-Droplet!"""
    s = base.solve_ols(X, y)
    for step in range(iters):
        r = y - X @ s
        mad = np.median(np.abs(r - np.median(r))) / 0.6745
        scale = max(mad, 1.0)
        # Identical annealing multiplier schedule
        anneal = max(1.0, 2.5 * (0.85 ** step))
        z = r / (c_val * scale * anneal)
        w = np.where(np.abs(z) < 1.0, (1.0 - z * z) ** 2, 0.0)
        if np.sum(w > 0) < X.shape[1] * 0.25:
            break
        s_new = base.solve_wls_box(X, y, w, ridge=1.5)
        if np.linalg.norm(s_new - s) < 1e-4 and anneal <= 1.05:
            s = s_new
            break
        s = s_new
    return s


def run_ablation_trial(args):
    n, q, sigma_e, h, seed = args
    rng = np.random.default_rng(100000 + h * 1000 + seed)
    s_true = np.zeros(n, dtype=np.int64)
    supp = rng.choice(n, size=h, replace=False)
    s_true[supp] = 1

    a_poly = rng.integers(-q // 2, q // 2 + 1, size=n, dtype=np.int64)
    A_mat = base.negacyclic_matrix(a_poly, q)
    e_vec = np.round(rng.normal(0.0, sigma_e, size=n)).astype(np.int64)
    b_vec = base.center_mod(A_mat @ s_true + e_vec, q)

    X, y, u_norms = base.preprocess_ring_lwe([a_poly], [b_vec], q, omegas=(8, 16, 32))

    def eval_s(s_cont):
        p_half, p_toph = base.threshold_binary(s_cont, h_known=h)
        if base.verify_exact(p_half, A_mat, b_vec, q, sigma_e):
            best_p = p_half
        elif base.verify_exact(p_toph, A_mat, b_vec, q, sigma_e):
            best_p = p_toph
        else:
            best_p = p_half
        return int(np.array_equal(best_p, s_true))

    s_fwls = solve_fisher_wls_only(X, y, u_norms, sigma_e)
    s_atukey = solve_annealed_tukey(X, y, c_val=4.685)
    s_hd = base.solve_hetero_droplet(X, y, u_norms, sigma_e)
    s_md = base.solve_mod_droplet(X, y, u_norms, q=q, sigma_e=sigma_e, s_init=s_hd)

    return h, {
        "Fisher_WLS_Unbounded": eval_s(s_fwls),
        "Annealed_Tukey_Homosc": eval_s(s_atukey),
        "Hetero_Droplet": eval_s(s_hd),
        "Mod_Droplet": eval_s(s_md),
    }


def main():
    n, q, sigma_e = 64, 3329, 2.0
    h_values = [12, 16, 20, 24]
    n_seeds = 24
    tasks = [(n, q, sigma_e, h, s) for h in h_values for s in range(n_seeds)]
    summary = {h: [] for h in h_values}
    with ProcessPoolExecutor(max_workers=min(24, os.cpu_count() or 8)) as ex:
        for h, res in ex.map(run_ablation_trial, tasks):
            summary[h].append(res)

    print("=== Red-Team Ablation Audit (Exact Secret Recovery %) ===")
    print(f"{'h':>4} | {'FisherWLS(NoClip)':>18} | {'AnnealedTukey':>15} | {'HeteroDroplet':>15} | {'ModDroplet':>12}")
    print("-" * 76)
    out = {}
    for h in h_values:
        tr = summary[h]
        out[str(h)] = {k: round(float(np.mean([t[k] for t in tr]) * 100.0), 1) for k in tr[0].keys()}
        r = out[str(h)]
        print(f"{h:>4} | {r['Fisher_WLS_Unbounded']:>17.1f}% | {r['Annealed_Tukey_Homosc']:>14.1f}% | {r['Hetero_Droplet']:>14.1f}% | {r['Mod_Droplet']:>11.1f}%")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(base_dir, "results_smoke_a_ablation.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
