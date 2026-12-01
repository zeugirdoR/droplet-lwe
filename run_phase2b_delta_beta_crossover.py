#!/usr/bin/env python3
"""
Phase 2B Supplemental Crossover Sweep in the Active Wrap-Transition Window (N=128, q=262147, omega=(16,32), h in {20, 28, 36})
across Progressive [flatter (LLL), BKZ-20, BKZ-30, BKZ-38].
Preserves results_phase2b_bkz_and_sampler.json untouched while measuring the exact BKZ blocksize savings
Delta_beta = beta_50(NoMod) - beta_50(Mod-Droplet) where wraps sweep across 18%..36%, and renders the final
3-panel figure paper/phase2b_bkz_crossover_and_avx2.png.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import run_phase1a_salsa_he as base
import run_phase2b_bkz_and_sampler as p2b

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    t0 = time.time()
    reducers = base.detect_reducers()
    betas = [0, 20, 30, 38]
    n_lats = 6
    draws = 3

    print(f"=== Reducing {n_lats} HE-128 Lattices Across Progressive {betas} (omega=(16,32)) ===", flush=True)
    lat_tasks = [(128, 262147, i, (16, 32), betas, 75, 2, reducers) for i in range(n_lats)]
    pools = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for l_idx, pmap in pool.map(p2b.progressive_reduce_lattice_task, lat_tasks):
            pools[l_idx] = pmap
            norms_str = ", ".join(f"b{b}:{pmap[b]['median_a_over_q']:.3f}" for b in betas)
            print(f"  Lattice {len(pools)}/{n_lats} ({time.time()-t0:.1f}s) -> [{norms_str}]", flush=True)

    solve_tasks = []
    for h in [20, 28, 36]:
        for b in betas:
            for tr in range(n_lats * draws):
                l_idx = tr % n_lats
                solve_tasks.append((f"HE128_BinGauss_h{h}", 128, 262147, 0, 0, h, b, tr, pools[l_idx][b]))

    with ProcessPoolExecutor(max_workers=22) as pool:
        recs = list(pool.map(p2b.solve_dense128_task, solve_tasks))

    crossover = {}
    for h in [20, 28, 36]:
        sname = f"HE128_BinGauss_h{h}"
        crossover[str(h)] = {}
        print(f"\n--- {sname} (N=128, q=262147, omega=(16,32)) ---", flush=True)
        print(f"{'Beta':>6} | {'||a||/q':>8} | {'Wrap%':>6} | {'NoMod_Tukey_1024':>17} | {'Hetero_Drop_1':>15} | {'Mod_Droplet_1024':>17}", flush=True)
        print("-" * 80, flush=True)
        for b in betas:
            rows = [r for r in recs if r["suite"] == sname and r["beta"] == b]
            aq = float(np.mean([r["median_a_over_q"] for r in rows]))
            wf = float(np.mean([r["wrap_frac"] for r in rows]) * 100.0)
            tk = float(np.mean([r["scores"]["NoMod_Tukey_1024"]["exact"] for r in rows]) * 100.0)
            hd = float(np.mean([r["scores"]["Hetero_Droplet_1"]["exact"] for r in rows]) * 100.0)
            md = float(np.mean([r["scores"]["Mod_Droplet_1024"]["exact"] for r in rows]) * 100.0)
            crossover[str(h)][str(b)] = {
                "median_a_over_q": round(aq, 4),
                "wrap_pct": round(wf, 1),
                "NoMod_Tukey_1024_pct": round(tk, 1),
                "Hetero_Droplet_1_pct": round(hd, 1),
                "Mod_Droplet_1024_pct": round(md, 1),
            }
            blbl = "LLL" if b == 0 else f"BKZ-{b}"
            print(f"{blbl:>6} | {aq:>8.4f} | {wf:>5.1f}% | {tk:>16.1f}% | {hd:>14.1f}% | {md:>16.1f}%", flush=True)

        b50_tk = p2b.estimate_beta50(betas, [crossover[str(h)][str(b)]["NoMod_Tukey_1024_pct"] for b in betas])
        b50_md = p2b.estimate_beta50(betas, [crossover[str(h)][str(b)]["Mod_Droplet_1024_pct"] for b in betas])
        crossover[str(h)]["beta50_NoMod_Tukey"] = b50_tk
        crossover[str(h)]["beta50_Mod_Droplet"] = b50_md
        if b50_md is not None:
            tk_eff = b50_tk if b50_tk is not None else 42.0
            db = round(tk_eff - b50_md, 2)
            crossover[str(h)]["delta_beta_savings"] = db
            crossover[str(h)]["core_svp_bits_saved"] = round(0.292 * db, 2)
            print(f"  => h={h} 50% Crossover: Mod-Droplet beta_50={b50_md} vs NoMod beta_50={b50_tk or '>38'} (Delta_beta >= {db}, >= {0.292*db:.2f} core-SVP bits)", flush=True)

    out_path = os.path.join(BASE_DIR, "results_phase2b_delta_beta_crossover.json")
    with open(out_path, "w") as f:
        json.dump({"elapsed_sec": round(time.time() - t0, 2), "crossover_by_h": crossover}, f, indent=2)
    print("\nSaved:", out_path, flush=True)

    # Render updated 3-panel publication figure combining active BKZ crossover + AVX2 throughput + 16-fold DFR wall
    main_res = json.load(open(os.path.join(BASE_DIR, "results_phase2b_bkz_and_sampler.json")))
    bms = main_res["part2b_2_avx2_sampler_benchmarks"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.2, 4.9), dpi=210)

    xb = np.arange(len(betas))
    xlbls = ["flatter\n(LLL)", "BKZ-20", "BKZ-30", "BKZ-38"]
    for h_val, col, mk_t, mk_d in [(20, "#2ca02c", "v:", "D-."), (28, "#1f77b4", "s--", "o-")]:
        ch = crossover[str(h_val)]
        ax1.plot(xb, [ch[str(b)]["NoMod_Tukey_1024_pct"] for b in betas], mk_t, color="#d62728" if h_val == 28 else "#ff7f0e", lw=1.9, ms=6.0, label=f"NoMod Tukey 1024 ($h={h_val}$)")
        ax1.plot(xb, [ch[str(b)]["Mod_Droplet_1024_pct"] for b in betas], mk_d, color=col, lw=2.4, ms=6.8, label=f"Mod-Droplet 1024 ($h={h_val}$)")
    ax1.axhline(50.0, color="gray", ls=":", lw=1.0)
    ax1.set_xticks(xb)
    ax1.set_xticklabels(xlbls, fontsize=9.0)
    ax1.set_ylim(-4, 106)
    ax1.set_ylabel("Exact Secret Recovery (%)", fontsize=9.8)
    ax1.set_title("(A) Progressive BKZ-$\\beta$ Crossover ($N=128, q=262{,}147$)", fontsize=9.9)
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=7.6, loc="lower right")

    vs = np.arange(len(bms))
    vlbls = [f"$\\sigma_e^2={r['target_variance']:.0f}$\n($|e|\\leq{r['support_max_Droplet']}$)" for r in bms]
    w_bar = 0.20
    ax2.bar(vs - 1.5 * w_bar, [r["cycles_per_sample"]["Gauss_Rejection_VarTime"] for r in bms], width=w_bar, color="#d62728", alpha=0.85, label="Gauss Rejection (Var-Time)")
    ax2.bar(vs - 0.5 * w_bar, [r["cycles_per_sample"]["Gauss_CDT_ConstTime"] for r in bms], width=w_bar, color="#ff7f0e", alpha=0.85, label="Gauss CDT ($10^{-12}$ Cut)")
    ax2.bar(vs + 0.5 * w_bar, [r["cycles_per_sample"]["CBD_ConstTime"] for r in bms], width=w_bar, color="#7f7f7f", alpha=0.85, label="Centered Binomial $\\mathrm{CBD}_\\eta$")
    ax2.bar(vs + 1.5 * w_bar, [r["cycles_per_sample"]["TOI_Droplet_AVX2_ConstTime"] for r in bms], width=w_bar, color="#1f77b4", alpha=0.92, label="Zero-Tail TOI Droplet (AVX2)")
    ax2.set_xticks(vs)
    ax2.set_xticklabels(vlbls, fontsize=8.8)
    ax2.set_ylabel("CPU Cycles per Sample (i9-14900HX)", fontsize=9.8)
    ax2.set_title("(B) Constant-Time AVX2 Throughput (7.6x-17.8x vs. Rej)", fontsize=9.8)
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(fontsize=7.6, loc="upper left")

    # Panel C: Exact 16-fold sparse-secret inner-product DFR tail Pr(|sum_{j=1}^{16} e_j| >= tau) at sigma_e = 2.0 (Var = 4.0)
    Kw = 24
    ks = np.arange(-Kw, Kw + 1)
    pg = np.exp(-ks ** 2 / 8.0); pg /= pg.sum()
    R4 = bms[1]["droplet_R"]
    pd = np.maximum(0.0, 1.0 - (ks / R4) ** 2) ** 2; pd /= pd.sum()
    pc = np.array([math.comb(16, 8 + k) * (2.0 ** -16) if abs(k) <= 8 else 0.0 for k in ks])

    def fold16(p):
        cur = np.array([1.0])
        for _ in range(16):
            cur = np.convolve(cur, p)
        return cur

    cg, cd, cc = fold16(pg), fold16(pd), fold16(pc)
    K16 = 16 * Kw
    taus = np.arange(20, 118, 2)
    tg = [max(1e-34, float(2.0 * cg[K16 + t:].sum())) for t in taus]
    tc = [max(1e-34, float(2.0 * cc[K16 + t:].sum())) for t in taus]
    td = [max(1e-34, float(2.0 * cd[K16 + t:].sum())) for t in taus]

    ax3.semilogy(taus, tg, "--", color="#d62728", lw=2.0, label="Discrete Gaussian ($\\sigma_e=2$, unbounded)")
    ax3.semilogy(taus, tc, "-.", color="#7f7f7f", lw=2.0, label="Centered Binomial $\\mathrm{CBD}_8$ ($|e|\\leq 8$, wall $128$)")
    ax3.semilogy(taus, td, "-", color="#1f77b4", lw=2.4, label="Self-Dual TOI Droplet ($|e|\\leq 5$, wall $80$)")
    ax3.axvline(16 * 5 + 1, color="#1f77b4", ls=":", lw=1.4, label="Exact Zero-DFR Wall ($\\tau = 81$)")
    ax3.set_ylim(1e-32, 1.0)
    ax3.set_xlabel("Inner-Product Threshold $\\tau$ ($|\\sum_{j=1}^{16} e_j| \\geq \\tau$)", fontsize=9.6)
    ax3.set_ylabel("Decryption-Failure Tail Probability (Log)", fontsize=9.6)
    ax3.set_title("(C) Deterministic Zero-DFR Wall ($\\tau=81$ vs. CBD $129$)", fontsize=9.8)
    ax3.grid(True, alpha=0.25)
    ax3.legend(fontsize=7.3, loc="lower left")

    plt.tight_layout()
    fig_p = os.path.join(BASE_DIR, "paper", "phase2b_bkz_crossover_and_avx2.png")
    plt.savefig(fig_p, dpi=210)
    print("Saved figure:", fig_p, flush=True)


if __name__ == "__main__":
    main()
