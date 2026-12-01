#!/usr/bin/env python3
"""
Generate 4-panel publication figure for Move 3:
  Panel A: 1997 Old Faithful + Isolated Outliers [540, 680] (CV-MCMC & LCV blowout vs TOI-QM)
  Panel B: Path-Integral Born Estimators: Theorem 1 Condensate Audit & Proper J_{1/2} Scattered-Outlier ISE
  Panel C: Data Dancing Trajectory Streamlines on TwoMoons + 10% Gross Outliers (TOI-Dance vs Gaussian Dance)
  Panel D: Non-Convex & High-d Clustering + Outlier Rejection (Unsupervised & Oracle ARI + Outlier F1)
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    base = Path(__file__).resolve().parent
    r3a = json.loads((base / "results_move3_exp3a.json").read_text())
    r3b = json.loads((base / "results_move3_exp3b.json").read_text())
    raud = json.loads((base / "results_move3_proper_audit.json").read_text())
    port = json.loads((base / "results_move3_portrait.json").read_text())

    # Also compute clean & isolated curves for Proper TOI_Droplet on Old Faithful for Panel A
    import run_move3_exp3a_path_kde as exp3a
    grid = np.array(r3a["A1_old_faithful"]["plot_curves"]["grid"])
    X_clean = exp3a.SILVERMAN_OLD_FAITHFUL_107.copy()
    X_iso = np.concatenate([X_clean, np.array([540.0, 680.0])])
    ht_c = raud["old_faithful_proper"]["TOI_Droplet_h_clean"]
    ht_i = raud["old_faithful_proper"]["TOI_Droplet_h_isolated"]
    f_toi_clean = exp3a.eval_toi_droplet_kde(grid, X_clean, ht_c)
    f_toi_iso = exp3a.eval_toi_droplet_kde(grid, X_iso, ht_i)

    plt.rcParams.update({
        "font.size": 9.3,
        "axes.titlesize": 10.3,
        "axes.labelsize": 9.3,
        "legend.fontsize": 7.7,
        "figure.dpi": 220,
    })

    fig = plt.figure(figsize=(14.4, 9.8))
    gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.24)

    # ---------------- Panel A: Old Faithful Outlier Stress Test ----------------
    axA = fig.add_subplot(gs[0, 0])
    pc = r3a["A1_old_faithful"]["plot_curves"]
    summ_a1 = r3a["A1_old_faithful"]["summary"]

    axA.plot(
        grid, f_toi_clean,
        color="#111111", lw=1.7, ls="--",
        label=f"Clean Old Faithful Ref (Proper TOI, h={ht_c:.2f})"
    )
    axA.plot(
        grid, pc["A1_isolated_LCV_Gauss"],
        color="#d95f02", lw=1.8, alpha=0.88,
        label=f"LCV Gauss + [540,680] (h={summ_a1['LCV_Gauss']['h_isolated']:.1f}, +213%)"
    )
    axA.plot(
        grid, pc["A1_isolated_CV_MCMC"],
        color="#7570b3", lw=1.8, ls="-.", alpha=0.90,
        label=f"1997 Path CV-MCMC + [540,680] (h={summ_a1['CV_MCMC_1997']['h_isolated']:.1f}, +211%)"
    )
    axA.plot(
        grid, f_toi_iso,
        color="#1b9e77", lw=2.3,
        label=f"Proper TOI Droplet + [540,680] (h={ht_i:.2f}, +0.37%)"
    )
    axA.scatter([540.0, 680.0], [0.00028, 0.00028], color="#c0392b", marker="x", s=55, lw=2.0, zorder=6,
                label="Isolated Outliers (540, 680)")
    axA.set_xlim(80, 715)
    axA.set_ylim(-0.0002, max(f_toi_clean) * 1.32)
    axA.set_xlabel("Scaled Eruption Duration (100 x min, Silverman 1986 Table 2.2)")
    axA.set_ylabel("Estimated Density")
    axA.set_title("(A) 1997 Old Faithful Benchmark Under Isolated Outliers")
    axA.grid(alpha=0.25)
    axA.legend(loc="upper right", frameon=True)

    # ---------------- Panel B: Theorem 1 Audit & Proper J_{1/2} ISE ----------------
    axB = fig.add_subplot(gs[0, 1])
    a3_aud = raud["a3_proper_audit"]
    categories = [
        "A2 Clean\n(Pre-Reg)",
        "A3 Clean\n(Pre-Reg)",
        "A3 Clean\n(Proper J_1/2)",
        "A3 Scattered Outliers\n(Proper J_1/2)",
    ]
    series = [
        ("LCV Gauss", "#d95f02", [
            r3a["A2_bimodal_clean"]["LCV_Gauss"]["mean_ISE"],
            r3a["A3_multiscale_clean"]["LCV_Gauss"]["mean_ISE"],
            a3_aud["LCV_Gauss"]["clean_ISE"],
            a3_aud["LCV_Gauss"]["scattered_outliers_ISE"],
        ]),
        ("1997 Path CV-MCMC", "#7570b3", [
            r3a["A2_bimodal_clean"]["CV_MCMC_1997"]["mean_ISE"],
            r3a["A3_multiscale_clean"]["CV_MCMC_1997"]["mean_ISE"],
            a3_aud["CV_MCMC_1997"]["clean_ISE"],
            a3_aud["CV_MCMC_1997"]["scattered_outliers_ISE"],
        ]),
        ("Unweighted |Psi|^2 (Thm 1a)", "#e7298a", [
            r3a["A2_bimodal_clean"]["Born_Condensate_Unweighted"]["mean_ISE"],
            r3a["A3_multiscale_clean"]["Born_Condensate_Unweighted"]["mean_ISE"],
            r3a["A3_multiscale_clean"]["Born_Condensate_Unweighted"]["mean_ISE"],
            r3a["A3_multiscale_outliers"]["Born_Condensate_Unweighted"]["mean_ISE"],
        ]),
        ("TOI Droplet", "#66a61e", [
            r3a["A2_bimodal_clean"]["TOI_Droplet_BHHJ"]["mean_ISE"],
            r3a["A3_multiscale_clean"]["TOI_Droplet_BHHJ"]["mean_ISE"],
            a3_aud["TOI_Droplet_Proper"]["clean_ISE"],
            a3_aud["TOI_Droplet_Proper"]["scattered_outliers_ISE"],
        ]),
        ("TOI-QM Born4", "#1b9e77", [
            r3a["A2_bimodal_clean"]["TOI_QM_Born4"]["mean_ISE"],
            r3a["A3_multiscale_clean"]["TOI_QM_Born4"]["mean_ISE"],
            a3_aud["TOI_QM_Born4_Proper"]["clean_ISE"],
            a3_aud["TOI_QM_Born4_Proper"]["scattered_outliers_ISE"],
        ]),
    ]
    x_pos = np.arange(len(categories))
    width = 0.155
    for idx_s, (lbl, col, vals) in enumerate(series):
        offset = (idx_s - 2.0) * width
        axB.bar(x_pos + offset, vals, width=width, color=col, alpha=0.90, label=lbl)

    axB.set_yscale("log")
    axB.set_xticks(x_pos)
    axB.set_xticklabels(categories)
    axB.set_ylabel("Integrated Squared Error (ISE, log scale)")
    axB.set_title("(B) Theorem 1 Condensate Audit & Proper J_1/2 Outlier ISE")
    axB.grid(axis="y", which="both", alpha=0.25)
    axB.legend(loc="upper left", ncol=2, frameon=True, fontsize=7.4)

    # ---------------- Panel C: Data Dancing Phase Portrait ----------------
    axC = fig.add_subplot(gs[1, 0])
    X0 = np.array(port["X"])
    y_true = np.array(port["y_true"])
    traj_td = [np.array(t) for t in port["traj_TOI_Droplet_Dance"]]
    traj_gd = [np.array(t) for t in port["traj_Gaussian_Dance"]]
    lbl_td = np.array(port["labels_TOI_Droplet_Dance"])

    clean_m0 = y_true == 0
    clean_m1 = y_true == 1
    out_m = y_true == -1

    X_gd_end = traj_gd[-1]
    out_indices = np.flatnonzero(out_m)
    for idx_k, i in enumerate(out_indices):
        axC.plot(
            [X0[i, 0], X_gd_end[i, 0]], [X0[i, 1], X_gd_end[i, 1]],
            color="#d95f02", lw=0.85, ls=":", alpha=0.55,
            label="Gaussian Dance Outlier Collapse" if idx_k == 0 else None
        )

    for i in range(len(X0)):
        if out_m[i]:
            continue
        axC.plot(
            [traj_td[0][i, 0], traj_td[1][i, 0], traj_td[2][i, 0]],
            [traj_td[0][i, 1], traj_td[1][i, 1], traj_td[2][i, 1]],
            color="#2b8cbe" if clean_m0[i] else "#2ca25f",
            lw=0.80, alpha=0.45
        )

    axC.scatter(X0[clean_m0, 0], X0[clean_m0, 1], s=14, color="#a6bddb", edgecolor="none", label="Initial Moon 1 (t=0)")
    axC.scatter(X0[clean_m1, 0], X0[clean_m1, 1], s=14, color="#a1d99b", edgecolor="none", label="Initial Moon 2 (t=0)")
    axC.scatter(traj_td[-1][clean_m0, 0], traj_td[-1][clean_m0, 1], s=22, color="#045a8d", label="TOI-Dance Condensate 1 (t=45)")
    axC.scatter(traj_td[-1][clean_m1, 0], traj_td[-1][clean_m1, 1], s=22, color="#006d2c", label="TOI-Dance Condensate 2 (t=45)")

    flagged_out = lbl_td == -1
    axC.scatter(
        traj_td[-1][out_m & flagged_out, 0], traj_td[-1][out_m & flagged_out, 1],
        s=44, marker="x", lw=1.9, color="#c0392b", label="TOI Self-Bubble Outliers (Stationary)"
    )
    axC.text(
        0.02, 0.96,
        f"Seed 0 ARI: TOI-Dance = {port['ari_td']:.3f} vs Horn-Gottlieb QC = {port['ari_qc']:.3f}",
        transform=axC.transAxes, va="top", ha="left", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f4f6f7", edgecolor="#bdc3c7")
    )
    axC.set_xlim(-3.7, 4.7)
    axC.set_ylim(-3.2, 3.7)
    axC.set_xlabel("x_1")
    axC.set_ylabel("x_2")
    axC.set_title("(C) Data Dancing Phase Portrait (Two Moons + 10% Gross Outliers)")
    axC.grid(alpha=0.25)
    axC.legend(loc="lower left", ncol=2, frameon=True, fontsize=7.1)

    # ---------------- Panel D: Clustering Oracle & Unsupervised ARI + Theorem 2 ----------------
    axD = fig.add_subplot(gs[1, 1])
    b_suites = [
        ("B1 Two Moons\n+10% Out (d=2)", r3b["B1_twomoons_outliers"]["summary"]),
        ("B2 Concentric Rings\n+10% Out (d=2)", r3b["B2_ringscore_outliers"]["summary"]),
        ("B3 Anisotropic\n+10% Out (d=16)", r3b["B3_highdim_d16_outliers"]["summary"]),
    ]
    c_methods = [
        ("Horn_Gottlieb_QC", "Horn-Gottlieb QC (2002)", "#7570b3"),
        ("Gaussian_MeanShift", "Gaussian Mean-Shift", "#e6ab02"),
        ("Gaussian_Dance_kNN", "Gaussian k-NN Dance", "#d95f02"),
        ("TOI_Droplet_Dance", "TOI-Droplet Dance (Ours)", "#1b9e77"),
    ]
    xb = np.arange(len(b_suites))
    wb = 0.18
    for idx_m, (m_key, m_lbl, col) in enumerate(c_methods):
        o_vals = [bs[1][m_key]["mean_oracle_ARI"] for bs in b_suites]
        o_errs = [bs[1][m_key]["se_oracle_ARI"] for bs in b_suites]
        u_vals = [bs[1][m_key]["mean_unsup_ARI"] for bs in b_suites]
        off = (idx_m - 1.5) * wb
        axD.bar(xb + off, o_vals, width=wb, yerr=o_errs, capsize=2.5, color=col, alpha=0.88, label=f"{m_lbl} (Oracle)")
        axD.scatter(xb + off, u_vals, marker="o", s=26, facecolor="white", edgecolor="#111111", lw=1.2, zorder=5,
                    label="Pre-Reg Unsup ARI" if idx_m == 0 else None)

    b0 = r3b["B0_drift_law"]
    c_d2 = b0["d2"]["32000"]["cos_sim_theorem2"]
    c_d4 = b0["d4"]["32000"]["cos_sim_theorem2"]
    ms_d2 = b0["d2"]["32000"]["cos_sim_meanshift"]
    axD.text(
        0.02, 0.96,
        f"Thm 2 Drift Fit (m=32k): d=2 cos={c_d2:.4f} (amp=1.001, vs MS {ms_d2:.3f}), d=4 cos={c_d4:.4f}",
        transform=axD.transAxes, va="top", ha="left", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f4f6f7", edgecolor="#bdc3c7")
    )
    axD.set_ylim(0.0, 1.16)
    axD.set_xticks(xb)
    axD.set_xticklabels([b[0] for b in b_suites])
    axD.set_ylabel("Adjusted Rand Index (ARI, incl. Outlier Class)")
    axD.set_title("(D) Non-Convex & High-d Clustering + Outlier Rejection (20 Seeds)")
    axD.grid(axis="y", alpha=0.25)
    axD.legend(loc="lower right", frameon=True, fontsize=7.3)

    out_dir = base / "paper"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = out_dir / "move3_toi_qm_and_dancing.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved publication figure to {fig_path}")


if __name__ == "__main__":
    main()
