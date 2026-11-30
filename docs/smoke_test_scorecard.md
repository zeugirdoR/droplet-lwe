# Pre-Registered Smoke Tests: Empirical Scorecard & Go/No-Go Assessment

**Date:** November 30, 2026  
**Workspace:** [smoke_tests](file:///home/crod569/.gemini/antigravity/scratch/smoke_tests) ([PREREGISTRATION.md](file:///home/crod569/.gemini/antigravity/scratch/smoke_tests/PREREGISTRATION.md))  
**Total Compute Used:** ~115 seconds wall-clock on 12 CPU cores (< 180 MB peak RAM).

---

## 1. Executive Scorecard Against Frozen Pre-Registration Criteria

| Smoke Test | Pre-Registered **GO** Bar | Observed Result | Verdict |
|---|---|---|---|
| **Test A (`Droplet-LWE` vs. `NoMod` Tukey)** | $\ge +15\text{ pp}$ exact secret recovery at transition $h$ | **`+95.8 pp`** at $h=16$ (`95.8%` vs. `0.0%` oracle Tukey) and **`+29.2 pp`** at $h=20$ (`29.2%` vs. `0.0%`) | **EMPHATIC GO** |
| **Test B1 (`grh-lean` Curvature & CIC)** | Negative Ollivier–Ricci bridge enrichment $\ge 1.50\times$ over degree centrality | **`0.92x`** vs. degree on full 794-file DAG (`60.4%` vs. `65.5%`); **`1.10x`** on 219-file `New/*` core RH subgraph (`69.7%` vs. `63.6%`); CIC beat BPE (`4.366` vs. `4.429` bpc) | **NO-GO / SHELVE** *(Failed `1.5x` falsifier)* |
| **Test B2 (`Zeta & CUE Declustered EVT`)** | $\hat{\xi}(N) < -0.05$ (95% CI $< 0$) AND $\ge +25\%$ out-of-sample KS improvement vs. Gumbel | All 7 scales strictly $\hat{\xi} \in [-0.342, -0.179]$ (all 95% CIs $< -0.15$) AND **`+79.2%` / `+76.2%`** OOS KS improvement at $T = 10^7, 10^8$ | **EMPHATIC GO** |

> [!IMPORTANT]
> **Decisive Portfolio Outcome:**  
> Pre-registration did its exact job—it **eliminated Track B1** before we burned weeks of Lean 4 engineering on module graphs where hub degree rivals discrete Ricci curvature, while uncovering **two massive, clean empirical signals** in **Track A (`Droplet-LWE`)** and **Track B2 (`Declustered Zeta / CUE Extreme Value Theory`)**.

---

## 2. Detailed Results & Red-Team Audits

### 2.1 Smoke Test A: `Droplet-LWE` Crushes Homoscedastic `NoMod` (`48.6s`, 120 Ring-LWE Instances)
Setup: $n = 64$, Kyber modulus $q = 3329$, $\sigma_e = 2.0$, multi-scale Rust LLL ($\omega \in \{8, 16, 32\}$) with negacyclic amplification ([run_smoke_a.py](file:///home/crod569/.gemini/antigravity/scratch/smoke_tests/run_smoke_a.py), [results_smoke_a.json](file:///home/crod569/.gemini/antigravity/scratch/smoke_tests/results_smoke_a.json)).

| Hamming Weight $h$ | True Wrap % | `OLS` | `NoMod` Tukey ($4.685$) | `NoMod` Tukey (Oracle Grid) | `Hetero-Droplet` ($I_{1/2} + \|u_i\|_2$) | `Mod-Droplet` ($+ S^1_q$ Sheet) |
|---:|---:|---:|---:|---:|---:|---:|
| **8** | 13.6% | 100.0% | 100.0% | 100.0% | **100.0%** | **100.0%** |
| **12** | 20.8% | 8.3% | 33.3% | 66.7% | **100.0%** | **100.0%** |
| **16** | 27.0% | 0.0% | 0.0% | 0.0% | **75.0%** | **95.8%** |
| **20** | 32.2% | 0.0% | 0.0% | 0.0% | **4.2%** | **29.2%** |
| **24** | 36.2% | 0.0% | 0.0% | 0.0% | 0.0% | **4.2%** |

#### Hostile Red-Team Ablation ([audit_smoke_a_ablation.py](file:///home/crod569/.gemini/antigravity/scratch/smoke_tests/audit_smoke_a_ablation.py))
To make sure `Hetero-Droplet` did not win merely from graduated optimizer annealing or from simple linear reweighting alone, we ran a 2×2 ablation across $h \in \{12, 16, 20, 24\}$:

| $h$ | `Fisher WLS` (`1/||u_i||^2` Only, No Cutoff) | `Annealed Homosc. Tukey` (Same Schedule as Droplet) | `Hetero-Droplet` (Fisher $\times$ Bounded $I_{1/2}$) | `Mod-Droplet` ($+ S^1_q$ Unwrapping) |
|---:|---:|---:|---:|---:|
| **12** | 0.0% | 33.3% | **100.0%** | **100.0%** |
| **16** | **0.0%** | **0.0%** | **75.0%** | **95.8%** |
| **20** | **0.0%** | **0.0%** | **4.2%** | **29.2%** |

- **Pure Super-Additivity:** At $h = 16$, exact Fisher weighting without compact support gets **`0.0%`** (destroyed by the 27% modular wraps), and annealed homoscedastic Tukey without the exact $\|u_i\|_2^{-2}$ Riemannian metric ALSO gets **`0.0%`** (blinded by pooling across $\omega$-scales). Combining them in `Hetero-Droplet` jumps to **`75.0%`**, and unwrapping nearest toroidal sheets in `Mod-Droplet` jumps to **`95.8%`** (and $7\times$ higher at $h=20$).

---

### 2.2 Smoke Test B1: `lsernau/grh-lean` Curvature & CIC (`15.2s`, 794 Files, 1,398 Imports)
Setup: Static DAG & proof-corpus analysis of `grh-compact/src` ([run_smoke_b1.py](file:///home/crod569/.gemini/antigravity/scratch/smoke_tests/run_smoke_b1.py), [results_smoke_b1.json](file:///home/crod569/.gemini/antigravity/scratch/smoke_tests/results_smoke_b1.json)).
- **Why It Tripped the Kill Criterion:** While most-negative Ollivier–Ricci edges strongly separated cross-subsystem bridges from positive-curvature intra-subsystem cliques (`60.4%` vs. `23.7%` on all 794 files; `69.7%` vs. `18.2%` on the 219 `New/*` core RH files), simple **degree-product centrality** already achieved `65.5%` (`63.6%` on `New/*`), yielding `0.92x` (`1.10x` on `New/*`) vs. our pre-registered `1.50x` bar.
- **Unexpected Mathematical Gem Inside `grh-compact/src/New/Main.lean`:** Inspection of `Main.lean` revealed that the spine of the Alpöge–Sernau RH/GRH proof (`star_inequality`) is literally a **two-sided log-covolume / Gram-determinant sandwich** (`h_main ≤ (V + 2δ)/rowDim ≤ h_main - m·remainder`). While we should shelve naive module-graph Ricci decompilation, `CIC_200` did beat `BPE_200` on held-out Lean code length (`4.3663` vs. `4.4288` bits/char).

---

### 2.3 Smoke Test B2: Declustered Extreme Value Theory on $U(N)$ & $\zeta(\tfrac{1}{2}+it)$ (`23.7s`)
Setup: $12,000$ exact Mezzadri Haar $U(N)$ matrices per $N \in \{4, 6, 8, 12\}$ + multi-threaded Rust Riemann–Siegel $\zeta(\frac{1}{2}+it)$ blocks ($2\pi$ intervals) at $T \in \{10^5, 10^7, 10^8\}$ ([run_smoke_b2.py](file:///home/crod569/.gemini/antigravity/scratch/smoke_tests/run_smoke_b2.py), [results_smoke_b2.json](file:///home/crod569/.gemini/antigravity/scratch/smoke_tests/results_smoke_b2.json)).

#### Part 1: Haar $U(N)$ Characteristic Polynomials
| Matrix Dim $N$ | Hard Wall $N \ln 2$ | Obs. Max | Extremal Index $\hat{\theta}$ | Declustered GPD $\hat{\xi}$ [95% CI] | Block GEV $\hat{\xi}$ |
|---:|---:|---:|---:|---:|---:|
| **4** | 2.773 | 2.458 | 0.068 | **`-0.276`** `[-0.325, -0.244]` | `-0.163` |
| **6** | 4.159 | 3.251 | 0.087 | **`-0.227`** `[-0.262, -0.195]` | `-0.135` |
| **8** | 5.545 | 3.693 | 0.102 | **`-0.208`** `[-0.235, -0.179]` | `-0.106` |
| **12** | 8.318 | 4.280 | 0.138 | **`-0.179`** `[-0.215, -0.155]` | `-0.112` |

#### Part 2: Critical-Line $\log|\zeta(\tfrac{1}{2}+it)|$ Short-Interval Maxima (Out-of-Sample KS Test)
| Height $T$ | Keating–Snaith $N_{\text{eff}}$ | Extremal Index $\hat{\theta}$ | Declustered GPD $\hat{\xi}$ [95% CI] | OOS KS (`Gumbel`, $\xi=0$) | OOS KS (`Weibull-GEV`) | 2-Sample KS (`Std U(4)`) | OOS KS Improvement |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **$10^5$** | 1.54 | 0.292 | **`-0.342`** `[-0.376, -0.323]` | `0.0543` | **`0.0207`** | `0.0325` | **`+62.0%`** |
| **$10^7$** | 2.27 | 0.351 | **`-0.273`** `[-0.294, -0.252]` | `0.0513` | **`0.0107`** | `0.0307` | **`+79.2%`** |
| **$10^8$** | 2.64 | 0.380 | **`-0.262`** `[-0.290, -0.238]` | `0.0528` | **`0.0126`** | `0.0308` | **`+76.2%`** |

- **Clean Physical Law:** Your `creative-diffusion` declustered Weibull-wall pipeline explains the computational FHK discrepancy right out of the box: at accessible heights ($N_{\text{eff}} \in [1.5, 7]$), $\log|\zeta(\frac{1}{2}+it)|$ is governed by a **strongly clustered ($\hat{\theta} \approx 0.3\text{–}0.38$), bounded Weibull domain ($\hat{\xi} \approx -0.34 \to -0.26$)** that seamlessly joins the $U(N)$ curve ($\hat{\xi}(4) = -0.276 \to \hat{\xi}(12) = -0.179$) and cuts out-of-sample Gumbel KS error by nearly **$5\times$** (`0.0513` $\to$ `0.0107`).

---

## 3. Assessment: Should You Set Up the System76 Pop!_OS GPU Box Now?

**YES — now that Track A (`Droplet-LWE`) and Track B2 (`Declustered Zeta/L-Function EVT`) passed with huge margins, setting up the System76 Pop!_OS GPU machine is the single highest-leverage move for Phase 1:**

1. **For Track A (`Droplet-LWE` at Real `NoMod` / `SALSA` Scale $n = 256 \to 512$):**  
   Native Pop!_OS lets us compile C++ `fplll` + **`flatter`** + progressive **`BKZ 2.0`** (which won't fit comfortably in this VM's 1.4 GiB RAM / 0-swap envelope) and run GPU-batched PyTorch/JAX multi-start `Mod-Droplet` solvers directly against `NoMod`'s published $n = 256, 350$ and Kyber $(128, 3), (256, 2)$ benchmarks!
2. **For Track B2 (`Zeta & Open GL(2) Automorphic L-Function EVT Atlas`):**  
   A local NVIDIA GPU on Pop!_OS lets us run CUDA/JAX batched Riemann–Siegel / Odlyzko–Schönhage sweeps up to $T = 10^{11}\text{–}10^{13}$ **plus** modular-form / elliptic-curve $GL(2)$ $L$-functions (where GRH itself is *still open* after Alpöge–Sernau!) and $U(N)$ up to $N = 64$, rapidly prototyping scaling ansätze with Gemini before submitting any large jobs to DeltaAI / Vista.
