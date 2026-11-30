# Pre-Registration Protocol: Phase 1A — Scaled `Droplet-LWE` (Binary, Sparse Ternary & Exact Ternary-Error LWE)

**Locked Timestamp:** 2026-11-30T11:29:00-05:00 (Amended prior to any Phase-1A data generation)  
**Status:** FROZEN PRIOR TO PHASE-1A DATA GENERATION  
**Hardware Target:** System76 Pop!_OS — 24-core / 32-thread Intel Core i9-14900HX, 62 GiB RAM, NVIDIA GeForce RTX 4070 Laptop GPU (8 GiB VRAM, CUDA).

---

## 1. Scientific Objective & Core Geometric Hypotheses

In Smoke Test A ($n = 64, q = 3329, \sigma_e = 2.0$, LLL-only), Bounded Information Geometry (`Hetero-Droplet` and `Mod-Droplet`) achieved `75.0%` and `95.8%` exact binary secret recovery at Hamming weight $h = 16$ (`27.0%` wraps) vs. `0.0%` for `NoMod` Tukey (`arXiv:2510.02162`), even with oracle $c$-grid tuning and matched annealing schedules.

Phase 1A scales this test to full cryptographic benchmarking dimensions ($N \in \{128, 256, 350\}$), progressive `flatter` + `fplll` BKZ-2.0 reduction, rank-2 Module-LWE, **and exact Ternary-Secret / Ternary-Error LWE** ($s \in \{-1, 0, +1\}^N, e \in \{-1, 0, +1\}^m$):

### Hypothesis 1A-1 (Scale & Distribution Invariance vs. `NoMod`)
Across $N \in \{128, 256, 350\}$ under identical `flatter` + progressive `fplll` BKZ-$\beta$ equation pools $(\tilde{A}, \tilde{b}, \|u\|_2, \|u\|_1)$, `Hetero-Droplet` and `Mod-Droplet` retain a **$\ge +15\text{ pp}$ exact recovery advantage** over `NoMod` Tukey on both sparse binary ($\{0, 1\}^N$) and zero-centered sparse ternary ($\{-1, 0, +1\}^N$) secrets.

### Hypothesis 1A-2 (Toroidal Breakdown Wall & GPU Multi-Start Basin Hopping)
When $N \ge 256$ or $h$ enters the high-wrap regime ($> 40\%$ true modular wrap-arounds $k_i \neq 0$), all purely non-modular estimators (`OLS`, `NoMod-Tukey`, and non-modular `Hetero-Droplet`) hit a breakdown wall, whereas periodic toroidal `Mod-Droplet` on $S^1_q = \mathbb{R}/q\mathbb{Z}$ retains its global minimum at $s^*$ whenever $\sigma_i = \|u_i\|_2 \sigma_e < \kappa q$. Running **batched second-order GPU multi-start IRLS ($B = 64$ parallel basins on RTX 4070)** unlocks `Mod-Droplet` past this breakdown wall while giving `NoMod-Tukey` the **identical $B = 64$ GPU multi-start budget** does not.

### Hypothesis 1A-3 (Exact Compact-Support Advantage on Ternary-Error LWE, $e \in \{-1, 0, +1\}^m$)
In ternary-error LWE ($e_j \sim \operatorname{Unif}\{-1, 0, +1\}$, $\sigma_e = \sqrt{2/3} \approx 0.8165$, $\|e\|_\infty \le 1$):
1. **Why Non-Modular `NoMod` Still Breaks:** Shrinking $e$ does *not* reduce modulo-$q$ wraps, which are driven by $\langle \tilde{a}_i, s\rangle$ exceeding $\pm q/2$. Thus `NoMod` Tukey still collapses once wraps cross ~35–45%.
2. **Dual $\ell_2 / \ell_1$ Compact Geometry for `Droplet-LWE`:** Every reduced equation $u_i \in \mathbb{Z}^m$ has **both** a sharper Fisher variance $\sigma_i^2 = \frac{2}{3}\|u_i\|_2^2$ (extending the toroidal phase-washout horizon $\sigma_i < 0.18 q$ by $2.45\times$ in $\|u_i\|_2$) **and** an **exact deterministic Hölder compact-support wall**
   $$|u_i^\top e| \le \|u_i\|_1 \, \|e\|_\infty = \|u_i\|_1 \quad \text{with probability } 1.$$
   Intersecting the curved $I_{1/2}$ Droplet envelope with the annealed deterministic $\ell_1$ box $|r_i| \le \|u_i\|_1$ enables `Mod-Droplet` to recover significantly denser ternary secrets at $N \in \{128, 256, 350\}$ than `NoMod` Tukey.

---

## 2. Frozen Experimental Grid & Deterministic Seed Schedule

Every instance seed is deterministically locked by:
$$\text{rng\_seed}(N, k, \text{stype}, \text{etype}, h, \text{trial}) = 2000000 + 10000 N + 2000 k + 1000\,\text{stype} + 500\,\text{etype} + 25 h + \text{trial}$$
where:
- $\text{stype} \in \{0, 1\}$: `0` = sparse binary $s \in \{0, 1\}^N$; `1` = balanced sparse ternary $s \in \{-1, 0, +1\}^N$ ($\lfloor h/2 \rfloor$ ones, $h - \lfloor h/2 \rfloor$ minus-ones).
- $\text{etype} \in \{0, 1\}$: `0` = rounded Gaussian $e_j = \operatorname{round}(\mathcal{N}(0, 2.0^2))$; `1` = exact uniform ternary $e_j \sim \operatorname{Unif}\{-1, 0, +1\}$ ($\sigma_e = \sqrt{2/3}$).

### Tier 1: Dimension $N = 128$ — Binary, Ternary-Secret & Exact Ternary-Error ($q = 3329$)
- **1A (`T1A_Ring128_Bin_Gauss`):** $n = 128, k = 1$, binary $s$, Gaussian $\sigma_e = 2.0$, $\omega \in \{6, 12, 24\}$ `flatter` + BKZ-20, $h \in \{12, 16, 20, 24, 28\}$ (**16 seeds/cell**).
- **1B (`T1B_Ring128_Tern_Gauss`):** $n = 128, k = 1$, ternary $s$, Gaussian $\sigma_e = 2.0$, $\omega \in \{6, 12, 24\}$ `flatter` + BKZ-20, $h \in \{12, 16, 20, 24, 28\}$ (**16 seeds/cell**).
- **1C (`T1C_Ring128_Tern_TernErr`):** $n = 128, k = 1$, ternary $s \in \{-1,0,1\}^{128}$, **exact ternary $e \in \{-1,0,1\}^{128}$**, $\omega \in \{3, 6, 12\}$ `flatter` + BKZ-20, $h \in \{16, 24, 32, 40, 48\}$ (**16 seeds/cell**).
- **1D (`T1D_GenLWE128_Tern_TernErr` — Unstructured Random-$A$ Ternary LWE):** Non-ring general LWE ($N = 128, m = 256$ i.i.d. uniform rows in $\mathbb{Z}_q$, zero negacyclic structure, matching today's unstructured ternary-LWE debate), ternary $s \in \{-1,0,1\}^{128}$ + **exact ternary $e \in \{-1,0,1\}^{256}$**, $\omega \in \{2, 4, 8, 16\}$ `flatter` + BKZ-20, $h \in \{16, 24, 32, 48, 85\}$ (up to full uniform ternary density $h = 85 \approx \frac{2}{3}N$, **12 seeds/cell**).

### Tier 2: Full Kyber Degree $N = 256$ — Binary, Exact Ternary & Module-LWE ($q = 3329$)
- **2A (`T2A_Ring256_Bin_Gauss`):** $n = 256, k = 1$ ($d = 512$), binary $s$, Gaussian $\sigma_e = 2.0$, $\omega \in \{6, 12, 24\}$ `flatter` + BKZ-20, $h \in \{10, 14, 18, 22\}$ (**12 seeds/cell**).
- **2B (`T2B_Ring256_Tern_TernErr`):** $n = 256, k = 1$ ($d = 512$), **ternary $s \in \{-1,0,1\}^{256}$ + exact ternary $e \in \{-1,0,1\}^{256}$**, $\omega \in \{3, 6, 12\}$ `flatter` + BKZ-20, $h \in \{12, 18, 24, 32\}$ (**12 seeds/cell**).
- **2C (`T2C_ModLWE_128x2_Bin_Gauss`):** Rank-2 Module-LWE $(n_{\text{ring}}, k) = (128, 2)$ ($N = 256, d = 512$), binary $s$, Gaussian $\sigma_e = 2.0$, $\omega \in \{6, 12, 24\}$ `flatter` + BKZ-20, $h \in \{10, 14, 18, 22\}$ (**12 seeds/cell**).

### Tier 3: `NoMod` Published Ceiling Head-to-Head at $N = 350$ ($q = 3329$)
- **3A (`T3A_Ring350_Bin_Gauss`):** $n = 350, k = 1$ ($d = 700$), binary $s$, Gaussian $\sigma_e = 2.0$, $\omega \in \{8, 16\}$ `flatter` + BKZ-18, $h \in \{8, 12, 16, 20\}$ (**10 seeds/cell**).
- **3B (`T3B_Ring350_Tern_TernErr`):** $n = 350, k = 1$ ($d = 700$), **ternary $s \in \{-1,0,1\}^{350}$ + exact ternary $e \in \{-1,0,1\}^{350}$**, $\omega \in \{4, 8\}$ `flatter` + BKZ-18, $h \in \{10, 16, 22, 28\}$ (**10 seeds/cell**).

---

## 3. Hostile Red-Team Baselines & Matched GPU Budgets

On every instance's shared reduced equation pool $(X, y, \|u\|_2, \|u\|_1)$, all 7 estimators are evaluated with the same public residual verifier:

1. `OLS`: Ridge least squares toward prior mean ($0.5$ binary, $0.0$ ternary).
2. `Fisher_WLS`: Unbounded heteroscedastic Fisher metric $g_i \propto (\|u_i\|_2^2 \sigma_e^2 + 0.5)^{-1}$ without compact cutoff.
3. `NoMod_Tukey_Oracle1`: Homoscedastic Tukey IRLS given graduated annealing (`0.85**step`) AND oracle $c \in \{3.0, 4.685, 6.0\}$.
4. `NoMod_Tukey_GPU64`: **Batched RTX 4070 GPU Multi-Start (`B = 64` parallel basins)** homoscedastic annealed Tukey IRLS.
5. `Hetero_Droplet_1`: Single-start curved Hellinger $I_{1/2}$ Droplet IRLS ($I_{\max} = 3.6$, plus annealed Hölder compact wall $|r_i| \le \|u_i\|_1$ when $\text{etype}=1$).
6. `Mod_Droplet_1`: Single-start toroidal $S^1_q$ nearest-sheet Droplet IRLS initialized from `Hetero_Droplet_1`, gated by Fisher horizon $\sigma_i < 0.18 q$ (and Hölder $\ell_1$ wall when $\text{etype}=1$).
7. `Mod_Droplet_GPU64_L2`: **Batched RTX 4070 GPU Multi-Start (`B = 64`)** toroidal `Mod-Droplet` using $\ell_2$ Hellinger + $S^1_q$ unwrapping *without* the $\ell_1$ Hölder box wall (isolates the $\ell_1$ compact-wall contribution on ternary-error cells).
8. `Mod_Droplet_GPU64`: **Batched RTX 4070 GPU Multi-Start (`B = 64` parallel basins)** full toroidal `Mod-Droplet` IRLS (with exact Hölder $\|u_i\|_1$ compact box wall when $\text{etype}=1$, strictly matched to `NoMod_Tukey_GPU64`).

---

## 4. Quantitative Pre-Registered GO / KILL Criteria

- **EMPHATIC GO:**
  1. Across $N \in \{128, 256, 350\}$ on both Gaussian-error (`NoMod` regime) and **exact Ternary-Error (`{-1,0,1}` regime)** benchmarks, `Mod_Droplet_GPU64` (or `Mod_Droplet_1`) beats matched-budget `NoMod_Tukey_GPU64` by **$\ge +20\text{ percentage points}$** at transition Hamming weights $h$.
  2. On exact Ternary-Error LWE (`T1C`, `T2B`, `T3B`), `Mod_Droplet_GPU64` recovers secrets cleanly in cells where true modular wrap rates exceed **40%–50%** and non-modular `NoMod_Tukey_GPU64` collapses below 10%.
- **PARTIAL GO / REFINEMENT:**
  - `Droplet-LWE` achieves $\ge +15\text{ pp}$ on Gaussian or binary cells, or on ternary cells only, while one regime shows $< 10\text{ pp}$ separation (document exact geometric boundary).
- **KILL / PIVOT:**
  - Advantage over matched `NoMod_Tukey_GPU64` falls to **$< +5\text{ pp}$** across $N \in \{128, 256\}$ once BKZ-20 + 64 GPU restarts are given to `NoMod`.

---

## 5. Explicit Non-Hype Scope Boundary (Always State in Reports)
This benchmark evaluates **concrete hybrid lattice-reduction + statistical decoding** (the `SALSA` / `NoMod` cryptanalytic paradigm for sparse/small-support Ring- and Module-LWE). It relies on polynomial-time/BKZ lattice preprocessing to reach the Fisher horizon $\sigma_i < \kappa q$, and **does not claim an asymptotic break of general dense LWE or full NIST ML-KEM-768/1024**.
