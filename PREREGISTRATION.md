# Pre-Registration Protocol: Optimal Pair Smoke Tests (Tracks A, B1, B2)

**Locked Timestamp:** 2026-11-30T08:28:00-05:00  
**Status:** FROZEN BEFORE DATA GENERATION & EXECUTION  
**Hardware Envelope:** 12-core Intel i5-1235U, Peak RAM limit $\le 250\text{ MB}$ per test (1.4 GiB free system RAM, 0 B swap).

---

## Smoke Test A: Bounded Information Geometry (`Droplet-LWE`) vs. `NoMod` Tukey Biweight

### Hypothesis
In lattice-preprocessed sparse Ring/Module-LWE ($b \equiv As + e \pmod q$, $q = 3329$, $\sigma_e = 2.0$), saved short linear combinations $u_i \in \mathbb{Z}^m$ produce heteroscedastic amplified noise $\sigma_i = \|u_i\|_2 \sigma_e$ and frequent modulo-$q$ wrap-arounds ($k_i \neq 0$). Replacing `NoMod`'s homoscedastic Tukey biweight M-estimator (`arXiv:2510.02162`) with exact Bounded Information Geometry (`Hetero-Droplet` using exact $\sigma_i$ + curved $I_{1/2}$ Hellinger separation, and `Mod-Droplet` adding toroidal nearest-sheet recovery gated by a Fisher phase-washout horizon $\sigma_i < \kappa q$) significantly increases exact secret recovery across the hardness transition.

### Frozen Experimental Grid
- **Dimensions & Sparsity:** Ring/LWE dimension $n = 64$, modulus $q = 3329$, noise $\sigma_e = 2.0$, binary secrets $s \in \{0, 1\}^n$ with Hamming weights $h \in \{8, 12, 16, 20, 24\}$ (`24` seeds per cell = `120` instances total).
- **Preprocessing (Identical Across All Estimators):** Multi-scale $q$-ary dual LLL reduction in Rust (`--release`) across $\omega \in \{8, 16, 32\}$ with negacyclic rotation amplification, producing a shared heteroscedastic equation pool $(\tilde{A}, \tilde{b}, \|u\|_2)$ per seed.
- **Methods Compared (Evaluated by Exact Secret Recovery & F1 on Support):**
  1. `OLS`: Ridge-regularized least squares + box projection.
  2. `NoMod-Tukey`: IRLS with MAD scale $\hat{s}$, evaluated both at standard $c = 4.685$ and best-of-grid $c \in \{3.0, 4.685, 6.0\}$ (giving the baseline every advantage).
  3. `Hetero-Droplet`: Self-dual ($\delta = 1/2, \nu = 1/2$) Droplet IRLS using exact row noise $\sigma_i = \|u_i\|_2 \sigma_e$ and curved $I_{1/2}(r_i; \sigma_i) = 4(1 - \exp(-r_i^2 / 8\sigma_i^2))$.
  4. `Mod-Droplet`: Initialized from `Hetero-Droplet`, refining on toroidal wrapped residuals $r_i^{\bmod} = (\tilde{b}_i - \langle \tilde{a}_i, s\rangle) \bmod^\pm q$ with phase-washout horizon cutoff $\sigma_i < 0.18 q$.

### Pre-Registered Go / Kill Criteria
- **GO:** `Hetero-Droplet` or `Mod-Droplet` beats `NoMod-Tukey` (even oracle-$c$ tuned) by **$\ge 15$ percentage points** in exact secret recovery on at least one transition Hamming weight $h$, OR raises overall recovery rate across transition cells by $\ge 10$ percentage points.
- **KILL / PIVOT:** Advantage $< 5$ percentage points across all cells (or worse than oracle-tuned Tukey).

---

## Smoke Test B1: Discrete Ricci Curvature & CIC Compression on `lsernau/grh-lean`

### Hypothesis
In Luke Sernau's condensed Lean 4 formalization of RH/GRH (`lsernau/grh-lean`, `grh-compact/`), (1) edges with strongly negative Ollivier–Ricci curvature ($\kappa_{\text{OR}} < 0$) on the module/declaration dependency DAG preferentially isolate architectural bridges between top-level mathematical subsystems compared to degree/betweenness/PageRank baselines, and (2) CIC-penalized token merging achieves lower description length (bits/char) or cleaner syntactic token alignment than greedy BPE at matched vocabulary budgets.

### Pre-Registered Go / Kill Criteria
- **GO:** Top-decile most negative Ollivier–Ricci edges achieve **$\ge 1.5\times$ enrichment** for cross-subsystem bridge edges over degree centrality (and outperform random/positive-curvature edges), AND CIC merge scoring yields measurable description-length / entropy structure over greedy BPE.
- **KILL / PIVOT:** Negative Ollivier–Ricci curvature shows $< 1.15\times$ cross-subsystem bridge enrichment, or graph is too uniform/tree-trivial to separate mathematical stages.

---

## Smoke Test B2: Declustered Extreme Value Theory on $U(N)$ & $\zeta(\tfrac{1}{2}+it)$ (`creative-diffusion`)

### Hypothesis
At computationally accessible heights $T \in [10^5, 10^9]$ where Keating–Snaith effective dimension $N_{\text{eff}}(T) = \frac{1}{2\pi}\log(T/2\pi) \in [1.5, 3.0]$ (and across exact Haar $U(N)$ ensembles for $N \in \{4, 6, 8, 12\}$), short-interval maxima of $\log|\zeta(\frac{1}{2}+it)|$ and $\log|\det(I - e^{-i\theta}U)|$ exhibit:
1. Significant local burst clustering ($\hat{\theta} < 0.5$ on fine grids, demonstrating burst-recounting bias if undeclustered),
2. Strictly negative **bounded Weibull GPD tail index $\hat{\xi}(N) < -0.05$** (due to the finite-$N$ $N\log 2$ / finite-Euler wall) systematically relaxing toward $0^-$ as $N$ grows, and
3. Significantly smaller Kolmogorov–Smirnov distance between centered/scaled $\zeta(\frac{1}{2}+it)$ maxima and matched finite-$N$ $U(N)$ / GEV($\xi < 0$) than against the naive asymptotic i.i.d. Gumbel ($\xi = 0$) law.

### Pre-Registered Go / Kill Criteria
- **GO:** Clean monotonic/negative Weibull signature $\hat{\xi}(N) < -0.05$ across $N \in \{4, 6, 8, 12\}$ with 95% bootstrap CIs excluding $0$, strong burst clustering $\hat{\theta} < 0.5$ resolved by declustering, AND finite-$N$ / Weibull law improves KS fit to $\zeta(\frac{1}{2}+it)$ maxima at $T = 10^7, 10^8$ by **$\ge 25\%$** relative to standard Gumbel ($\xi = 0$).
- **KILL / PIVOT:** $\hat{\xi}(N)$ bootstrap CIs straddle $0$ indistinctly or finite-$N$ Weibull/CUE fails to improve over standard Gumbel on $\zeta(\frac{1}{2}+it)$.
