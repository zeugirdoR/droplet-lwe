# Frozen Pre-Registration Protocol: Move 3 (`TOI-QM` Path-Integral Density Estimation and Data Dancing)

**Timestamp:** December 1, 2026 (Locked prior to any Move 3 code execution)  
**Authors:** Carlos C. Rodríguez and Antigravity (Google DeepMind / Gemini)  
**Directory:** `/home/crod569/antigravity/smoke_tests/toi_qm_dancing/`  
**Foundational Sources:**
- C. C. Rodríguez, *CV-NP Bayesianism by MCMC*, `arXiv:physics/9712041v2` (Dec 19, 1997).
- D. Horn and A. Gottlieb, *Algorithm for Data Clustering in Pattern Recognition Problems Based on Quantum Mechanics*, *Phys. Rev. Lett.* **88**, 018702 (2002), `arXiv:physics/0107063`.
- C. C. Rodríguez, *Robust Sequential Tracking via Bounded Information Geometry and Non-Parametric Field Actions*, `arXiv:2603.13613` (2026).

---

## 1. Theoretical Predictions to Test (Frozen Analytic Claims)

1. **Theorem 1 (Resolution of the 1997 `QM: |\Phi_n|^2` Open Problem — Escort Condensate vs. Hellinger Wavefunction Path Sums):**
   - **(a) Unweighted Born Path-Sum Condensate Limit:** For the unweighted path-sum wave amplitude $\Phi_n^{\mathrm{QM}}(x_0, x_{1:n}\mid h) = n^{-(n+1)/2}\sum_{\underline{i}}\prod_{j=0}^n \psi_h(x_j - x_{i_j})$ with $\|\psi\|_{L^2}=1$ and $c_\psi = \int_{\mathbb{R}^d} \psi(u)\,du \neq 0$, the expected marginal Born numerator satisfies the exact loop-pair decomposition
     $$\mathbb{E}\bigl[|\Psi_n(x; h)|^2\bigr] \;=\; \frac{1}{n}\bigl(|\psi|_h^2 * f\bigr)(x) \;+\; \frac{n-1}{n}\,h^d\,\bigl|(\psi_h * f)(x)\bigr|^2.$$
     Consequently, in the macroscopic smooth regime $n h^d \to \infty, h \to 0$, the normalized unweighted Born estimator converges not to $f(x)$ but to the **order-2 escort condensate** $p^{(2)}(x) = f(x)^2 / \int f(y)^2\,dy$. **Pre-registered negative/structural prediction:** `Born_Condensate_Unweighted` will exhibit systematically *worse* $L_2$ Integrated Squared Error (`ISE`) and $L_1$ error than linear KDE on diffuse/multimodal densities, even while sharpening modal peaks.
   - **(b) Fisher-Weighted 4th-Order `TOI-QM` Hellinger Wavepacket Estimator:** Lifting the path sum onto the Fisher--Rao Hellinger sphere $S^\infty_+ = \{\psi = \sqrt{f} : \|\psi\|_{L^2}=1\}$ via pilot root-density inverse weights $\hat{f}_{\mathrm{pilot}}(X_k)^{-1/2}$ and a **sign-changing compact-support 4th-order TOI wavepacket**
     $$K^{(4)}_{\mathrm{TOI}}(u) \;=\; c_d\,\bigl[1 - \|u\|_2^2 / R^2\bigr]_+^2 \bigl(1 - \alpha_d \|u\|_2^2 / R^2\bigr), \qquad \int_{\mathbb{R}^d} u_a u_b K^{(4)}_{\mathrm{TOI}}(u)\,du = 0,$$
     yields $\widehat{f}_{\mathrm{TOI\text{-}QM}}(x; h) = |\widehat{\psi}_{\mathrm{TOI\text{-}QM}}(x; h)|^2 / Z_n$ satisfying **simultaneous strict non-negativity ($\widehat{f} \ge 0$ everywhere), compact support, and $O(h^4)$ interior bias cancellation**, with automatic outlier-proof bandwidth selection via the self-dual ($\nu = 1/2$) TOI / Hellinger proper scoring functional
     $$\mathcal{J}_{1/2}(h) \;=\; \frac{3}{n}\sum_{j=1}^n \widehat{f}_{-j}(X_j; h)^{1/2} \;-\; 2\int_{\mathbb{R}^d} \widehat{f}(x; h)^{3/2}\,dx.$$

2. **Theorem 2 (Continuum Escort-Bohmian Drift Law of Rodríguez's Data Dancing):**
   - For $Y_1, \dots, Y_m \stackrel{\text{iid}}{\sim} p(y)$ on $\mathbb{R}^d$ in the local $k$-nearest-neighbor regime $1 \ll k \ll m$, the expected single-step Data Dancing displacement $\mathbb{E}[\bar{Y}_{\mathcal{N}_k(x)} - x]$ obeys the exact leading-order continuum law
     $$v_{\mathrm{Dance}}(x) \;=\; \frac{1}{d + 2}\left(\frac{k}{m V_d}\right)^{2/d} p(x)^{-2/d}\,\nabla \ln p(x) \;+\; O\!\left((k/m)^{4/d}\right),$$
     where $V_d = \pi^{d/2}/\Gamma(d/2+1)$. Unlike ordinary Euclidean mean-shift ($\propto \nabla \ln p$), the conformal factor $p(x)^{-2/d}$ is Riemannian gradient ascent under $g_{ab} = p(x)^{2/d}\delta_{ab}$. Under unbounded Gaussian KDE, $p(x_{\mathrm{out}})^{-2/d} \gg 1$ launches isolated outliers across empty space into true clusters, whereas under a **compact-support Self-Dual TOI Droplet horizon** ($\|y - x\|_2 \le R h$), isolated outliers remain inside symmetric self-bubbles with zero expected drift ($\mathbb{E}[\Delta x_{\mathrm{out}}] = 0$).

---

## 2. Frozen Experimental Grid, Seeds, and Hostile Red-Team Baselines

### Experiment 3A: Path-Integral & `TOI-QM` Non-Parametric Density Estimation (`seed_base = 20261201`)

All bandwidth-optimized estimators search the **exact same 60-point log-spaced multiplier grid** $h \in [0.12\,h_{\mathrm{Silv}},\, 3.50\,h_{\mathrm{Silv}}]$ (where $h_{\mathrm{Silv}}$ is computed from the **median absolute deviation** `MAD / 0.6745` so the grid range itself never handicaps Gaussian baselines under outliers):

1. `Silverman_Gauss`: Classical Gaussian KDE with standard sample-std Silverman bandwidth (the textbook default).
2. `LCV_Gauss`: Gaussian KDE with Leave-One-Out Likelihood Cross-Validation (`max_h \sum_j \ln f_{-j}(X_j; h)`).
3. `CV_MCMC_1997`: Rodríguez's exact 1997 `arXiv:physics/9712041` Algorithm 4.1.1 Metropolis path-sum posterior-mean bandwidth ($\delta = 1$, $500$ burn-in sweeps + $4{,}000$ sampling sweeps).
4. `Linear_HO4_Gauss`: Classical 4th-order sign-changing Gaussian kernel $K^{(4)}(u) = \prod_{a=1}^d \frac{1}{2}(3 - u_a^2)\phi(u_a)$ selected by exact Least-Squares Cross-Validation (`LSCV`), evaluated both raw (recording negative lobe depth $\min_x \hat{f}(x)$) and clipped-renormalized $[\hat{f}(x)]_+ / Z$.
5. `Born_Condensate_Unweighted`: Unweighted Page-6 Born $|\Psi_n(x; h)|^2 / Z$ with Gaussian wavepacket and $\mathcal{J}_{1/2}(h)$ selection (included specifically to test Theorem 1a's negative prediction).
6. `TOI_Droplet_BHHJ`: Positive compact-support Self-Dual ($\nu = 1/2$) TOI Droplet kernel $K_{\mathrm{TOI}}(u) \propto [1 - \|u\|_2^2/R^2]_+^2$ ($R = \sqrt{7}$ in $d=1$ so unit variance matches standard scale) selected by self-dual $\mathcal{J}_{1/2}(h)$.
7. `TOI_QM_Born4`: Fisher-weighted 4th-order Born wavepacket estimator $\widehat{f}_{\mathrm{TOI\text{-}QM}}(x; h) = |\widehat{\psi}_{\mathrm{TOI\text{-}QM}}(x; h)|^2 / Z_n$ using compact-support sign-changing $K^{(4)}_{\mathrm{TOI}}$ and pilot `TOI_Droplet_BHHJ` root-density weights, selected by the exact same $\mathcal{J}_{1/2}(h)$ functional.

**Datasets & Sample Counts:**
- **A1 (1997 Old Faithful Historical Suite):** Silverman (1986) Table 2.2 ($n = 107$ eruption durations scaled $\times 100$ as in `9712041.pdf` Figure 3):
  - `A1_clean`: $n = 107$ clean observations;
  - `A1_paired_1997`: $n = 109$ (`107` + paired outliers `[610, 620]` from `9712041.pdf` p. 9);
  - `A1_isolated`: $n = 109$ (`107` + isolated outliers `[540, 680]` with no nearby partner).
- **A2 (1997 Page-9 Asymmetric Bimodal Mixture, 40 seeds, $n = 200$):** $0.5\,\mathcal{N}(-1, 0.5^2) + 0.5\,\mathcal{N}(1, 1.0^2)$, evaluated both clean (`0%` outliers) and contaminated (`5%` isolated uniform outliers in `[8, 14]`, replacing 10 points).
- **A3 (Multi-Scale 3-Mode Smooth Density, 40 seeds, $n = 400$):** $0.50\,\mathcal{N}(-1.5, 0.35^2) + 0.30\,\mathcal{N}(0.5, 0.22^2) + 0.20\,\mathcal{N}(2.2, 0.40^2)$, evaluated clean (`0%` outliers) and contaminated (`5%` isolated outliers in `[8, 14]`).
- **A4 (Multivariate $d = 4$ Trimodal Mixture + $5\%$ Gross Outliers, 30 seeds, $n = 300$):** Equal mixture of $\mathcal{N}(\mu_c, 0.45^2 I_4)$ at $\mu_1 = (-2,0,0,0), \mu_2 = (2,0,0,0), \mu_3 = (0,2.5,0,0)$ plus $5\%$ uniform outliers in $[9, 13]^4$, evaluated via Monte Carlo $L_1$ error and clean held-out log-likelihood on $N_{\mathrm{test}} = 3{,}000$ clean draws.

### Experiment 3B: Theorem 2 Drift Law & Data Dancing vs. Horn--Gottlieb Quantum Clustering (`seed_base = 20261202`)

1. **B0 (Numerical Audit of Theorem 2 Continuum Drift Law):** Across $d \in \{1, 2, 4\}$ on bimodal asymmetric test densities ($k = 24$, $m \in \{500, 2000, 8000, 32000\}$, $400$ Monte Carlo repetitions per $m$), measure cosine similarity and relative $L_2$ slope match between empirical Data Dancing velocity $\bar{\Delta x}(x)$ and Theorem 2's conformal law $\frac{1}{d+2}(\frac{k}{m V_d})^{2/d} p(x)^{-2/d}\nabla \ln p(x)$ vs. standard Euclidean mean-shift $\propto \nabla \ln p(x)$.
2. **Clustering & Outlier-Rejection Campaign (20 seeds per benchmark):** Every method receives the **exact same 12-point scale multiplier grid** $s \in \mathrm{geomspace}(0.20, 1.80, 12) \times h_{\mathrm{ref}}$ ($h_{\mathrm{ref}} = \mathrm{MAD\_scale} \cdot n^{-1/(d+4)}$), $T = 45$ dynamical steps (and $T = 60$ exact analytical gradient steps for `Horn_Gottlieb_QC` and `Gaussian_MeanShift`), $m = 2{,}048$ virtual particles/step and $k = 16$ neighbors ($\eta = 0.35$) for both `Gaussian_Dance_kNN` and `TOI_Droplet_Dance`, and the **exact same connected-attractor basin graph rule** (merge terminal positions within $0.85\,s$, assign connected components of size $< 3$ to outlier class `-1`; for `TOI_Droplet_Dance`, edges additionally require non-zero Droplet overlap $\|x_i^{(T)} - x_j^{(T)}\|_2 \le 1.25\,R s$ and trajectory self-bubble points with mean active external virtual-neighbor fraction $< 0.15$ stay unmerged). We report **both** (i) an unsupervised scale selector (maximum self-dual $\mathcal{J}_{1/2}(s)$ wavepacket score for all methods) and (ii) **oracle best-on-grid ARI** for every method so no baseline can lose due to scale selection:
   - **B1 (`TwoMoons_Outliers`, $d = 2$, $n = 330$, 20 seeds):** $300$ interlocking moon points (noise $\sigma = 0.07$) + $30$ uniform gross outliers in $[-3.5, 4.5] \times [-3.0, 3.5]$ outside radius $0.6$ of moons.
   - **B2 (`RingsCore_Outliers`, $d = 2$, $n = 385$, 20 seeds):** $350$ points on outer ring ($r = 2.2, \sigma = 0.07$), middle ring ($r = 1.15, \sigma = 0.06$), and central core ($r = 0, \sigma = 0.12$) + $35$ distant uniform outliers in $[-5.0, 5.0]^2$ ($\|x\|_2 > 3.0$).
   - **B3 (`HighDim_d16_Outliers`, $d = 16$, $n = 352$, 20 seeds):** $320$ points across $4$ anisotropic clusters in $\mathbb{R}^{16}$ + $32$ gross outliers in $[6, 10]^{16}$.

---

## 3. Quantitative Pre-Registered GO / KILL Falsifiers

- **Falsifier F3.1 (1997 Old FaithfulReproduction & Isolated-Outlier Robustness — GO Criterion):**
  - On `A1_paired_1997`, `CV_MCMC_1997` must reproduce Rodríguez's reported 1997 global bandwidth `h = 14.217` within `±8%` (`[13.1, 15.4]`), verifying historical fidelity.
  - On `A1_isolated` (`[540, 680]`), `LCV_Gauss` and `CV_MCMC_1997` are predicted to suffer bandwidth inflation $> 40\%$ relative to `A1_clean`, whereas `TOI_Droplet_BHHJ` and `TOI_QM_Born4` must hold relative bandwidth drift below **`10%`** (`KILL` if `TOI_QM_Born4` bandwidth drifts $> 15\%$).
- **Falsifier F3.2 (Theorem 1 — Unweighted Condensate Falsifier + 4th-Order `TOI-QM` Gain):**
  - Unweighted `Born_Condensate_Unweighted` must show worse clean `ISE` than `LCV_Gauss` on `A2` and `A3` (confirming Theorem 1a's $f^2$ condensate bias).
  - On smooth multi-scale `A3` (clean), `TOI_QM_Born4` must achieve strictly lower mean `ISE` than positive 2nd-order `TOI_Droplet_BHHJ` and `LCV_Gauss` while maintaining exact non-negativity $\min_x \hat{f}(x) \ge 0$ (`Linear_HO4_Gauss` will exhibit $\min_x \hat{f}(x) < 0$), and under `5%` isolated outliers (`A2` and `A3` contaminated), `TOI_QM_Born4` must cut mean `ISE` by at least **`50%`** relative to `LCV_Gauss` and `CV_MCMC_1997` (`KILL` if `< 25%` reduction).
- **Falsifier F3.3 (Theorem 2 Continuum Drift Verification — GO Criterion):**
  - At $m = 32{,}000$, empirical single-step Data Dancing drift must match Theorem 2's $p(x)^{-2/d}\nabla \ln p(x)$ vector field with cosine similarity **`>= 0.985`** across $d \in \{1, 2, 4\}$ and strictly beat the unweighted $\nabla \ln p(x)$ fit (`KILL` if cosine similarity `< 0.95` or fails to beat $\nabla \ln p(x)$).
- **Falsifier F3.4 (Data Dancing vs. Horn--Gottlieb Quantum Clustering — GO Criterion):**
  - Across contaminated non-convex and high-dimensional benchmarks (`B1`, `B2`, `B3`), `TOI_Droplet_Dance` must achieve mean overall `ARI` (including outlier class `-1`) at least **`+0.12` higher** than `Horn_Gottlieb_QC` and `Gaussian_Dance_kNN` under unsupervised selection **and** at least **`+0.08` higher** even against `Horn_Gottlieb_QC`'s oracle best-on-grid scale (`KILL` if `Horn_Gottlieb_QC` oracle matches or beats `TOI_Droplet_Dance` oracle across all three benchmarks).
