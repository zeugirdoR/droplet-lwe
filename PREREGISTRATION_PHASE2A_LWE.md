# Pre-Registration Protocol: Phase 2A — Lattice-Guided Sparse Toroidal Seeding on `SALSA-256` & Zero-Tail Defensive Droplet Lattice Samplers

**Locked Timestamp:** 2026-11-30T19:08:00-05:00  
**Status:** FROZEN PRIOR TO DATA GENERATION  
**Target Repository:** [`github.com/zeugirdoR/droplet-lwe`](https://github.com/zeugirdoR/droplet-lwe)

---

## 1. Scientific Motivation & Mechanistic Diagnosis

In Phase 1A-III ([`docs/phase1a_scaleup_scorecard.md`](docs/phase1a_scaleup_scorecard.md)), `Mod_Droplet_1024` recovered `100.0%` of full uniform dense binary secrets at $N = 128$, and `75.0%` vs. `8.3%` at $N = 256, h = 12$, but fell to `8.3%` at $h = 14$ and `0.0%` at $h \ge 16$ (`33%–39%` wraps). Auditing [`run_phase1a_dense1024.py`](run_phase1a_dense1024.py) isolated three initialization bottlenecks unrelated to the information metric:
1. **Mismatched Prior Mean:** `prior_mean` was hardcoded to `0.5` ($128$ active bits) even when $h \in \{12, 16, 20\}$ ($h/N \in [0.047, 0.078]$), inflating initial $\|X s\|_2$ by $\sim 3\times$ and wrapping $>80\%$ of equations on step 0.
2. **Non-Modular Burn-In Destruction:** Running 8 non-modular steps (`y - X s` without modulo-$q$ unwrapping) destroyed discrete toroidal guesses whenever wrap fraction exceeded $30\%$.
3. **Dense Isotropic Noise on Sparse Coordinates:** Adding dense $N=256$ Gaussian perturbations placed $>90\%$ of perturbation energy onto inactive zero coordinates.

Phase 2A tests both the **offensive** resolution of this sparse-`SALSA` barrier and the **defensive** dual construction of a side-channel-resistant, native zero-tail TOI Droplet lattice noise sampler.

---

## 2. Frozen Experimental Design

### Part 1: Offensive `SALSA-256` Sparse Sheet-Seeding Campaign (`seed = 8000000+`)
- **Regime:** $N = 256$, `SALSA` modulus $q = 2^{30} + 3 = 1{,}073{,}741{,}827$, `flatter` + 80-bit `BKZ-20` across $\omega \in \{16, 32\}$ (`4` independent reduced public keys $\times\ 4$ independent secret/error draws $= 16$ instances per cell) across $h \in \{12, 16, 20, 24\}$ (`128` instances total across Binary+Gaussian $\sigma_e=2.0$ and Exact Ternary $s,e \in \{-1,0,1\}^{256}$).
- **Competing Estimators (Strict Hostile Red-Team Parity):**
  1. `NoMod_Tukey_Uninformed_1024`: Phase 1A-III baseline.
  2. `NoMod_Tukey_Guided_1024` (**Hostile Control**): Receives the exact true prior mean $p_0 = h/N$ (or $0$), a clean anchor fitted on the shortest-$35\%$ $\|\tilde{a}_i\|_2$ rows, `1,024` Boltzmann-weighted sparse correlation support seeds, soft-IHT top-$K_t$ coordinate attenuation ($K_t : 4h \to 1.4h$), and 1-opt coordinate-flip $\mathbb{Z}_q$ verification on the top 4 polished basins.
  3. `Mod_Droplet_Guided_1024`: Identical $p_0$, shortest-row anchor, `1,024` sparse correlation seeds, soft-IHT schedule, and 1-opt verification, but evolving on the curved $I_{1/2}$ Hellinger sphere with row-heteroscedastic Fisher precision $\sigma_i^{-2}$ and toroidal $S^1_q$ nearest-sheet unwrapping from step 0.

### Part 2: Defensive Zero-Tail Self-Dual Discrete TOI Droplet Sampler (`seed = 8500000+`)
- **Construction:** Define the self-dual ($\nu = 1/2$) Discrete TOI Droplet distribution on $\mathbb{Z}$:
  $$P_{\text{Droplet}}(k; R) = \frac{[1 - (k/R)^2]_+^2}{\sum_{|m| < R} [1 - (m/R)^2]_+^2}, \qquad |k| < R,$$
  with $R \approx 5.3885$ calibrated so $\operatorname{Var}(e) = \sigma_e^2 = 4.0000$ matches the standard discrete Gaussian $\mathcal{D}_{\mathbb{Z}, \sigma_e=2.0}$, while enforcing **exact deterministic support $|e_j| \le 5$** (eliminating infinite-tail rejection loops and tail-cut leaks).
- **Information-Divergence & Security Equivalence Audit:** Compute exact $D_{\text{KL}}(P_{\text{Droplet}} \,\|\, \mathcal{D}_{\mathbb{Z}, 2.0})$, $I_{1/2}$, and Rényi divergence $R_2$, and evaluate concrete recovery rates at $N = 128, q = 262{,}147$ (`8` lattices $\times\ 2$ draws $= 16$ instances/cell across $h \in \{44, 56, 64, 72\}$, `128` instances total) comparing Gaussian-error LWE against matched-variance Droplet-error LWE.

---

## 3. Pre-Registered GO / KILL Criteria

- **GO 2A-1 (Offensive `SALSA-256` Barrier Push):** At $N = 256, h = 16$ ($\sim 33\%$ wraps, where Phase 1A-III scored `0.0%`), `Mod_Droplet_Guided_1024` achieves **$\ge 50\%$ exact secret recovery** AND outperforms the hostile-matched `NoMod_Tukey_Guided_1024` by **$\ge +25\text{ pp}$**.
- **GO 2A-2 (Defensive Zero-Tail Sampler Equivalence):** At matched variance $\sigma_e^2 = 4.0$, the zero-tail Discrete TOI Droplet (`|e_j| <= 5`) satisfies $D_{\text{KL}}(P_{\text{Droplet}} \,\|\, \mathcal{D}_{\mathbb{Z}, 2.0}) < 0.03$ nats AND does **not** degrade concrete LWE security against either `NoMod` or `Mod-Droplet` by more than $12.5\text{ pp}$ across $h \in \{44, 56, 64, 72\}$.
- **KILL:** If `Mod_Droplet_Guided_1024` remains $\le 10\%$ at $N=256, h=16$, or fails to beat `NoMod_Tukey_Guided_1024`, report the negative result without modifying parameters.
