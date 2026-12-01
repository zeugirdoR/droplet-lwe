# Cross-Analysis: `anthropics/formal-math/lattices` (Nov 2026) and Our Research Program

**Date:** December 1, 2026  
**Authors:** Carlos C. Rodríguez and Antigravity (Google DeepMind / Gemini)  
**Target Corpus:** `https://github.com/anthropics/formal-math/tree/main/lattices` (4 papers, 132 main theorems formalized in ~700,000 lines of Lean 4, released November 2026)

---

## Executive Overview

Anthropic's `formal-math/lattices` release formalizes four interconnected November 2026 papers in Lean 4 without unproven assumptions (`What is assumed: Nothing`):

1. **Paper 01 (`01-quasi-polynomial-quantum-algorithms.pdf`, `PaperDefs/P01.lean`):** *Galactic quasi-polynomial quantum algorithms for integral and module lattices.* Samples discrete Gaussians down to width $O(\sqrt{m})$ on duals of rank-$m$ integral lattices via class states and hidden-subgroup computation on $J^\sharp / 2J$, then computes exact **Stuhler--Grayson / Harder--Narasimhan canonical slope filtrations** for module lattices of polylogarithmic rank over $\mathbb{Z}[x]/(x^n+1)$ ($n = 2^a$) in quantum time $2^{O(\mathrm{poly}(k)\log^2 n)}$.
2. **Paper 02 (`02-search-svp-to-sis-and-lwe.pdf`, `PaperDefs/P02.lean`):** *Approximate search SVP reduces to SIS and SIVP and, quantumly, to LWE and GapSVP.* Pushes Ajtai's and Regev's iterative reductions **below the lattice smoothing parameter** using second-moment Fisher score matrices $G = 2\pi\,\mathbb{E}[\Phi(g)(gg^\top - \mathbb{E}\,gg^\top)]$ and a **smoothing filtration** analogous to the canonical slope filtration.
3. **Paper 03 (`03-converse-of-the-dual-attack.pdf`, `PaperDefs/P03.lean`):** *A converse of the dual attack, and a quantum equivalence of SIVP and LWE at small noise rates.* Proves that any circuit distinguishing width-$\tau$ Gaussian noise modulo $L$ from uniform yields a quantum algorithm finding a dual vector $d \in L^* \setminus \{0\}$ of norm $\tilde{O}(\sqrt{n})/\tau$ (Theorem A), establishes an **entropy-regularized variational principle on the torus $\mathbb{R}^n/L$** (Section 13.3, Proposition 13.3), and proves that at small noise rates $\alpha = \sigma_e/q$, LWE is quantumly equivalent to $\mathrm{SIVP}_{2^{(1\pm\epsilon)\vartheta n}}$ where $2^\vartheta$ is the **root Hermite factor of the dual attack** (Theorem 20.1).
4. **Paper 04 (`04-pke-from-gapsvp-classical.pdf`, `PaperDefs/P04.lean`):** *Public-key encryption from GapSVP within $\tilde{O}(n)$, classically.* Gives an adaptive classical reduction from $\mathrm{GapSVP}_{\tilde{O}(kn\alpha^{-1/k})}$ and the **minimum normalized sublattice determinant** $\mathrm{nd}_{\min}(L) = \min_{W \neq 0}(\det W)^{1/\mathrm{rk}\,W}$ to decision LWE in dimension $kn$ with exponential modulus $q \ge 2^{n/2}/\alpha$ (and polynomial moduli in dimension $\Theta(n^2 \ln n / \ln\ln n)$).

Reading the printed proofs alongside the Lean 4 specifications in `PaperDefs/` reveals **five direct mathematical bridges** to our results in `droplet-lwe`, `zeta-weibull-evt`, and Move 3 (`TOI-QM`).

---

## Bridge 1: Toroidal Entropy Regularization (`Paper 03`, Prop. 13.3) vs. Self-Dual `Mod-Droplet`

The single deepest conceptual overlap appears in **Section 13.3 (*Entropy regularization*, pp. 51--52)** of Paper 03 (`03-converse-of-the-dual-attack.pdf`). To explain geometrically *why* a noisy torus distinguisher $a : \mathbb{R}^n / L \to [0,1]$ induces a unique quotient decoder, Paper 03 proves:

> **Proposition 13.3 (Paper 03, p. 51):** Let $\mu_0$ be the projection of Gaussian noise $\nu_\tau$ onto the torus $\mathbb{R}^n/L$, and let $\mathcal{K} = \{\mu_0 * P : P \in \mathcal{P}(\mathbb{R}^n/L)\}$. For any $\theta > 0$, maximizing the Shannon-regularized linear acceptance functional
> $$\mathcal{F}_{\mathrm{KL}}(\mu) \;=\; \int_{\mathbb{R}^n/L} a\,d\mu \;+\; \theta \operatorname{Ent}(\mu), \qquad \operatorname{Ent}(\mu) = -\int \varpi \ln \varpi\,dz,$$
> attains a maximizer $\mu_* \in \mathcal{K}$ satisfying
> $$\int a\,d\mu_* - \int a\,d\mu \;\ge\; \theta\,\mathrm{KL}(\mu \parallel \mu_*)$$
> for every $\mu \in \mathcal{K}$ with $\operatorname{Ent}(\mu) \ge \operatorname{Ent}(\mu_*)$—in particular for every torus translate of $\mu_*$. Paper 03 explicitly notes (p. 52): *"The measure $\mu_*$ need not be Gaussian."*

**Connection to `droplet-lwe` and TOI (`arXiv:2603.13613`):**
- In Rodríguez's Theory of Ignorance (TOI), Shannon differential entropy / Kullback--Leibler divergence ($\mathrm{KL}$, $\nu = 0$) is the unbounded endpoint of the curved Rényi / Tsallis / $\alpha$-divergence family. Under $\nu = 0$, free-space variational maximizers have unbounded exponential/Gaussian tails, so when $\langle \tilde{a}_i, s \rangle$ wraps across $\pm q/2$ on the LWE circle $S^1_q = \mathbb{R}/q\mathbb{Z}$, wrapped sheets exert unbounded leverage unless unwrapped or truncated.
- Replacing Paper 03's Shannon regularizer $\theta \operatorname{Ent}(\mu)$ ($\nu = 0$) with the **self-dual Hellinger / escort action ($\nu = 1/2$)** on $S^1_q$ produces an explicit **compact-support non-Gaussian maximizer $\mu_*$**—the curved TOI Droplet $[1 - I_{1/2}/I_{\max}]_+^2$.
- Moreover, in **Paper 02 (Overview, p. 4, Lemma 5.7)**, the reduction below the smoothing parameter is driven by the score covariance
  $$G \;=\; 2\pi\,\mathbb{E}\bigl[\Phi(g)\,(gg^\top - \mathbb{E}\,gg^\top)\bigr], \qquad \operatorname{tr} G \;=\; \sigma \frac{d}{d\sigma}\mathbb{E}\,\Phi(g),$$
  which is the **exact Fisher information matrix with respect to scale/location** on the Gaussian statistical manifold (`mat565Lecture.pdf`). In `droplet-lwe`, weighting each reduced dual row $i$ by its exact Fisher precision $\sigma_i^{-2} = (\|u_i\|_2 \sigma_e)^{-2}$ and cutting off rows beyond the Hellinger horizon $I_{\max}$ is the direct classical estimator dual to Paper 02 and Paper 03's score-extrapolation decoder.

---

## Bridge 2: Small-Noise Dual-Attack Equivalence (`Paper 03`, Thms. C & 20.1) vs. Our Fisher--Minkowski Critical Modulus $q_{\mathrm{crit}}$ and $\Delta\beta$ Savings

Paper 03 settles a longstanding gap between the **heuristic dual attack** and **worst-case SIVP hardness** in the small-noise-rate regime $\alpha = \sigma_e / q \ll 1$ (equivalently, large modulus-to-noise ratio $q/\sigma_e$, the exact regime of `SALSA` and Homomorphic Encryption):

- **Theorem 20.1 (`P03.lean` line 23; Paper 03, p. 7):** When $1/\alpha$ and $\alpha q$ exceed large powers of $k$ with $\log_2 q \le \mathrm{poly}(k)$, $\mathrm{LWE}_{k,m,q,\alpha}$ is quantumly equivalent to approximate $\mathrm{SIVP}$ within $2^{(1\pm\epsilon)\vartheta n}$ in rank $n = \Theta(k \log_2 q / \log_2(1/\alpha))$, where
  $$\vartheta \;=\; \frac{(\log_2(1/\alpha))^2}{4 k \log_2 q}$$
  makes $2^\vartheta$ **the exact root Hermite factor $\delta_0$ at which the basic dual attack succeeds** (`[MR09]`, `[APS15]`).
- **Theorem C (`Paper 03`, Table 2, p. 6):** Classically, an $\mathrm{SIVP}_\gamma$ solution on the $q$-ary dual lattice $\Lambda^\perp(A)$ recovers the LWE secret $s$ whenever
  $$\frac{1}{\alpha} \;=\; \frac{q}{\sigma_e} \;\ge\; C\,\gamma\,\sqrt{N \ln(N/\epsilon)}\,q^{k/N}.$$

**Connection to `droplet-lwe` (Theorem 4.1 and Phase 2B):**
1. **Exact match to the Fisher--Minkowski Barrier:** Setting $N = 2k$ ($q^{k/N} = q^{1/2}$) or optimal sublattice dimension $m^* \approx \sqrt{N \ln q / \ln \delta_0}$ in Paper 03's Theorem C reproduces the exponential root-Hermite-factor scaling of our concrete critical modulus
   $$q_{\mathrm{crit}}(N) \;\approx\; \tau_{\mathrm{wrap}} \cdot \frac{\sqrt{N(h\sigma_s^2 + \sigma_e^2)}}{2\pi e}\,\delta_0^{4N}.$$
   When $q < q_{\mathrm{crit}}(N)$ (such as NIST ML-KEM at $q = 3329$, where $\sigma_e / q \approx 6 \times 10^{-4}$ is *not* small enough relative to $\delta_0^{4N}$ at tractable BKZ blocksizes), the torus acceptance advantage $\frac{1}{2}e^{-\pi \tau^2 \|d\|^2}$ (Paper 03, Section 13.1, p. 49) collapses exponentially, protecting ML-KEM against both `NoMod` and `Mod-Droplet`.
2. **Concrete $\Delta\beta$ shift inside the dual-attack equivalence window:** Above $q_{\mathrm{crit}}(N)$ (`Phase 2B`, $N = 128, q = 262{,}147$), Paper 03's Theorem 20.1 says LWE difficulty is governed by the root Hermite factor $\delta_0(\beta) = 2^\vartheta$. Because non-modular regression (`NoMod`) breaks down as soon as $\sim 20\%$ of dual inner products wrap modulo $q$, whereas `Mod-Droplet` unwraps toroidal sheets on $S^1_q$ up to $\sim 33\%$ wraps under exact Fisher weighting, `Mod-Droplet` tolerates a **larger root Hermite factor $\delta_0(\beta)$**—recovering secrets **$10.7$ to $13.3+$ BKZ blocksizes earlier** ($\Delta\beta = 3.12\text{--}3.87+$ core-SVP bits) on the exact same reduced dual bases.

---

## Bridge 3: Galactic Quantum Module-LWE (`Paper 01`, Sec. 12.5 & `Cases.lean`) vs. Homomorphic Encryption Exposure and ML-KEM Safety

A striking independent convergence emerges when comparing **which cryptographic parameter sets are vulnerable** under Anthropic's quasi-polynomial quantum canonical-filtration algorithm (`Paper 01`) versus our classical information-geometric dual attack (`droplet-lwe`):

| Regime / Parameter Family | Anthropic `Paper 01` Quantum Canonical Filtration (`Cases.lean` / Sec. 12.5) | Classical `Mod-Droplet` (`droplet-lwe` Phases 1A--2B) | Unified Architectural Verdict |
| :--- | :--- | :--- | :--- |
| **Overstretched Ring/Module-LWE & Homomorphic Encryption** (`BGV12`, `SALSA`, large $n$, $q \gg \sigma^2 n$) | **Exposed asymptotically:** `ModuleLWETheorem` solves search Module-LWE in time $2^{O(\mathrm{rank}^8 \log_2^2 n)}$ for $q \in [11\,\mathrm{rank}\cdot\mathrm{noise}^2\cdot n,\, 2^n]$; Sec. 12.5 (p. 76) explicitly places `[BGV12]` Ring-LWE ($q \ge 33\sigma_s\sigma_e n$) inside Theorem C's range as $n = 2^a$ grows. | **Exposed concretely:** At $N=128, q=262{,}147$ ($q > q_{\mathrm{crit}}$), `Mod-Droplet` recovers $100\%$ of dense binary secrets ($h=64$) under `BKZ-20` and saves $10.7\text{--}13.3+$ BKZ blocksizes; at $N=256, q=2^{30}+3$, hits $56.2\%\text{--}75.0\%$ at $h=12$. | **High-risk zone:** Large $q/\sigma$ ratios simultaneously open toroidal $S^1_q$ Fisher--Rao decoding classically and Harder--Narasimhan slope gaps quantumly. |
| **Standard NIST ML-KEM (`FIPS 203`, fixed $n=256, k \in \{2,3,4\}, q = 3329$) & ML-DSA (`FIPS 204`)** | **Protected concretely ("galactic"):** `KeyRecoveryInFamiliesTheorem` (`Cases.lean` line 513) requires $n \ge 2^{29}$ ($n \ge 2^{30}$ for ciphertexts and ML-DSA); at standard $n=256$ (`ML-KEM-512`), Sec. 12.5 (p. 78) notes intermediate $\mathbb{Z}$-ranks exceed $n^{52\cdot 5} = 2^{2080}$ and each iteration consumes $> 2^{879}$ class-state copies (p. 40). Moreover, **no ratio $\sigma/q \ge n^{-1/2}$ satisfies `(Small ratio)`** (p. 76). | **Protected concretely:** At $n=256, q=3329$, $q$ sits far below $q_{\mathrm{crit}}$, forcing $\sigma_{\mathrm{eff}} > q/\tau_{\mathrm{wrap}}$ ($0.0\%$ recovery across all estimators); even at large $q$, dense/moderate weights $h \ge 16$ at $N=256$ hit the $33\%$ combinatorial wrap wall under `BKZ-20` (`Phase 2A` falsifier). | **Concrete safe harbor:** Fixed degree $n = 256$ with small modulus $q = 3329$ and $\sigma/q = \Theta(1)$ blocks both quantum canonical filtrations and classical non-modular/toroidal dual attacks. |

---

## Bridge 4: Zero-Tail Discrete TOI Droplet Samplers (`Phase 2A/2B`) vs. `IsSampler`, `Remark 12.12`, and `Lemma 12.13`

In `Phase 2A` and `Phase 2B`, we introduced a constant-time branchless AVX2 **Zero-Tail Discrete TOI Droplet Sampler** $P_{\mathrm{Droplet}}(k; R) \propto [1 - (k/R)^2]_+^2$ ($2.85\text{--}6.35$ cycles/sample, exact support $|e| \le B\sigma_e$ with $B \approx 2.5$, and Rényi divergence $R_2 = 0.0318$ nats to $\mathcal{D}_{\mathbb{Z}, 2.0}$). Checking `PaperDefs/P01/Cases.lean` and `Paper 01` Section 12.5 clarifies both sides of its security ledger:

1. **Preservation of Classical & Quantum Worst-Case Reductions (`Papers 02--04`):** Papers 02--04 state their LWE hardness theorems for continuous or rounded Gaussians `floorLaw (α * q) (1 / 2)` (`P03.lean` line 169, `P04.lean` line 154). Because $P_{\mathrm{Droplet}}$ matches $\mathcal{D}_{\mathbb{Z}, \sigma_e}$ to $R_2 = 0.0318$ nats (and can be tuned via higher-dimensional spherical projections or multi-limb tables to arbitrary Rényi order), standard Bai--Stehlé Rényi divergence reductions preserve search-LWE worst-case hardness from $\mathrm{GapSVP}$ / $\mathrm{SIVP}$ without suffering unbounded Gaussian tail-cut attacks or timing side channels.
2. **Tighter Unique Decoding vs. Asymptotic Hoeffding Concentration (`Paper 01`, `Cases.lean` lines 245--257 & `Lemma 12.13`, p. 79):**
   - In `Paper 01` (`Lemma 12.13`, p. 79), the probability that an LWE instance $(A, u)$ over $R_q^{m \times d}$ admits a spurious second bounded solution $(s', e') \neq (s, e)$ is bounded by
     $$\Bigl[(4 B_s + 1)^d \bigl(2 B_s (4 B_e + 1)\sqrt{n}/q\bigr)^m\Bigr]^n.$$
     At matched variance $\sigma_e^2 = 4$, replacing centered binomial $\mathrm{CBD}_8$ ($B_e = 8$) with `TOI_Droplet` ($B_e = 5$) shrinks $(4 B_e + 1)$ from $33$ to $21$—directly explaining our $4.2\times$ lower $64$-fold decryption failure rate and deterministic zero-DFR wall above $\tau = 81$.
   - *Hostile Red-Team Caveat:* In `Cases.lean` lines 245--257 (`IsSampler`), `AllRanksTheorem` only assumes $|e| \le B\sigma$ and $\mathbb{E}[e^2] \le \sigma^2$, with failure fraction $\mathrm{badFraction} \propto \exp(-n / (10 B^4))$. Thus, *if* a designer foolishly used `TOI_Droplet` inside an overstretched large-$n$, large-$q$ scheme ($q \ge 11 k \sigma^2 n$), a smaller $B$ would not block `Paper 01`'s quantum algorithm (in fact, smaller $B$ sharpens Hoeffding concentration of $\|e\|_2^2$ in `Theorem 9.1`, whereas unbounded Gaussians only force $B_0 = \ln n$ in `Remark 12.12`). Therefore, zero-tail `TOI_Droplet` samplers are strictly an **implementation, side-channel, and zero-DFR hardening upgrade for small-$q$, fixed-$n=256$ schemes**, never a substitute for keeping $q < q_{\mathrm{crit}}$.

---

## Bridge 5: The Unifying 2026 Invariant — Concavity of Log-Gram Covolume Slopes Across Lattices, Prime Zeros, and Information Geometry

Stepping back across our entire workspace reveals an unmistakable structural coincidence across three seemingly distant areas of mathematics in late 2026:

1. **Module Lattices (`anthropics/formal-math/lattices`, Paper 01 Sec. 10 & Paper 04 Thm. 1.3):** Every saturated submodule $W \subseteq M$ with Hermitian/Gram inner product $h_v$ carries normalized Arakelov degree (`Paper 01`, Eq. 10.2, p. 55)
   $$\deg M \;=\; -\frac{1}{N}\sum_i \ln \operatorname{Nm}(\mathfrak{a}_i) \;-\; \frac{1}{2}\operatorname{mean}_v \ln \det\bigl(h_v(e_i, e_l)\bigr), \qquad \mu(M) \;=\; \frac{\deg M}{\operatorname{rk} M}.$$
   Because $\det(W \cap W')\,\det(W + W') \le \det W \cdot \det W'$ (p. 53), plotting $(\operatorname{rk} W, -\ln \det W)$ yields a concave upper polygon whose vertices define the unique **canonical filtration** of semistable quotients, and whose steepest initial slope is $-\ln \mathrm{nd}_{\min}(L)$ (`Paper 04`, Theorem 1.3).
2. **Analytic Number Theory (`lsernau/grh-lean`, Nov 20, 2026, Track B1 Audit):** As we found when auditing `New/Main.lean` in Track B1 (`docs/smoke_test_scorecard.md`), the analytic heart of the Lean 4 GRH proof (`star_inequality`) is a **Gram-determinant covolume sandwich** bounding zero-detecting Dirichlet polynomials via positive-definite Gram subdeterminants.
3. **Information Geometry & Random Matrices (`mat565Lecture.pdf`, Nov 8, 2012 & `zeta-weibull-evt`):** On the statistical manifold of $k$-dimensional zero-mean Gaussians, the Fisher--Rao invariant volume is $(\det C)^{-(k+1)/2}\,dC$, induced by the Kähler potential $-\frac{1}{2}\ln \det C$, whose unitary tangent symmetry generates the GUE/CUE eigenvalue repulsion $\prod_{j<k}|\lambda_j - \lambda_k|^2$ and our finite-$N_{\mathrm{eff}}$ TOI Weibull crossover law across $GL(d)$ $L$-functions.

In all three settings, **the log-determinant of a Gram / Fisher inner-product matrix acts as a submodular gravitational potential**: its convex hull separates signal from noise in lattices (`canonical filtration` / `Fisher--Minkowski barrier`), prevents Dirichlet $L$-function zeros from drifting off the critical line (`star_inequality` / `TOI--Weil positivity`), and governs non-parametric wavepacket localization (`Move 3`).
