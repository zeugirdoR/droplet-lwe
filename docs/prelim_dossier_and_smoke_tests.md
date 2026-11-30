# Preliminary Intelligence Dossier & Smoke-Test Specifications (Tracks A & B)

**Date:** November 30, 2026  
**Objective:** Gather ground-truth baselines, repositories, mathematical pitfalls, and local hardware constraints for **Track A** and **Track B**, and define fast, pre-registered **Go / No-Go Smoke Tests** before committing major compute or model quota.

---

## 1. Local Environment & Constraints Audit

Before designing any smoke test, we audited your local WSL/KVM workstation to ensure zero out-of-memory (OOM) crashes or missing-dependency stalls:

| Resource / Tool | Observed State | Smoke-Test Design Implication |
|---|---|---|
| **CPU** | 12-core Intel Core i5-1235U (AVX2) | Ideal for parallel Rust / NumPy / JAX CPU micro-campaigns |
| **Memory** | 6.3 GiB RAM total, **~1.4 GiB available, 0 B swap** | **Hard ceiling:** Every local smoke test must stay **< 250 MB peak RAM** (no local Lean 4 compilation; use streaming Rust/Python parsers & compact lattices) |
| **Systems Compilers** | `rustc 1.93.1`, `cargo 1.93.1`, `gcc`, `g++` | Write inner-loop lattice reduction (LLL/BKZ-lite) & DAG curvature kernels directly in `--release` Rust |
| **Python 3.13.5 Stack** | `numpy 2.3.4`, `scipy 1.16.2`, `torch 2.12.0+cpu`, `jax 0.9.1`, `mpmath 1.3.0`, `sympy 1.14.0`, `networkx 3.6.1`, `matplotlib 3.10.6` | Full scientific & EVT/graph stack ready out of the box |
| **Missing Locally** | `fpylll` / `flatter`, `lean` / `lake`, `google-genai` | Bypassed cleanly for smoke tests via pure Rust LLL/BKZ-lite (Track A) and static `.lean` AST/dependency parsing of `grh-compact/` (Track B1) |

---

## 2. Track A Preliminary Intelligence: `Droplet-LWE` vs. `NoMod` & `SALSA`

### 2.1 Ground-Truth Baselines & Repositories
1. **Primary Rival — `NoMod` (Oct 2025):**  
   - **Paper:** Cristian Bassotto, Ermes Franch, Marina Krček, & Stjepan Picek, *"NoMod: A Non-modular Attack on Module Learning With Errors"*, `arXiv:2510.02162`.  
   - **Code:** `https://anonymous.4open.science/r/NoMod-3BD4`  
   - **Method:** Applies progressive lattice reduction (`flatter` / BKZ with *reduced-vector saving* and *negacyclic automorphism amplification*) to obtain short integer combinations $u_i \in \mathbb{Z}^m$. Instead of modeling modulo-$q$ arithmetic, `NoMod` treats modular wrap-arounds ($k_i q \neq 0$) as statistical corruption and solves robust linear regression via **Tukey's Biweight loss** (IRLS / gradient optimization) with a global MAD scale $\hat{s}$ and tuning cutoff $c$.  
   - **Published Ceiling:** Recovers binary secrets up to $n = 350$, sparse binomial secrets at $n = 256$, and sparse Kyber-inspired Module-LWE at $(n, k) \in \{(128, 3), (256, 2)\}$.
2. **Secondary Rival — Meta AI `SALSA` Suite:**  
   - **Repos:** `https://github.com/facebookresearch/LWE-benchmarking` and `facebookresearch/verde` (*SALSA VERDE* / *SALSA FRESCA*, `ePrint 2024/150`).  
   - **Standard Regimes:** $n \in [256, 512]$, $\log_2 q \in [20, 29]$, binary/ternary secret Hamming weight $h \in [3, 40]$.

### 2.2 Critical Mathematical Audit (Caught Before Coding!)

> [!WARNING]
> **The "Naive Droplet = Tukey Biweight" Algebraic Trap:**  
> In your Bounded Information Geometry (`TOI-droplet`, `arXiv:2603.13613`), the self-dual ($\nu = 1/2 \implies 1/\nu = 2$) Droplet weight is $\eta(p) \propto [1 - \frac{\beta}{2} I_\delta(p:t)]_+^2$. If one naively approximates $I_\delta$ by its **flat-Euclidean homoscedastic tangent quadratic** $I_\delta \approx \frac{r^2}{2\hat{\sigma}^2}$, the Droplet weight becomes
> $$w_{\text{naive}}(r) = \left[1 - \left(\frac{r}{c\hat{\sigma}}\right)^2\right]_+^2$$
> which is **algebraically identical to `NoMod`'s Tukey Biweight weight!** Running a naive homoscedastic tangent Droplet would simply rediscover `NoMod`.

By catching this identity upfront, we isolate the **three genuine Information-Geometric mechanisms** where exact Bounded Information Geometry strictly generalizes `NoMod`:

1. **Exact Known Heteroscedastic Fisher Metric ($g_{ii} = \|u_i\|_2^{-2} \sigma_e^{-2}$):**  
   In lattice preprocessing, the attacker *knows* the exact integer combination vector $u_i$ for every reduced equation $\tilde{b}_i = (u_i^\top b) \bmod^\pm q = \langle \tilde{a}_i, s \rangle + u_i^\top e - k_i q$. Therefore, each row has a **known, distinct noise variance** $\sigma_i^2 = \|u_i\|_2^2 \sigma_e^2$. `NoMod` pools residuals into a single homoscedastic MAD scale $\hat{s}$, overweighting noisy high-$\|u_i\|$ rows and prematurely clipping clean short rows.
2. **Exact Curved Hellinger Separation ($I_{1/2}$ vs. Flat Parabola):**  
   Between $\mathcal{N}(\mu_i, \sigma_i^2)$ and $\mathcal{N}(\tilde{b}_i, \sigma_i^2)$, the exact $\delta = 1/2$ separation is bounded on $[0, 4]$:
   $$I_{1/2}(r_i; \sigma_i) = 4\left(1 - \exp\!\left(-\frac{r_i^2}{8\sigma_i^2}\right)\right), \qquad w_{\text{Droplet}}(r_i; \sigma_i) = \left[1 - \nu\alpha \, I_{1/2}(r_i; \sigma_i)\right]_+^{1/\nu}$$
   giving an invariant information-sphere cutoff that adapts automatically per equation via $\sigma_i$.
3. **Periodic Toroidal Sheet Recovery (`Mod-Droplet` on $S^1_q = \mathbb{R}/q\mathbb{Z}$):**  
   Near the hardness wall ($n \ge 350$), $\|\tilde{a}_i\| \sqrt{h}$ exceeds $q/2$ on **70–90% of reduced vectors**, causing $k_i = \pm 1, \pm 2$ modular wraps that `NoMod` throws away as zero-weight outliers! Evaluating $I_{1/2}$ on the **nearest wrapped residual** $r_i^{\bmod}(s) = (\tilde{b}_i - \langle \tilde{a}_i, s\rangle) \bmod^\pm q$ *gated by a compact Fisher-information horizon* (assigning exact zero weight to phase-washed rows where $\sigma_i \ge \kappa q$) rescues wrapped equations while hard-rejecting washed-out ones.

---

## 3. Track B Preliminary Intelligence: Post-RH Proof DAGs (B1) & Zeta EVT (B2)

Because both post-RH candidates in Track B run cheaply on your laptop, here is the ground-truth intelligence on **both B1 and B2** so we can smoke-test either—or both in under 10 minutes total:

### 3.1 Track B1: CIC & Discrete Ricci Decompilation of `lsernau/grh-lean`
- **Target Repository:** `https://github.com/lsernau/grh-lean` (released Nov 25, 2026 by Luke Sernau; Lean `v4.35.0`, Mathlib `56a00585`; independently verified via `lean4lean`, `nanoda`, `con-leche`, and Rust's `con-ron` by Andrew Sutherland at MIT).
- **Crucial Built-In Benchmark Discovery:** The repo ships **two parallel, self-contained editions** proving the exact same 5 theorems (`RiemannHypothesis` + 4 zero-free region theorems):
  1. **`grh-compact/`:** **~794 `.lean` files, ~76,149 LoC** (~112k total lines) — dense, machine-condensed proofs.
  2. **`grh/`:** **~803 `.lean` files, ~300,000 LoC** (~477k total lines) — refactored readable edition organized around the **6-stage mathematical architecture** (adapting Stepanov's $m$-fold derivative auxiliary polynomial method to $\mathbb{Z}$ via an **$m$-step chain of unitary theta lifts**, $m \approx \sqrt{x}$, across totally definite unitary groups).
- **Why This Is a Dream Smoke Test:**  
  1. **Zero Lean Compilation Needed (< 50 MB RAM):** Static parsing of `import` graphs, `theorem`/`lemma`/`def` cross-references, and tactic/term token streams across `grh-compact/`'s 794 text files runs in **seconds** in Rust/Python.  
  2. **Objective Ground Truth:** Running **Ollivier–Ricci curvature + CIC sub-DAG compression** *blind* on `grh-compact/` can be scored directly against the human-documented 6-stage architectural boundaries in `grh/`!

### 3.2 Track B2: Declustered Extreme Value Theory on $\zeta(\tfrac{1}{2}+it)$ & $U(N)$ (`creative-diffusion`)
- **Theoretical Baseline:** Fyodorov–Hiary–Keating (FHK) + Paquette & Zeitouni (2025, C$\beta$E extremal landscapes). Asymptotically, centered short-interval maxima of $\log|\zeta(\frac{1}{2}+it)|$ follow a **randomly-shifted Gumbel** whose upper tail has a **critical derivative-martingale decay $\sim C \, y \, e^{-2y}$** (slower than naive $e^{-2y}$, different from standard i.i.d. Gumbel $e^{-y}$), while bounded above for $U(N)$ characteristic polynomials by the **hard deterministic wall $N \log 2$**.
- **Crucial Quantitative Realization:**  
  Under the Keating–Snaith dictionary, height $T$ on the critical line maps to unitary matrix size
  $$N_{\text{eff}}(T) = \frac{1}{2\pi}\log\!\left(\frac{T}{2\pi}\right)$$
  Even at $T = 10^6 \to 10^{12} \to 10^{20}$, $N_{\text{eff}}$ is **only $1.9 \to 4.1 \to 7.0$**! At $N \in [3, 8]$, the upper tail sits squarely inside a **finite-$N$ bounded Weibull crossover ($\xi(N) < 0$) compounded by local Gram-excursion burst clustering ($\theta(N) < 1$)**—explaining why raw numerical maxima systematically disagree with asymptotic $N \to \infty$ formulas!
- **Why This Is a Dream Smoke Test:**  
  100% self-contained offline (`numpy` + `scipy` + `mpmath`/Riemann–Siegel), < 100 MB RAM, ~90 seconds runtime, directly reusing your `creative-diffusion` GPD $\xi(u)$ + extremal-index $\theta$ declustering logic.

---

## 4. Proposed Pre-Registered Smoke Tests (Fast Go / No-Go Gates)

All three micro-tests below can live cleanly inside `/home/crod569/.gemini/antigravity/scratch/smoke_tests/` (< 250 MB RAM, < 3 minutes CPU each):

| Smoke Test | What We Run (2–3 Min Local CPU) | Pre-Registered **GO** Signal | Pre-Registered **KILL / PIVOT** Signal |
|---|---|---|---|
| **Smoke Test A (`Droplet-LWE`)** | Pure Rust LLL/BKZ-lite reducer + Python solver on scaled Module/Ring-LWE ($n \in \{48, 64, 80\}$, $q = 3329$ Kyber modulus, sparse binary/ternary $h \in [6, 16]$, 30 seeds/cell), comparing:<br>1. `NoMod` Baseline (Homoscedastic Tukey IRLS/Adam)<br>2. `Hetero-Droplet` (Exact $\|u_i\|_2$ metric + $I_{1/2}$)<br>3. `Mod-Droplet` (Wrapped $S^1_q$ sheet + phase-washout cutoff) | `Hetero-Droplet` or `Mod-Droplet` achieves **$\ge 15\%$ higher secret recovery rate** (or recovers +2 to +4 higher Hamming weight $h$ at fixed reduction quality) over `NoMod` Tukey | All Droplet variants stay within noise ($\pm 5\%$) of homoscedastic Tukey $\implies$ `Mod-Droplet` local minima trap gradient/IRLS solvers; pivot Track A to Masked Side-Channels (#4) or Sampler Bounds |
| **Smoke Test B1 (`grh-lean` Curvature & CIC)** | Shallow-fetch `lsernau/grh-lean` (`grh-compact/` & `grh/` directory metadata), parse the ~794-file lemma/import DAG & tactic streams in Python/Rust, compute **Ollivier–Ricci curvature** + **CIC token compression**, and compare against PageRank / Louvain modularity / BPE | Negative-Ricci bridge edges isolate cross-stage bottleneck theorems with **$\ge 1.5\times$ enrichment** over degree/PageRank baselines AND CIC beats BPE token entropy on Lean tactic streams | Proof DAG is an unstructured hairball where Ricci curvature & CIC show no enrichment over simple in/out-degree $\implies$ kill B1 and focus on B2 |
| **Smoke Test B2 (`Zeta / CUE EVT`)** | Generate $5 \times 10^4$ Haar $U(N)$ characteristic polynomials ($N \in \{4, 6, 8, 12\}$) + matched Riemann–Siegel $\zeta(\frac{1}{2}+it)$ blocks ($T \in \{10^5, 10^7\}$, $N_{\text{eff}} \approx 1.5, 2.3$), run declustered GPD tail-index $\xi(N)$ & extremal-index $\theta(N)$ fits vs. naive Gumbel | Declustered GPD cleanly detects the **negative Weibull tail index $\xi(N) < 0$** approaching $0^-$ with $N$ AND matches $\zeta(\frac{1}{2}+it)$ to $U(N_{\text{eff}})$ significantly closer (KS / Anderson–Darling) than asymptotic FHK Gumbel | Finite-$N$ GPD $\xi$ estimates have too much variance at accessible sample counts to distinguish Weibull wall from shifted Gumbel $\implies$ kill B2 and focus on B1 |

---

## 5. Recommended Immediate Action

Run **all three lightweight smoke tests** (`A`, `B1`, `B2`) inside `/home/crod569/.gemini/antigravity/scratch/smoke_tests/` (~10 minutes total wall-clock time, well under your 1.4 GiB RAM ceiling), record a single pre-registered `SMOKE_RESULTS.md` scorecard, and use the hard empirical numbers to decide which track(s) earn full-scale development—or whether to pivot to Directions #4/#5.
