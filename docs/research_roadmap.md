# 6-Month Frontier Research Roadmap: Information Geometry × Cryptography & Post-RH Number Theory

**Prepared for:** Prof. Carlos C. Rodríguez ([omega0.xyz/omega8008](https://omega0.xyz/omega8008/) · [github.com/zeugirdoR](https://github.com/zeugirdoR))  
**Date:** November 29, 2026  
**Objective:** Maximize the probability of high-impact, falsifiable breakthroughs over a 6-month window of free access to Google's frontier models paired with your Rust/JAX/PyTorch + GH200 computational workflow.

---

## 1. Your Unfair Comparative Advantage

Across three decades on `omega0.xyz/omega8008` and your 2026 repository suite on `github.com/zeugirdoR`, you have assembled a rare mathematical and engineering stack that almost **no traditional cryptographer or analytic number theorist possesses**:

1. **Bounded Information Geometry & The Droplet (`TOI-droplet`, `ig_tracker`, `arXiv:2603.13613`):**  
   Variationally derived, sufficient-transformation-invariant compact-support measures
   $$\eta(p) = \left[\pi_0^\nu - \beta \nu I_\delta(p:t)\right]_+^{1/\nu}$$
   with self-dual $\delta = 1/2, \nu = 1/2$, assigning **exact zero weight** outside an invariant information ball without ad-hoc Mahalanobis or Huber/Tukey heuristics.
2. **Quantized Scalar Curvature & Geometric Flows on Discrete Spaces (`arXiv:2603.10054`, `cic_tokenizer`, `ricci-flow-tokenization`):**  
   Exact volume-averaged Fisher–Rao scalar curvature ($\langle R \rangle = k/2$ via Beta-function cancellation on tree/complete bitnets, with explicit loop counterexamples), Cauchy–Binet volume approximations, and continuous-to-discrete PDE tokenization built in **Rust (`PyO3`/`maturin`)** and **JAX**.
3. **Declustered Extreme Value Theory on Non-Stationary Landscapes (`creative-diffusion`):**  
   Threshold-scanned Generalized Pareto Distribution (GPD) tail-index ($\xi$) atlases, extremal-index declustering to eliminate burst-recounting artifacts, and clean separation of bounded Weibull walls ($\xi < 0$) from Gumbel ($\xi = 0$) and Fréchet ($\xi > 0$) regimes.
4. **Singular Learning Theory & Boundary Crossover Auditing (`SLT`, `wall-tail-selection`):**  
   Watanabe's RLCT ($\lambda$) estimation with finite-scale singular-expansion corrections on compact Droplet supports, backed by strict **pre-registration of predictions and falsifiers** before GPU execution.
5. **Clifford & Projective Geometric Algebras (`arXiv:physics/9808010`, `droplet-diffusion`, `qm9-sota`):**  
   Deep fluency from Clifford-valued probabilities (*Unreal Probabilities*) to $E(3)$-equivariant $G(3,0,1)$ motor transformers.

> [!IMPORTANT]
> **Critical Landscape Reality Check (November 20–25, 2026):**  
> Nine days ago (Nov 20, 2026), Levent Alpöge (with an unreleased research version of Claude) released a formal **Lean 4** proof of the classical **Riemann Hypothesis (RH)** and **Generalized Riemann Hypothesis (GRH) for Dirichlet $L$-functions** (~17M lines across 175k+ files), certified Nov 21 by the Lean FRO and Mathlib Initiative via `con-leche` and Rust's `con-ron`, and condensed Nov 25 by Luke Sernau to ~76k–300k lines.  
> **Strategic consequence:** Spending 6 months trying to prove classical RH is obsolete—while **three massive, uncrowded first-mover frontiers** just opened up overnight: (1) *compressing and decompiling unreadable machine-generated Lean 4 proof DAGs*, (2) *resolving extreme-value/pair-correlation & higher-degree automorphic $L$-function landscapes untouched by Dirichlet GRH*, and (3) *attacking/hardening NIST Post-Quantum Cryptography (PQC) where GRH gives zero shortcut*.

```mermaid
flowchart LR
    subgraph Core["Your Existing 2026 Mathematical & Code Engines"]
        E1["Bounded Info Geometry / Droplet (ig_tracker, TOI-droplet)"]
        E2["Ricci Quantization & CIC Flow (arXiv:2603.10054, cic_tokenizer)"]
        E3["Declustered EVT Tail Atlas (creative-diffusion)"]
        E4["Singular Learning & RLCT (SLT, wall-tail-selection)"]
    end

    subgraph Compute["6-Month Execution Multiplier"]
        G1["Frontier Google Models (AlphaEvolve Search, Long-Context Proof Mining)"]
        G2["Rust/PyO3 + JAX/PyTorch on GH200 (DeltaAI / Vista)"]
    end

    subgraph Targets["Top 5 High-Probability Research Targets"]
        T1["#1 Droplet-LWE Cryptanalysis & Compact Lattice Samplers"]
        T2["#2 CIC / Ricci Decompilation of Lean 4 RH/GRH Proof DAGs"]
        T3["#3 Declustered EVT & FHK Freezing on Zeta and GL(2) L-Functions"]
        T4["#4 RLCT & Droplet Side-Channel Certificates for Masked PQC"]
        T5["#5 Curvature-Guided APN S-Boxes & Post-RH Extremal Weights"]
    end

    E1 --> T1
    E1 --> T4
    E2 --> T2
    E2 --> T5
    E3 --> T3
    E4 --> T4
    E4 --> T1
    G1 --> Targets
    G2 --> Targets
```

---

## 2. Top 5 Computer- & Model-Intensive Directions (Ranked by Likelihood of 6-Month Success)

### #1. Bounded Information Geometry ("The Droplet") for Post-Quantum Lattice Cryptography: Dual `NoMod` Attack & Side-Channel-Free Sampler Design
**Domain:** Post-Quantum Cryptography (NIST FIPS 203 ML-KEM / FIPS 206 Falcon / FHE)  
**Direct Reuse:** `ig_tracker` (`arXiv:2603.13613`), `TOI-droplet`  
**6-Month Success Probability:** **Very High (Win–Win Falsifiability)**

#### Why Your Exact Math Unlocks This
Modern lattice cryptography sits squarely on two distributional bottlenecks that mirror your 2026 papers:
1. **Offensive / Concrete Security (`Droplet-LWE` vs. `SALSA` & `NoMod`):**  
   In Module-LWE ($b = As + e \bmod q$), Meta's Transformer attacks (`SALSA`, `PICANTE`, `VERDE`) were recently matched or beaten by **`NoMod`**, which applies lattice reduction preprocessing (BKZ/`flatter`) and treats modular wrap-arounds ($e + kq$ jumps) as statistical outliers using ad-hoc **Tukey's biweight loss**. Your **Bounded Information Geometry / Droplet Field Action** (`arXiv:2603.13613`) is the exact invariant, non-parametric generalization of hard-redescending outlier rejection: $(1 - \nu\alpha I_\delta \ge 0)$ assigns **exact zero weight** to wrapped modular branches ($k \neq 0$) without arbitrary scale tuning, and extends naturally to a *periodic/multi-branch Droplet comb* on $\mathbb{Z}_q$.
2. **Defensive / Sampler Construction (`Droplet Lattice Noise` vs. `Falcon` Tail-Cut Gaussians):**  
   Lattice trapdoor signatures (`Falcon`) require discrete Gaussians with infinite tails, forcing ad-hoc tail-cutting justified via **Rényi divergence** bounds and delicate floating-point `ffSampling` trees that repeatedly leak secret keys through power/timing side-channels (*Shift Snare*, floating-point center leaks). Your **Droplet measure** possesses **native, variationally derived compact support** under $\delta$-divergences (structurally dual to Rényi divergence), offering an integer-friendly, exact zero-tail alternative without post-hoc truncation.

#### How Frontier Google Models + Compute Drive It
- **Google Frontier Models:** Run an **AlphaEvolve-style evolutionary loop** where Gemini mutates lattice-preprocessing reduction schedules + multi-branch Droplet field actions, and assists with analytic Rényi-vs-$I_\delta$ smoothing-parameter proofs.
- **GH200 + Rust/JAX:** Massive parallel GPU campaigns across LWE dimension $n \in [256, 1024]$, modulus $q$, and secret sparsity (binary/ternary FHE regimes).

#### Pre-Registered Falsifier & Deliverable
- **Falsifier:** Pre-register `Droplet-LWE` recovery rates and sample complexity against `NoMod` (Tukey biweight) and `SALSA VERDE` across a grid of $(n, q, \text{hamming\_weight})$.
- **Why you win either way:** Either `Droplet-LWE` breaks new concrete sparse-LWE parameter regimes, **or** tracking the Droplet Information Volume $V(I_\delta)$ and RLCT establishes a **sharp information-geometric security barrier** explaining the exact phase transition where ML lattice attacks fail.

---

### #2. Information-Geometric & CIC "Proof Decompilation" of the Nov 2026 Lean 4 RH/GRH Library
**Domain:** AI for Formal Mathematics × Post-RH Analytic Number Theory × Information Geometry  
**Direct Reuse:** `cic_tokenizer` (Rust/PyO3), `ricci-flow-tokenization` (JAX), `arXiv:2603.10054`  
**6-Month Success Probability:** **Very High (Maximum Timeliness & Frontier-Model Synergy)**

#### Why Your Exact Math Unlocks This
The Alpöge (17M-line) and Sernau (~76k–300k-line) **Lean 4** formalizations of RH and Dirichlet GRH are verified in Lean's *Calculus of Inductive Constructions*—yet lack a human-readable conceptual map. A formal library is a massive directed acyclic graph (DAG) of type-theoretic terms and tactic transitions, and the independent verifier `con-ron` is already written in **Rust**.
- In discrete differential geometry (Ollivier–Ricci / Forman–Ricci and your Fisher–Rao random-walk transition manifolds), **strongly negative curvature edges** pinpoint *conceptual bridges* linking distant mathematical islands (e.g., where Stepanov's auxiliary-polynomial method couples into the tower of theta lifts), while **positive curvature cliques** correspond to routine algebraic glue.
- Your **CIC continuous-to-discrete tokenizer (`cic_tokenizer`)** and **curvature-regularized Ricci flow (`ricci-flow-tokenization`)** are literally engines for discovering minimal-entropy, curvature-guided macro-vocabularies ("derived human-scale lemmas") that compress raw symbolic streams better than greedy BPE.

#### How Frontier Google Models + Compute Drive It
- **Rust (`PyO3`) + JAX:** Parse Lean 4 `.olean` / `con-ron` proof-export DAGs in Rust, compute local Markov transition matrices, Fisher–Rao / Ollivier–Ricci scalar curvatures, and CIC description-length reductions on GPU.
- **Google Frontier Models (Highest Token Leverage):** Feed the extracted negative-curvature bottleneck subgraphs (100k–1M token windows) into Google's deepest reasoning models to auto-synthesize **human-readable LaTeX lemma hierarchies**, test automated proof-shortening refactors verified live by the Lean 4 kernel, and probe exactly *which* step fails if Dirichlet characters $\chi$ are replaced by $GL(2)$ modular-form coefficients (where GRH remains open!).

#### Pre-Registered Falsifier & Deliverable
- **Falsifier:** Validate on 3 human-curated Lean 4 repositories (*PrimeNumberTheoremAnd*, *PFR*, *FLT* modules) first: pre-register that negative-Ricci + CIC macro boundaries recover the human-authored Blueprint theorem boundaries with significantly higher F1 and better DAG compression than graph modularity, PageRank, or BPE tree compression.

---

### #3. Declustered Extreme Value Theory & Freezing Transitions of $\zeta(\tfrac{1}{2}+it)$ and $GL(2)$ $L$-Functions
**Domain:** Computational Analytic Number Theory & Random Matrix Theory (Post-RH Frontier)  
**Direct Reuse:** `creative-diffusion` (GPD $\xi$ scans, extremal-index declustering, Weibull-to-Gumbel walls)  
**6-Month Success Probability:** **High (Direct Plug-In of Your `creative-diffusion` Methodology)**

#### Why Your Exact Math Unlocks This
Even with classical RH and Dirichlet GRH formalized, the **fine extreme-value landscape on the critical line** remains one of the deepest open tensions between physics and computation:
- **The Fyodorov–Hiary–Keating (FHK) Conjecture** models $\log|\zeta(\frac{1}{2}+it)|$ as a log-correlated field undergoing a **Gaussian Multiplicative Chaos (GMC) freezing transition**, predicting maxima on $O(1)$ intervals follow
  $$\max_{t \in [T, T+2\pi]} \log\left|\zeta\!\left(\tfrac{1}{2}+it\right)\right| = \log\log T - \frac{3}{4}\log\log\log T + \mathcal{M}_T$$
  with a specific Gumbel-like tail modified by local clustering.
- **The Computational Paradox (2024–2026):** Raw numerical searches even at astronomical heights ($T \sim 10^{30}+$) systematically lag asymptotic FHK/GUE predictions because $\log\log T$ grows glacially and high values occur in **tightly correlated local bursts**.
- **Your Breakthrough Connection (`creative-diffusion`):** You just demonstrated in neural training dynamics that naive step-level maxima create severe **burst-recounting artifacts** and finite-scale **bounded Weibull walls ($\xi < 0$)** that distort tail exponents unless treated with threshold-scanned GPD fits, extremal-index $\theta \in (0,1]$ declustering, and finite-scale crossover modeling! Nobody has systematically applied a pre-registered **extremal-index declustered GPD + finite-$\log\log T$ Weibull-to-Gumbel crossover atlas** across $\zeta(\frac{1}{2}+it)$, Dirichlet $L(s,\chi)$, and **elliptic-curve / Maass $GL(2)$ $L$-functions** (where GRH itself is still open!).

#### How Frontier Google Models + Compute Drive It
- **Google Frontier Models:** Co-author and formally test high-precision **Rust + CUDA/JAX Odlyzko–Schönhage** multi-evaluation kernels on GH200, and run symbolic/evolutionary regression (FunSearch-style) for finite-$\log\log T$ subleading shape corrections $\xi(\log\log T)$ and extremal-index scaling $\theta(\log\log T)$.
- **GH200 Compute:** Multi-height, multi-family $L$-function sampling across $10^7$–$10^9$ short/mesoscopic intervals at staggered heights $T$, matched against exact $U(N)$ Haar-random characteristic polynomial ensembles of matching conductor $N \approx \frac{1}{2\pi}\log(T/2\pi)$.

> [!TIP]
> Pairing $\zeta(\frac{1}{2}+it)$ at height $T$ directly against exact $U(N)$ random matrices at $N = \lfloor \frac{1}{2\pi}\log(T/2\pi) \rfloor$ under your **identical `creative-diffusion` declustering pipeline** cleanly separates *arithmetic prime-tree deviations* (finite Euler product Weibull walls) from *pure finite-$N$ log-correlated RMT crossover effects*.

---

### #4. Singular Learning Theory (RLCT) & Droplet Leakage Certificates for Masked PQC Hardware
**Domain:** Cryptographic Engineering & Physical Side-Channel Security (ML-KEM / ML-DSA)  
**Direct Reuse:** `SLT` (RLCT $\lambda$ + singular expansion), `arXiv:2603.10054` (loop vs. tree bitnets), `qm9-sota` / `TOI-droplet` ($I_\delta$ certificates)  
**6-Month Success Probability:** **High (Immediate Real-World NIST PQC Demand)**

#### Why Your Exact Math Unlocks This
As governments and cloud providers deploy NIST PQC standards (**ML-KEM / Kyber** and **ML-DSA / Dilithium**), physical security hinges on **higher-order Boolean and arithmetic masking**, splitting a secret coefficient $s$ into $d$ random shares ($s = s_1 \oplus \dots \oplus s_d$).
- **Geometric Singularity:** Conditioning on $s$ induces parity/XOR constraints across noisy power or electromagnetic (EM) trace distributions—precisely a **loop-structured bitnet / singular statistical mixture** where the Fisher information matrix degenerates at low SNR (connecting `SLT` directly to the loop-bitnet regime of `arXiv:2603.10054`!).
- **Failure of Standard DL-SCA:** Profiled Deep-Learning Side-Channel Analysis optimizes unbounded KL divergence (Perceived Information), which breaks down catastrophically under trace desynchronization, EM spikes, and cross-device template shift (*Wrong Priors* in hardware!).
- **Your Solution:** Replace unbounded cross-entropy with **Droplet Bounded Information Separation ($I_\delta$)** for outlier-immune profiled attacks, and use **compact-support RLCT ($\lambda$) + Fisher–Rao Information Volume** to compute a rigorous **worst-case trace-complexity security certificate** (mirroring how `qm9-sota` jumped OOD AUC from `0.52` to `0.998` and `TOI-droplet` certified alignment on 7B–32B models).

#### How Frontier Google Models + Compute Drive It
- **Public Datasets Ready Day 1:** Run directly on public masked Kyber/Dilithium ChipWhisperer EM traces and ASCAD benchmarks on GH200—no custom lab hardware required.
- **Google Frontier Models:** Architect equivariant/shift-invariant trace encoders, automate pre-registered DeltaAI/Vista ablation suites, and synthesize theoretical bounds linking masking order $d$ to the singular RLCT $\lambda(d)$ scaling law.

---

### #5. Curvature-Guided Evolutionary Search: Cryptographic Boolean Networks (APN S-Boxes) & Post-RH Extremal Weights
**Domain:** Symmetric Cryptography & Extremal Analytic Number Theory  
**Direct Reuse:** `arXiv:2603.10054`, `ricci-flow-tokenization`, Gemini AlphaEvolve-style search  
**6-Month Success Probability:** **Medium–High (Moonshot Potential on Classic Open Problems)**

#### Two Focused Sub-Tracks Powered by Programmatic LLM Evolution
1. **Bitnet Ricci Flow for Cryptographic S-Boxes (The Big APN Problem, $n=8$):**  
   Block ciphers (AES, lightweight PQC-era primitives) rely on $(n,n)$ vectorial Boolean functions $F: \mathbb{F}_2^n \to \mathbb{F}_2^n$ with minimal differential uniformity ($\delta_F = 2$, *Almost Perfect Nonlinear / APN*) and maximal nonlinearity. Finding new APN permutations for even $n \ge 8$ is the most famous open problem in symmetric cryptography. By embedding stochastic relaxations of Boolean networks as **bitnets**, your **Fisher–Rao Ricci scalar $R(\theta)$ (`arXiv:2603.10054`)** and **Ricci flow PDE (`ricci-flow-tokenization`)** provide a smooth, differentiable geometric functional to guide **Gemini AlphaEvolve** code-search agents out of discrete local traps!
2. **Unconditional Post-RH Extremal Analytic Bounds (Montgomery Pair Correlation & Simple Zeros):**  
   Alpöge's proof of RH/GRH **does not automatically prove that all zeros of $\zeta(s)$ are simple** or settle Montgomery's Pair Correlation Conjecture! Optimizing bandlimited **Beurling–Selberg extremal functions** and Fourier test kernels (to push unconditional bounds on the proportion of simple zeros and small gaps between zeros) is a classic variational problem tailor-made for **Gemini symbolic ansatz generation + JAX/Rust rigorous interval-arithmetic (`arb`/`flint`) verification**.

---

## 3. Side-by-Side Decision Matrix

| Rank & Direction | Core Repo Reuse | Frontier Google Model Role | Compute Profile | 6-Month Risk | Target Venues |
|---|---|---|---|---|---|
| **#1 Droplet-LWE & Compact Lattice Samplers** | `ig_tracker`, `TOI-droplet` | AlphaEvolve preprocessing/loss search + Rényi/$I_\delta$ bound proofs | Heavy GH200 + Rust/CUDA lattice reduction | **Low** (Win–Win positive or barrier paper) | CRYPTO / EUROCRYPT / CCS / NeurIPS |
| **#2 CIC & Ricci Decompilation of Lean 4 RH** | `cic_tokenizer`, `ricci-flow-tokenization` | Ultra-long-context proof DAG mining, lemma synthesis, Lean 4 refactoring | Rust (`con-ron`) graph engine + JAX curvature + **High Gemini quota** | **Low–Med** (Guaranteed benchmark on Mathlib + RH) | Nature Mach. Intell. / ICLR / ITP / CPP |
| **#3 Declustered EVT on $\zeta(s)$ & $GL(2)$ $L$-Functions** | `creative-diffusion` | Rust/GPU Odlyzko–Schönhage kernel generation + symbolic scaling search | Heavy GH200 batch $L$-function & $U(N)$ Haar ensembles | **Low** (Clean empirical + RMT crossover law) | Math. Comp. / Comm. Math. Phys. / Exp. Math. |
| **#4 RLCT & Droplet Masked-PQC Side-Channels** | `SLT`, `arXiv:2603.10054`, `qm9-sota` | Architecture search + singular asymptotics derivations | Medium GH200 on public Kyber/ASCAD EM traces | **Low–Med** | TCHES / USENIX Security / IEEE TIFS |
| **#5 Ricci APN S-Boxes / Post-RH Extremal Kernels** | `arXiv:2603.10054`, `ricci-flow-tokenization` | Intensive FunSearch / AlphaEvolve code mutation loops | Fast Rust bit-sliced / Arb interval verifiers | **Med–High** (Record-hunting moonshot) | Designs Codes Cryptogr. / Forum Math. Sigma |

---

## 4. Recommended 6-Month Portfolio Strategy ("Barbell Execution")

Given your pre-registered, high-velocity style, the highest expected value is **not** betting all 6 months on a single risky conjecture, nor scattering across five. Instead, run a **2-Track Barbell** that maximizes *both* your GH200 clusters and your free Google model quota:

> [!NOTE]
> **Optimal Pair: Track A (#1 Droplet-LWE Cryptography) + Track B (#2 CIC/Ricci Lean 4 RH Decompilation *or* #3 Declustered Zeta EVT)**  
> Track A saturates your GH200 GPUs and `ig_tracker`/`TOI-droplet` code on a premier PQC problem; Track B saturates your **free Google frontier model tokens** (either long-context Lean 4 RH proof mining with `cic_tokenizer`, or symbolic/GPU FHK crossover discovery with `creative-diffusion`).

### Month-by-Month Execution Blueprint

- **Month 1 — Adversarial Pre-Registration & Fast Verifiers:**
  - Use Google frontier models as an adversarial referee to stress-test hypotheses and lock pre-registered falsifiers (`PREDICTIONS.md` + frozen evaluation harness) before large runs.
  - Build fast **Rust (`PyO3`)** inner-loop verifiers (e.g., `NoMod` vs. `Droplet-LWE` small-$n$ harness; Lean 4 DAG export parser / `creative-diffusion` $U(N)$ + Riemann–Siegel baseline).
- **Months 2–3 — Closed-Loop AlphaEvolve + Pilot GPU Campaigns:**
  - Wire programmatic Gemini API loops to mutate ansätze/preprocessing code against your deterministic Rust/JAX evaluators overnight.
  - Execute Phase-1 pilot sweeps; kill or pivot any sub-hypothesis that trips a pre-registered falsifier (preserving the negative result cleanly, `wall-tail-selection` style).
- **Months 4–5 — Full-Scale GH200 & Long-Context Campaigns:**
  - Scale winning configurations across NCSA DeltaAI / TACC Vista GH200 nodes ($n = 512\text{–}1024$ Module-LWE; full Sernau 76k–300k line Lean 4 RH DAG or multi-height $GL(1)/GL(2)$ $L$-function ensembles).
  - Run independent AI red-team verification audits on every numerical claim and theorem proof.
- **Month 6 — Reproducible Packaging & Dual Preprints:**
  - Package MIT-licensed reproducible repos under `github.com/zeugirdoR` alongside two arXiv preprints (one Cryptography, one Analytic Number Theory / Formal Math).
