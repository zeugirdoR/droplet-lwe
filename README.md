# `droplet-lwe`: Bounded Information Geometry for Lattice Cryptanalysis & Security Barriers

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Pre-Registered](https://img.shields.io/badge/Methodology-Pre--Registered%20%26%20Red--Teamed-success.svg)](PREREGISTRATION_PHASE1A_SALSA_HE.md)

**Author:** Carlos C. Rodríguez ([omega0.xyz/omega8008](https://omega0.xyz/omega8008) · [github.com/zeugirdoR](https://github.com/zeugirdoR))  
**Theoretical Foundation:** *Bounded Information Geometry / The Droplet* (`arXiv:2603.13613`, [`TOI-droplet`](https://github.com/zeugirdoR/TOI-droplet))  
**Manuscript Preprint (PDF & LaTeX):** [`paper/droplet_lwe_preprint.pdf`](paper/droplet_lwe_preprint.pdf) · [`paper/droplet_lwe_preprint.tex`](paper/droplet_lwe_preprint.tex)

![Empirical & Theoretical Phase Diagram Across 1,140 Pre-Registered LWE Instances](paper/droplet_lwe_phase_diagram.png)

---

## Overview & Explicit Non-Hype Scope Boundary

Modern concrete cryptanalysis of sparse and small-secret Learning With Errors (`b ≡ A s + e (mod q)`), such as Meta AI's **`SALSA` / `VERDE`** suite (`ePrint 2024/150`) and **`NoMod`** (Bassotto et al., `arXiv:2510.02162`, Oct 2025), operates in two stages:
1. **Lattice Reduction Preprocessing (`flatter` / progressive `BKZ-β`):** Finds short integer linear combinations $u_i \in \mathbb{Z}^m$ yielding reduced equations
   $$\tilde{b}_i = (u_i^\top b) \bmod^\pm q = \langle \tilde{a}_i, s \rangle + u_i^\top e - k_i q, \qquad k_i \in \mathbb{Z}.$$
2. **Robust Statistical Decoding:** Recovers $s$ in the presence of amplified noise $u_i^\top e$ and modulo-$q$ wrap-arounds ($k_i \neq 0$). `NoMod` treats modular wraps as statistical outliers and solves non-modular robust regression via **homoscedastic Tukey's Biweight M-estimation**.

`droplet-lwe` replaces ad-hoc homoscedastic outlier clipping with **exact Bounded Information Geometry** on the flat hyperplane and on the modular torus $S^1_q = \mathbb{R}/q\mathbb{Z}$.

> **Explicit Scope Boundary (Zero Hype):**  
> `droplet-lwe` is a **hybrid statistical decoder** coupled to lattice preprocessing (`LLL` / `flatter` / `BKZ`), **not** a polynomial-time asymptotic break of general dense LWE or NIST ML-KEM-768/1024. In fact, **Section 2 below derives and empirically verifies an $\omega$-invariant Fisher–Minkowski security barrier** explaining why NIST ML-KEM's small modulus ($q = 3329$) is immune to fast BKZ-20 hybrid statistical/ML attacks at $N \ge 128$—even under exact ternary errors $e \in \{-1,0,1\}$—while Homomorphic Encryption (`BFV/BGV/CKKS`) and `SALSA` benchmarks ($\log_2 q \in [16, 30]$) sit above the barrier and can be recovered at significantly higher wrap rates than `NoMod` permits.

---

## 1. Mathematical Mechanism: Why Naive Droplet = `NoMod`, and How Exact Geometry Beats It

In Bounded Information Geometry (`arXiv:2603.13613`), the self-dual ($\delta = 1/2, \nu = 1/2$) compact-support Droplet measure is $\eta(p) \propto [1 - \frac{\beta}{2} I_{1/2}(p:t)]_+^2$. If one naively approximates $I_{1/2}$ by a flat homoscedastic tangent quadratic $I_{1/2} \approx r^2 / (2\hat{\sigma}^2)$, the weight reduces to $[1 - (r / c\hat{\sigma})^2]_+^2$—**algebraically identical to `NoMod`'s Tukey biweight**.

Capturing the true geometry unlocks **four mechanisms** absent in `NoMod`:

1. **Exact Known Heteroscedastic Fisher Metric ($g_{ii} = \|u_i\|_2^{-2} \sigma_e^{-2}$):**  
   The attacker *knows* the exact integer vector $u_i$ for every reduced row, hence its exact noise variance $\sigma_i^2 = \|u_i\|_2^2 \sigma_e^2$. `NoMod` pools rows across reduction scales into a single global MAD scale $\hat{s}$, overweighting noisy rows and prematurely clipping clean short rows.
2. **Curved Hellinger Separation ($I_{1/2} \in [0, 4)$):**  
   $$I_{1/2}(r_i; \sigma_i) = 4\left(1 - \exp\\left(-\frac{r_i^2}{8\sigma_i^2}\right)\right), \qquad w_{\text{Droplet}}(r_i; \sigma_i) \propto g_{ii} \exp\\left(-\frac{r_i^2}{8\sigma_i^2}\right)\left[1 - \frac{I_{1/2}(r_i; \sigma_i)}{I_{\max}}\right]_+^2.$$
3. **Exact Deterministic Compact Wall for Ternary-Error LWE ($e \in \{-1, 0, +1\}^m$):**  
   When errors have bounded discrete support $\|e\|_\infty \le 1$, Hölder duality gives a **zero-tail deterministic support wall** for every reduced equation:
   $$|u_i^\top e| \le \|u_i\|_1 \, \|e\|_\infty = \|u_i\|_1 \quad \text{with probability } 1,$$
   paired with a $2.45\times$ wider Fisher phase horizon ($\sigma_e = \sqrt{2/3}$ vs. $2.0$).
4. **Periodic Toroidal Sheet Recovery (`Mod-Droplet` on $S^1_q = \mathbb{R}/q\mathbb{Z}$):**  
   Once $> 25\text{–}35\%$ of equations wrap ($k_i = \pm 1, \pm 2$), non-modular `NoMod` discards the wrapped majority and breaks down. `Mod-Droplet` unwraps nearest toroidal sheets $r_i^{\bmod}(s) = (\tilde{b}_i - \langle \tilde{a}_i, s\rangle) \bmod^\pm q$ gated by a **compact Fisher phase-washout horizon** ($\sigma_i < 0.18 q$), turning wrapped equations back into clean linear constraints across $B$-basin multi-start IRLS.

---

## 2. The $\omega$-Invariant Fisher–Minkowski Security Barrier ($q_{\text{crit}}$)

In the $2N$-dimensional dual embedding lattice $B_\omega = \begin{pmatrix} \omega I_N & A \\ 0 & q I_N \end{pmatrix}$, any balanced BKZ-$\beta$ vector satisfies an **$\omega$-invariant uncertainty product**:
$$\|u_i\|_2 \cdot \|\tilde{a}_i\|_2 \approx c_{\text{BKZ}}(N)^2 \, q, \qquad c_{\text{BKZ}}(N) \approx \frac{1}{\sqrt{2}} \delta_0^{2N} \sqrt{\frac{N}{\pi e}}.$$
Simultaneously avoiding **toroidal phase washout** ($\sigma_e \|u_i\|_2 < \kappa q$) and **multi-sheet wrap explosion** ($\|\tilde{a}_i\|_2 \sqrt{h/N} \lesssim M q$) imposes a sharp critical modulus floor:
$$\log_2 q > \log_2 q_{\text{crit}}(N, \delta_0) \approx 4 N \log_2 \delta_0 + \log_2\\left(\frac{\sigma_e \sqrt{h N}}{\pi e \kappa}\right).$$

- **Why NIST ML-KEM ($q = 3329$) Resists Fast Hybrid Attacks at $N \ge 128$:** Under BKZ-20 ($\delta_0 \approx 1.0128$), $\log_2 q_{\text{crit}}(128) \approx 13.8 > 11.7$ ($q = 3329$). Across **300 pre-registered instances** at $(N=128, q=3329)$—including exact ternary errors $e \in \{-1,0,1\}$—every estimator scored **`0.0%`** ([results_phase1a_tier_1.json](results_phase1a_tier_1.json)).
- **Why Homomorphic Encryption & `SALSA` Benchmarks ($\log_2 q \in [16, 30]$) Are Vulnerable:** Standard HE (`BFV/BGV/CKKS`) and `SALSA` (`facebookresearch/LWE-benchmarking`) moduli sit strictly above $q_{\text{crit}}(N)$, keeping $\sigma_i / q \in [0.009, 0.094]$ crisp inside the Fisher horizon while modular wraps govern decoding failure.

---

## 3. Pre-Registered Empirical Results & Hostile Red-Team Ablations

Every parameter grid, seed formula, baseline, and Go/Kill falsifier was frozen **before** data generation (`PREREGISTRATION*.md`).

### 3.1 Smoke Test A & 2×2 Red-Team Ablation ($N = 64, q = 3329, \sigma_e = 2.0$, 120 Ring-LWE Instances)
| Hamming Weight $h$ | True Wrap % | `OLS` | `NoMod` Tukey (Oracle $c$-Grid) | `Fisher WLS` (No Cutoff) | `Annealed Homosc. Tukey` | `Hetero-Droplet` | `Mod-Droplet` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **8** | 13.6% | 100.0% | 100.0% | — | — | **100.0%** | **100.0%** |
| **12** | 20.8% | 8.3% | 66.7% | 0.0% | 33.3% | **100.0%** | **100.0%** |
| **16** | 27.0% | 0.0% | **0.0%** | **0.0%** | **0.0%** | **75.0%** | **`95.8%`** |
| **20** | 32.2% | 0.0% | **0.0%** | **0.0%** | **0.0%** | **4.2%** | **`29.2%`** |

### 3.2 Scaled Phase 1A-II & 1A-III Across Binary, Dense Binary & Exact Ternary-Error LWE (`flatter` + `BKZ-20`, Matched `64`- & `1,024`-Basin Funnels, 1,020 Instances)
| Suite & Secret/Error Distribution | $(N, q)$ | Weight $h$ (Wrap %) | `NoMod` Tukey (Oracle 1-Start) | `NoMod` Tukey (`1,024`-Start) | `Mod-Droplet` (1-Start) | `Mod-Droplet` (`64`-Start) | `Mod-Droplet` (`1,024`-Start) | Gain vs. `NoMod_1024` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`HE-128` Full Uniform Binary** ($\{0,1\}^{128}, \sigma_e=2$) | $(128,\ 262{,}147)$ | $h = 64$ (`29.4%`) | 0.0% | **0.0%** | 43.8% | **100.0%** | **`100.0%`** | **`+100.0 pp`** |
| **`HE-128` Over-Half Binary** ($\{0,1\}^{128}, \sigma_e=2$) | $(128,\ 262{,}147)$ | $h = 72$ (`32.2%`) | 0.0% | **0.0%** | 25.0% | **100.0%** | **`100.0%`** | **`+100.0 pp`** |
| **`HE-128` Dense Ternary + Gauss** ($\{-1,0,1\}^{128}$) | $(128,\ 262{,}147)$ | $h = 56$ (`26.3%`) | 0.0% | **0.0%** | 50.0% | 75.0% | **`81.2%`** | **`+81.2 pp`** |
| **`HE-128` Exact Ternary Secret & Error** ($s,e \in \{-1,0,1\}$) | $(128,\ 262{,}147)$ | $h = 56$ (`25.1%`) | 0.0% | **0.0%** | 75.0% | 75.0% | **`75.0%`** | **`+75.0 pp`** |
| **`HE-128` High-Density Exact Ternary** ($s,e \in \{-1,0,1\}$) | $(128,\ 262{,}147)$ | $h = 64$ (`29.0%`) | 0.0% | **0.0%** | 25.0% | 25.0% | **`25.0%`** | **`+25.0 pp`** |
| **`SALSA-256` Binary + Gauss** ($\{0,1\}^{256}, \sigma_e=2$) | $(256,\ 2^{30}+3)$ | $h = 12$ (`26.0%`) | 8.3% | **8.3%** | 33.3% | 66.7% | **`75.0%`** | **`+66.7 pp` ($9.0\times$)** |
| **`SALSA-256` Exact Ternary Secret & Error** ($s,e \in \{-1,0,1\}$) | $(256,\ 2^{30}+3)$ | $h = 12$ (`25.2%`) | 8.3% | **8.3%** | 33.3% | 58.3% | **`75.0%`** | **`+66.7 pp` ($9.0\times$)** |

*Hostile Multi-Start & Breakdown Boundary Insights:*
1. **Non-Sparse Uniform Binary Recovery:** At $(N = 128, q = 262{,}147)$, `Mod-Droplet` recovers **`100.0%` of full uniform dense binary secrets ($h = 64 / 128$ and $h = 72 / 128$, up to `32.2%` wraps)** where 1,024-start `NoMod` Tukey scores **`0.0%`**.
2. **Monotonic Toroidal Scaling at $N = 256$:** Scaling $B = 1 \to 64 \to 1024$ via an $O(B M N)$ Fisher-preconditioned natural-gradient $\to$ Gauss–Newton funnel leaves homoscedastic `NoMod` Tukey completely flat (`8.3% -> 8.3% -> 8.3%`), while `Mod-Droplet` climbs **`33.3% -> 58.3% -> 75.0%`** on Exact Ternary-Error LWE and **`33.3% -> 66.7% -> 75.0%`** on Binary+Gaussian LWE (plus `8.3%` vs. `0.0%` at $h = 14$).
3. **Honest Sheet-Volume Ceiling (`> 33–36%` Wraps, Confirmed by Pre-Registered Phase 2A Falsifier):** In [`docs/phase2a_lwe_scorecard.md`](docs/phase2a_lwe_scorecard.md) ([`PREREGISTRATION_PHASE2A_LWE.md`](PREREGISTRATION_PHASE2A_LWE.md)), removing warm-start bottlenecks at $N = 256$ (exact $p_0 = h/N$, shortest-$35\%$ row anchor, `1,024` sparse correlation seeds, soft-IHT, and 1-opt $\mathbb{Z}_q$ swaps) gave `Mod_Droplet_Guided_1024` a **`56.2%` vs. `6.2%`** lead at $h=12$ (`25.7%` wraps), yet **cleanly tripped `0.0%` across $h \in \{16, 20, 24\}$**, proving the $33\%$ wrap ceiling under polynomial-time BKZ-20 at $N=256$ is a structural combinatoric sheet-volume phase transition rather than an initialization artifact.
4. **Defensive Zero-Tail Self-Dual Discrete TOI Droplet Lattice Sampler (`|e_j| <= 5` Exact):** Calibrating $P_{\mathrm{Droplet}}(k) \propto [1 - (k/5.30085)^2]_+^2$ matches $\mathrm{Var}(e)=4.0$ on an 11-entry constant-time table while maintaining **$D_{\mathrm{KL}} = 0.0207$ nats** and **Rényi $R_2 = 0.0318$ nats** to the unbounded discrete Gaussian $\mathcal{D}_{\mathbb{Z}, 2.0}$, with `0.0 pp` difference across all `Mod-Droplet` cells (`100.0%` vs. `100.0%`).

![Phase 2A Structural BKZ-20 Sheet Wall Falsifier & Zero-Tail Defensive Droplet Lattice Sampler](paper/phase2a_lwe_guided_and_sampler.png)

5. **Progressive `BKZ-β` Core-SVP Security-Bit Savings ($\Delta\beta \in [10.7, 13.3+]$) & Constant-Time AVX2 Sampler ([`docs/phase2b_bkz_and_sampler_scorecard.md`](docs/phase2b_bkz_and_sampler_scorecard.md)):** Across progressive `flatter -> BKZ-20 -> BKZ-30 -> BKZ-38` reduction at $N=128, q=262{,}147$, `Mod-Droplet` crosses $50\%$ secret recovery **`10.67` to `>13.26` BKZ blocksizes earlier than `NoMod` Tukey (`3.12` to `>3.87` core-SVP bits saved; $8.7\times\text{–}14.6\times$ Bikz speedup)**. Simultaneously, 4-lane branchless AVX2 `TOI_Droplet` ([`droplet_sampler_bench.cpp`](droplet_sampler_bench.cpp)) executes in **`2.85–6.35` CPU cycles/sample** (**`7.6x–17.8x` faster than rejection Gaussian**, **`2.0x–2.5x` faster than $10^{-12}$ Gaussian CDT**), cuts 64-fold $7.5\sigma$ decryption-failure probability by `4.2x`, and enforces $1.3\times\text{–}3.2\times$ tighter deterministic integer support than matched-variance $\mathrm{CBD}_\eta$.

![Phase 2B Progressive BKZ Crossover & Branchless Constant-Time AVX2 Zero-Tail Droplet Sampler](paper/phase2b_bkz_crossover_and_avx2.png)

---

## 4. Repository Structure & Reproducing All Experiments

- [`PREREGISTRATION.md`](PREREGISTRATION.md), [`PREREGISTRATION_PHASE1A.md`](PREREGISTRATION_PHASE1A.md), [`PREREGISTRATION_PHASE1A_SALSA_HE.md`](PREREGISTRATION_PHASE1A_SALSA_HE.md), [`PREREGISTRATION_PHASE1A_DENSE_1024.md`](PREREGISTRATION_PHASE1A_DENSE_1024.md) — Frozen protocols committed prior to each campaign.
- [`run_smoke_a.py`](run_smoke_a.py) & [`audit_smoke_a_ablation.py`](audit_smoke_a_ablation.py) — Fast $N = 64$ benchmark and 2×2 hostile ablation (~7s on 24 cores; uses [`smoke_a_lll.cpp`](smoke_a_lll.cpp) / [`smoke_a_lll.rs`](smoke_a_lll.rs)).
- [`run_phase1a_lwe.py`](run_phase1a_lwe.py) — Phase 1A-I $(N = 128, q = 3329)$ Fisher–Minkowski security barrier verification.
- [`run_phase1a_salsa_he.py`](run_phase1a_salsa_he.py) — Phase 1A-II scaled `HE-128` and `SALSA-256` binary & ternary-error benchmark.
- [`run_phase1a_dense1024.py`](run_phase1a_dense1024.py) — Phase 1A-III $O(B M N)$ Fisher-preconditioned $1024 \to 18$ Gauss–Newton funnel up to full uniform dense binary ($h=64$) & ternary ($h=85$) secrets.
- [`docs/phase1a_scaleup_scorecard.md`](docs/phase1a_scaleup_scorecard.md) — Detailed Phase-1A analysis and tables.

### Quickstart (Ubuntu / Pop_OS Linux)
```bash
# 1. Install system dependencies (fplll, build tools, PyTorch CUDA, optional flatter)
./setup_sys76_env.sh

# 2. Reproduce Smoke Test A + 2x2 Red-Team Ablation (~12 seconds)
g++ -O3 -march=native -std=c++17 smoke_a_lll.cpp -o smoke_a_lll
python3 run_smoke_a.py
python3 audit_smoke_a_ablation.py

# 3. Reproduce Scaled HE-128 & SALSA-256 Campaigns
python3 run_phase1a_salsa_he.py --tier 128
python3 run_phase1a_salsa_he.py --tier 256
```

---

## License
MIT License — see [`LICENSE`](LICENSE).
