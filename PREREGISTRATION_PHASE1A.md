# Pre-Registration Protocol: Phase 1A — Scaled `Droplet-LWE` on System76 + RTX 4070 GPU

**Locked Timestamp:** 2026-11-30T11:20:00-05:00  
**Status:** FROZEN PRIOR TO PHASE-1A DATA GENERATION  
**Hardware Target:** System76 Pop!_OS — 24-core / 32-thread Intel Core i9-14900HX, 62 GiB RAM, NVIDIA GeForce RTX 4070 Laptop GPU (8 GiB VRAM, CUDA).

---

## 1. Scientific Objective & Core Geometric Hypotheses

In Smoke Test A ($n = 64, q = 3329, \sigma_e = 2.0$, LLL-only), Bounded Information Geometry (`Hetero-Droplet` and `Mod-Droplet`) achieved `75.0%` and `95.8%` exact binary secret recovery at Hamming weight $h = 16$ (`27.0%` wraps) vs. `0.0%` for `NoMod` Tukey (`arXiv:2510.02162`), even with oracle $c$-grid tuning and matched annealing schedules.

Phase 1A tests whether this advantage **survives and scales to real cryptographic benchmarking dimensions** ($N \in \{128, 256, 350\}$), **progressive BKZ-2.0 / `flatter` reduction**, **Module-LWE ($k = 2$)**, and **symmetric sparse ternary secrets** ($s \in \{-1, 0, +1\}^N$), and tests a new GPU-enabled hypothesis:

### Hypothesis 1A-1 (Scale & Distribution Invariance)
Across $N \in \{128, 256, 350\}$ under identical `flatter` + progressive `fplll` BKZ-$\beta$ equation pools $(\tilde{A}, \tilde{b}, \|u\|_2)$, `Hetero-Droplet` and `Mod-Droplet` retain a **$\ge +15\text{ pp}$ exact recovery advantage** (or recover $+4$ to $+8$ higher secret weight $h$) over `NoMod` Tukey on **both** sparse binary ($\{0, 1\}^N$) and zero-centered sparse ternary ($\{-1, 0, +1\}^N$) secrets, proving the gain is not an artifact of binary prior centering or toy $n = 64$ LLL geometry.

### Hypothesis 1A-2 (Toroidal Breakdown Wall & GPU Multi-Start Basin Hopping)
When $N \ge 256$ or $h$ enters the high-wrap regime ($> 45\%$ true modular wrap-arounds $k_i \neq 0$), all purely non-modular estimators (`OLS`, `NoMod-Tukey`, and single-start non-modular `Hetero-Droplet`) encounter a **50% breakdown-point wall**, whereas the periodic toroidal `Mod-Droplet` objective on $S^1_q = \mathbb{R}/q\mathbb{Z}$ retains its global minimum at $s^*$ (provided $\sigma_i = \|u_i\|_2 \sigma_e < \kappa q$). Running **batched second-order GPU multi-start IRLS ($B = 64$ parallel basins on RTX 4070)** unlocks `Mod-Droplet` recovery past the non-modular breakdown wall—while giving `NoMod-Tukey` the **exact same $B = 64$ GPU multi-start budget** fails to cross that wall because wrapped equations are discarded rather than unwrapped.

---

## 2. Frozen Experimental Grid & Deterministic Seed Schedule

Every instance seed is deterministically locked by:
$$\text{rng\_seed}(N, k, \text{stype}, h, \text{trial}) = 2000000 + 10000 N + 2000 k + 1000\,\text{stype} + 25 h + \text{trial}$$
where $\text{stype} = 0$ for sparse binary ($s \in \{0, 1\}^N$) and $\text{stype} = 1$ for balanced sparse ternary ($s \in \{-1, 0, +1\}^N$ with $\lfloor h/2 \rfloor$ ones and $h - \lfloor h/2 \rfloor$ minus-ones).

### Tier 1: Dimension $N = 128$ Binary vs. Ternary Crossover ($q = 3329, \sigma_e = 2.0$)
- **Structure:** Ring-LWE ($n = 128, k = 1$, dual lattice dim $d = 256$).
- **Preprocessing:** Multi-scale $\omega \in \{6, 12, 24\}$ progressive `flatter` + `fplll` BKZ-20 with reduced-vector saving + stride-4 negacyclic rotations.
- **Secret Types & Weights:**
  - Binary ($\{0,1\}^{128}$): $h \in \{12, 16, 20, 24, 28\}$, **16 seeds/cell** (80 instances).
  - Sparse Ternary ($\{-1,0,+1\}^{128}$): $h \in \{12, 16, 20, 24, 28\}$, **16 seeds/cell** (80 instances).

### Tier 2: Full Kyber Degree $N = 256$ — Ring-LWE & Rank-2 Module-LWE ($q = 3329, \sigma_e = 2.0$)
- **2A (Ring-LWE, $n = 256, k = 1$, $d = 512$):**
  - Preprocessing: Multi-scale $\omega \in \{6, 12, 24\}$ `flatter` + `fplll` BKZ-20 with vector saving + stride-4 negacyclic rotations.
  - Binary & Sparse Ternary across $h \in \{10, 14, 18, 22\}$, **12 seeds/cell** (96 instances).
- **2B (Module-LWE, $n_{\text{ring}} = 128, k = 2 \implies N = 256, m = 256, d = 512$):**
  - Preprocessing: Identical $\omega \in \{6, 12, 24\}$ `flatter` + BKZ-20 with blockwise negacyclic rotations on $\mathbb{Z}_q[X]/(X^{128}+1)^2$.
  - Binary secrets across $h \in \{10, 14, 18, 22\}$, **12 seeds/cell** (48 instances).

### Tier 3: `NoMod` Ceiling Probe at $N = 350$ ($q = 3329, \sigma_e = 2.0$)
- **Structure:** Structured circulant/negacyclic LWE at $N = 350, m = 350$ ($d = 700$, matching `NoMod`'s $n = 350$ binary benchmark scale).
- **Preprocessing:** Multi-scale $\omega \in \{8, 16\}$ `flatter` + BKZ-18 with vector saving + stride-5 shifts.
- **Weights:** Binary secrets across $h \in \{8, 12, 16, 20\}$, **10 seeds/cell** (40 instances).

---

## 3. Hostile Red-Team Baselines & Matched GPU Budgets

On every single instance's shared reduced equation pool $(X, y, \|u\|_2)$, all 7 estimators below are run and scored via the public polynomial-time residual check ($\operatorname{std}((b - As_{\text{cand}}) \bmod^\pm q) < 3.0\sigma_e$):

1. `OLS`: Ridge least squares toward prior mean ($0.5$ binary, $0.0$ ternary).
2. `Fisher_WLS`: Unbounded heteroscedastic Fisher metric $g_i \propto (\|u_i\|_2^2 \sigma_e^2 + 1)^{-1}$ without compact cutoff (isolates outlier breakdown).
3. `NoMod_Tukey_Oracle1`: Homoscedastic Tukey IRLS given graduated annealing (`0.85**step`) AND oracle $c \in \{3.0, 4.685, 6.0\}$.
4. `NoMod_Tukey_GPU64`: **Batched RTX 4070 GPU Multi-Start (`B = 64` parallel basins)** homoscedastic annealed Tukey IRLS (row-subset RANSAC seeds + Gaussian basin hops).
5. `Hetero_Droplet_1`: Single-start curved Hellinger $I_{1/2}$ Droplet IRLS ($I_{\max} = 3.6$) with exact $\sigma_i = \|u_i\|_2 \sigma_e$.
6. `Mod_Droplet_1`: Single-start toroidal $S^1_q$ nearest-sheet Droplet IRLS initialized from `Hetero_Droplet_1`, gated by Fisher phase-washout horizon $\sigma_i < 0.18 q$.
7. `Mod_Droplet_GPU64`: **Batched RTX 4070 GPU Multi-Start (`B = 64` parallel basins)** toroidal `Mod-Droplet` IRLS (matching `NoMod_Tukey_GPU64`'s exact trajectory count $B = 64$ and iteration budget).

---

## 4. Quantitative Pre-Registered GO / KILL Criteria

- **EMPHATIC GO (Phase 1A Success):**
  1. At $N = 128$ and $N = 256$ (both Ring-LWE and rank-2 Module-LWE, and both binary & sparse ternary secrets), `Mod_Droplet_GPU64` (or `Mod_Droplet_1`) beats `NoMod_Tukey_GPU64` (matched 64-start GPU budget!) by **$\ge +20\text{ percentage points}$** in exact secret recovery at one or more transition Hamming weights $h$.
  2. Hostile Multi-Start Ablation holds: `Mod_Droplet_GPU64` strictly outperforms both `NoMod_Tukey_GPU64` and `Mod_Droplet_1` in the high-wrap ($> 35\%$ wrap) transition zone, demonstrating genuine toroidal basin recovery rather than generic random restarts.
- **PARTIAL GO / REFINEMENT:**
  - `Droplet-LWE` wins by $\ge +15\text{ pp}$ on binary secrets at $N \ge 128$ but shrinks to $< 10\text{ pp}$ on ternary secrets or Module-LWE, OR GPU multi-start adds $< 5\text{ pp}$ over single-start `Mod_Droplet_1` (indicating basin sampling needs lattice-guided sheet enumeration rather than continuous perturbations).
- **KILL / PIVOT:**
  - Once `NoMod` Tukey is given BKZ-20 preprocessing + annealed 64-start GPU restarts (`NoMod_Tukey_GPU64`), `Mod-Droplet`'s advantage collapses to **$< +5\text{ pp}$** across $N \in \{128, 256\}$. If tripped, publish the clean negative ablation and pivot Track A to Masked PQC Side-Channel RLCT Certificates (Direction #4).
