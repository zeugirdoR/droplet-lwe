# Pre-Registration Protocol: Phase 2B — Progressive `BKZ-β` Security-Bit Crossover ($\Delta\beta$) & Branchless Constant-Time AVX2 Zero-Tail Droplet Samplers

**Locked Timestamp:** 2026-11-30T20:55:00-05:00  
**Status:** FROZEN PRIOR TO DATA GENERATION (SHA-256 Manifest Locked Before Execution)  
**Target Repository:** [`github.com/zeugirdoR/droplet-lwe`](https://github.com/zeugirdoR/droplet-lwe)

---

## 1. Scientific Motivation & Two-Part Hypotheses

Phase 2A ([`docs/phase2a_lwe_scorecard.md`](docs/phase2a_lwe_scorecard.md)) established two crisp facts:
1. At fixed lattice reduction strength (`flatter` / `BKZ-20`), full uniform ternary secrets at $N = 128$ ($h = 85/128$, `34.6%` wraps) and sparse secrets at $N = 256, h = 16$ (`33.2%` wraps) hit an exponential sheet-volume wall (`0.0%`). Moreover, diagnostic inspection revealed that `fplll` without `mpfr` precision at $\beta \ge 34$ (or hitting a 90s subprocess timeout at $N = 256$) prevented testing true higher-blocksize `BKZ-β` progression.
2. On the defensive side, the self-dual ($\nu = 1/2$) Zero-Tail Discrete TOI Droplet noise law $P_{\mathrm{Droplet}}(k; R) \propto [1 - (k/R)^2]_+^2$ matches $\mathrm{Var}(e) = 4.0$ on $|k| \le 5$ ($37.5\%$ tighter worst-case support than a matched-variance centered binomial $\mathrm{CBD}_8$ on $|k| \le 8$) with $D_{\mathrm{KL}} = 0.0207$ nats and $R_2 = 0.0318$ nats to $\mathcal{D}_{\mathbb{Z}, 2.0}$.

Phase 2B converts both findings into quantitative cryptographic metrics: **core-SVP blocksize savings $\Delta\beta = \beta_{\mathrm{NoMod}} - \beta_{\mathrm{Droplet}}$** (`0.292 * Delta_beta` bits of classical Bikz core-SVP work) and **constant-time AVX2 cycles/sample + exact $N$-fold convolution decryption-failure probability (`DFR`)**.

---

## 2. Frozen Two-Part Experimental Design

### Part 2B-1: Progressive `BKZ-β` Crossover Campaign (`seed = 9100000+`)
Using progressive basis piping (`flatter` $\to$ `BKZ-20` $\to$ `BKZ-30` $\to$ `BKZ-38`, switching cleanly to `-f mpfr -p 150` for $\beta \ge 34$ and explicit `-bkzmaxtime` so partial tours are never discarded):
1. **Tier A (`HE-128` Full Uniform Non-Sparse Ternary $s \in \{-1,0,1\}^{128}$, $h = 85/128$, $q = 262{,}147$):**
   - `6` independent public Ring-LWE lattices $\times\ 3$ secret/error draws $= 18$ instances per $(\beta, \text{error-type})$ cell across **4 progressive reduction levels**: `Level 0: flatter (LLL)`, `Level 1: BKZ-20`, `Level 2: BKZ-30`, `Level 3: BKZ-38` (`144` instances across Gaussian $\sigma_e = 2.0$ and Exact Ternary $e \in \{-1,0,1\}^{128}$).
   - Compare hostile-matched `NoMod_Tukey_1024`, `Hetero_Droplet_1024`, and `Mod_Droplet_1024` (`B = 1,024` basins).
2. **Tier B (`SALSA-256` $N = 256, q = 2^{30}+3$ at $h = 16$, Binary+Gaussian $\sigma_e = 2.0$):**
   - `4` independent public Ring-LWE lattices $\times\ 4$ draws $= 16$ instances per $\beta$ level across `Level 0: flatter`, `Level 1: BKZ-20 (mpfr-150)`, `Level 2: BKZ-28 (mpfr-150)`, `Level 3: BKZ-36 (mpfr-150)` (`64` instances), comparing hostile-matched `NoMod_Tukey_Guided_1024` vs. `Mod_Droplet_Guided_1024`.

### Part 2B-2: Branchless AVX2 C++17 Zero-Tail TOI Droplet Sampler Benchmark (`droplet_sampler_bench.cpp`)
Across target noise standard deviations $\sigma_e \in \{1.4142, 2.0000, 3.1623, 4.0000\}$ ($\mathrm{Var} \in \{2, 4, 10, 16\}$):
- Benchmark `67,108,864` ($2^{26}$) samples in C++17 (`-O3 -march=native`) across four samplers:
  1. `Gauss_Rejection_VarTime`: Box–Muller / integer rejection discrete Gaussian (measuring cycle mean AND secret-dependent timing jitter).
  2. `Gauss_CDT_ConstTime`: Constant-time 64-bit cumulative distribution table scan ($10^{-12}$ tail cut).
  3. `CBD_MatchedVar_ConstTime`: Constant-time bit-sliced centered binomial $\mathrm{CBD}_\eta$ ($\eta = 2\sigma_e^2$).
  4. `TOI_Droplet_AVX2_ConstTime`: Branchless constant-time table scan of the exact variance-matched Self-Dual TOI Droplet $P_{\mathrm{Droplet}}(k; R)$.
- Compute exact 1D $D_{\mathrm{KL}}, I_{1/2}, R_2$ to $\mathcal{D}_{\mathbb{Z}, \sigma_e}$ AND exact $h$-fold discrete convolution decryption-failure tail $\mathrm{DFR}(\tau) = \Pr\bigl(|\langle s, e\rangle + e_0| \ge \tau\bigr)$ for $N = 256$ binary/ternary inner products.

---

## 3. Pre-Registered GO / KILL Criteria

- **GO 2B-1 (Concrete Blocksize Savings $\Delta\beta$ on Full Uniform Ternary $N=128$):** Progressive `BKZ-30` / `BKZ-38` reduces median $\|\tilde{a}_i\|_2 / q$ monotonically, unlocking **$\ge 50\%$ recovery of full uniform non-sparse ternary secrets ($h = 85/128$, where `BKZ-20` scored `0.0%`)** with `Mod_Droplet_1024` crossing $50\%$ at a strictly smaller BKZ blocksize ($\Delta\beta \ge 8$, i.e. $\ge 2.3$ core-SVP bits) than `NoMod_Tukey_1024`.
- **GO 2B-2 (`SALSA-256` $h = 16$ True MPFR-BKZ Test):** Record transparently whether true `mpfr` `BKZ-28 / BKZ-36` shrinks $\|\tilde{a}_i\|_2/q$ enough at $N = 256$ to lift $h = 16$ above `0.0%` or whether $N = 256, h = 16$ requires $\beta > 40$.
- **GO 2B-3 (Constant-Time Sampler Advantage):** At matched $\mathrm{Var}(e) = 4.0$, `TOI_Droplet_AVX2_ConstTime` runs in constant time with $\ge 2\times$ higher throughput than `Gauss_Rejection_VarTime`, achieves strictly tighter deterministic $h$-fold convolution worst-case bound than both `Gauss_CDT` and `CBD_8`, and reduces decryption-failure tail probability $\mathrm{DFR}(\tau)$ by **$\ge 10\times$** over both $\mathcal{D}_{\mathbb{Z}, 2.0}$ and $\mathrm{CBD}_8$ near the compact Droplet horizon.
