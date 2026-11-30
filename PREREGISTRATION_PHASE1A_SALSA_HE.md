# Pre-Registration Protocol: Phase 1A-II — Scaled `Droplet-LWE` Above the Fisher–Minkowski Modulus Barrier (`SALSA` / HE Regime, $N = 128, 256$)

**Locked Timestamp:** 2026-11-30T12:31:00-05:00  
**Status:** FROZEN PRIOR TO DATA GENERATION  
**Preceding Result Preserved Untouched:** [PREREGISTRATION_PHASE1A.md](file:///home/crod569/antigravity/smoke_tests/PREREGISTRATION_PHASE1A.md) & [results_phase1a_tier_1.json](file:///home/crod569/antigravity/smoke_tests/results_phase1a_tier_1.json).

---

## 1. Theoretical Discovery from Phase 1A-I (`q = 3329` Security Barrier)

Phase 1A-I tested whether fixing Kyber's tiny modulus $q = 3329$ ($\log_2 q = 11.7$) while scaling $N = 64 \to 128$ allows recovery under BKZ-20 preprocessing. Across all 300 instances (`T1A`–`T1D`, including exact ternary errors $e \in \{-1, 0, +1\}$), every estimator (`OLS`, `NoMod_Tukey_GPU64`, and `Mod_Droplet_GPU64`) scored **`0.0%`**.

Diagnostic inspection revealed an **$\omega$-invariant Fisher–Minkowski uncertainty barrier**: in the $2N$-dimensional $q$-ary dual lattice $B_\omega = \begin{pmatrix} \omega I_N & A \\ 0 & q I_N \end{pmatrix}$, any balanced BKZ-$\beta$ vector satisfies
$$\|u_i\|_2 \cdot \|\tilde{a}_i\|_2 \approx c_{\text{BKZ}}(N)^2 \, q, \qquad c_{\text{BKZ}}(N) \approx \frac{1}{\sqrt{2}} \delta_0^{2N} \sqrt{\frac{N}{\pi e}}.$$
Requiring **both** non-washed-out toroidal phase ($\sigma_e \|u_i\|_2 < \kappa q$) and bounded modular wrap multiplicity ($\|\tilde{a}_i\|_2 \sqrt{h/N} \lesssim M q$) yields a hard critical modulus threshold:
$$\log_2 q > \log_2 q_{\text{crit}}(N, \delta_0) \approx 4 N \log_2 \delta_0 + \log_2\!\left(\frac{\sigma_e \sqrt{h N}}{\pi e \kappa}\right).$$
- For $N = 64$: $\log_2 q_{\text{crit}} \approx 8.8 < 11.7$ ($q = 3329$) $\implies$ `Mod-Droplet` hit `95.8%`.
- For $N = 128$ (BKZ-20, $\delta_0 \approx 1.0128$): $\log_2 q_{\text{crit}} \approx 13.8 > 11.7$ ($q = 3329$) $\implies$ **concrete security certificate showing why NIST ML-KEM's $q = 3329$ defeats polynomial/BKZ-20 statistical & ML attacks at $N \ge 128$, even with ternary errors.**
- For **Homomorphic Encryption (`BFV/BGV/CKKS`) and Meta's `SALSA` benchmark (`facebookresearch/LWE-benchmarking`, $\log_2 q \in [16, 30]$)**: $\log_2 q > \log_2 q_{\text{crit}}(N)$, placing reduced vectors squarely inside the Fisher horizon ($\sigma_i / q \in [0.02, 0.12]$) while modular wrap rates sweep from $10\%$ to $55\%$ across $h$.

---

## 2. Frozen Experimental Grid (`SALSA` / HE Modulus Curve)

Deterministic RNG seed per `(N, q, stype, etype, h, trial)`:
$$\text{seed} = 5000000 + 10000 N + 1000\,\text{stype} + 500\,\text{etype} + 25 h + \text{trial}, \qquad \text{lattice\_seed} = 9000000 + 1000 N + \text{trial}.$$

### Tier HE-128: $N = 128$, 18-Bit HE Prime $q = 262{,}147 = 2^{18}+3$ (`flatter` + `BKZ-20`)
- **Shared Paired Lattice Pool:** 16 independent Ring-LWE matrices $A^{(\text{trial})}$, each reduced across $\omega \in \{8, 16, 32\}$ (`flatter` + `fplll` BKZ-20, stride-4 negacyclic rotations, top $M = 2048$ shortest-$\|\tilde{a}\|_2$ equations).
- **Cells Evaluated (`16` seeds/cell = `240` instances total):**
  1. `HE128_Bin_Gauss`: Binary $s \in \{0,1\}^{128}$, Gaussian $\sigma_e = 2.0$, $h \in \{12, 20, 28, 36, 44\}$.
  2. `HE128_Tern_Gauss`: Balanced Ternary $s \in \{-1,0,+1\}^{128}$, Gaussian $\sigma_e = 2.0$, $h \in \{12, 20, 28, 36, 44\}$.
  3. `HE128_Tern_TernErr`: **Exact Ternary $s \in \{-1,0,+1\}^{128}$ + Exact Ternary Error $e \in \{-1,0,+1\}^{128}$** ($\sigma_e = \sqrt{2/3}$), $h \in \{12, 20, 28, 36, 44\}$.

### Tier SALSA-256: $N = 256$, 30-Bit `SALSA`/HE Prime $q = 1{,}073{,}741{,}827 = 2^{30}+3$ (`flatter` + `BKZ-20`)
- **Shared Paired Lattice Pool:** 12 independent Ring-LWE matrices $A^{(\text{trial})}$ ($d = 512$), each reduced across $\omega \in \{16, 32\}$ (`flatter` + `fplll` BKZ-20, stride-4 negacyclic rotations, top $M = 2560$ shortest-$\|\tilde{a}\|_2$ equations).
- **Cells Evaluated (`12` seeds/cell = `120` instances total):**
  1. `SALSA256_Bin_Gauss`: Binary $s \in \{0,1\}^{256}$, Gaussian $\sigma_e = 2.0$, $h \in \{12, 20, 28, 36, 48\}$.
  2. `SALSA256_Tern_TernErr`: **Exact Ternary $s \in \{-1,0,+1\}^{256}$ + Exact Ternary Error $e \in \{-1,0,+1\}^{256}$**, $h \in \{12, 20, 28, 36, 48\}$.

---

## 3. Estimators & Hostile Red-Team Ablations (Identical Across All Cells)

1. `OLS`: Ridge regression toward prior mean.
2. `Fisher_WLS`: Unbounded heteroscedastic Fisher WLS (`1/sigma_i^2`, no outlier cutoff).
3. `NoMod_Tukey_Oracle1`: Annealed homoscedastic Tukey IRLS across oracle $c \in \{3.0, 4.685, 6.0\}$.
4. `NoMod_Tukey_64`: **64-basin Multi-Start** annealed homoscedastic Tukey IRLS partitioned across $c \in \{3.0, 4.685, 6.0\}$ (strictly $\ge$ `NoMod_Tukey_Oracle1`).
5. `Hetero_Droplet_1`: 1-start curved $I_{1/2}$ Hellinger Droplet IRLS with exact $\sigma_i = \|u_i\|_2 \sigma_e$ (+ Hölder $\|u_i\|_1$ compact box wall when $\text{etype}=1$).
6. `Mod_Droplet_1`: 1-start periodic $S^1_q$ nearest-sheet Droplet IRLS initialized from `Hetero_Droplet_1`.
7. `Mod_Droplet_64_L2`: **64-basin Multi-Start** periodic $S^1_q$ `Mod-Droplet` *without* the $\ell_1$ Hölder box wall.
8. `Mod_Droplet_64`: **64-basin Multi-Start** full periodic $S^1_q$ `Mod-Droplet` (matched 64-basin budget to `NoMod_Tukey_64`).

---

## 4. Quantitative GO / KILL Falsifiers

- **EMPHATIC GO:** At both $N = 128$ and $N = 256$, on **both** binary/Gaussian and **exact ternary-secret / ternary-error** suites, `Mod_Droplet_64` (or `Mod_Droplet_1`) beats matched-budget `NoMod_Tukey_64` by **$\ge +20\text{ percentage points}$** in exact secret recovery at transition Hamming weights $h$.
- **KILL / PIVOT:** Advantage over `NoMod_Tukey_64` is $< +5\text{ pp}$ across transition weights at $N \in \{128, 256\}$.
