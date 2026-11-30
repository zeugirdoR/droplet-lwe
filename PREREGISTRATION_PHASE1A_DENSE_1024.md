# Pre-Registration Protocol: Phase 1A-III — $B = 1024$ Basin Funnel Across Full Dense Ternary LWE ($h \to \frac{2}{3}N$) & `SALSA-256` Transition

**Locked Timestamp:** 2026-11-30T13:56:00-05:00  
**Status:** FROZEN PRIOR TO DATA GENERATION  
**Repository:** [`github.com/zeugirdoR/droplet-lwe`](https://github.com/zeugirdoR/droplet-lwe)

---

## 1. Scientific Motivation & Hypotheses

In Phase 1A-II ([docs/phase1a_scaleup_scorecard.md](docs/phase1a_scaleup_scorecard.md)):
1. On **`HE-128`** ($N = 128, q = 262{,}147$), our pre-registered grid stopped at $h = 44$ (`~20%` wraps), where `Mod-Droplet` was still at **`100.0%` exact recovery** across all 48 instances while `NoMod` Tukey (`64`-start) had already begun failing (`62.5%` binary, `68.8%` ternary+Gaussian, `75.0%` exact ternary-error). We have not yet tested whether `Mod-Droplet` survives **all the way to non-sparse, full uniform dense secrets** ($h = 64 = \frac{1}{2}N$ uniform binary and $h = 85 \approx \frac{2}{3}N$ uniform ternary $s, e \in \{-1, 0, +1\}^{128}$)!
2. On **`SALSA-256`** ($N = 256, q = 2^{30}+3$), the grid jumped from $h = 12$ (`25%` wraps: `83.3%` vs. `41.7%`) straight to $h = 20$ (`38.4%` wraps: `0.0%`), leaving the critical $h \in \{14, 16, 18\}$ wrap cliff unmapped and testing whether scaling multi-start basin search from $B = 64 \to \mathbf{1024}$ via a **Two-Stage Fisher-Preconditioned Natural-Gradient $\to$ Top-16 Exact Gauss–Newton Funnel** pushes `Mod-Droplet` deeper into the $>30\%$ wrap zone.

### Pre-Registered Hypotheses
- **Hypothesis 1A-IIIa (Full Uniform Dense Binary & Ternary Recovery at $N = 128$):**  
  Across $h \in \{48, 56, 64, 74, 85\}$ at $(N = 128, q = 262{,}147)$—reaching **full uniform dense binary ($h = 64$)** and **full uniform dense ternary ($h = 85 \approx \frac{2}{3}N$)**—`Mod_Droplet_1024` achieves **$\ge +30\text{ percentage points}$** higher exact recovery than matched-budget `NoMod_Tukey_1024`, recovering **$\ge 50\%$** of full uniform dense ternary secrets ($h = 85$) where non-modular `NoMod_Tukey_1024` collapses below `15%`.
- **Hypothesis 1A-IIIb (`SALSA-256` Fine Transition & $B = 64 \to 1024$ Scaling):**  
  Across $h \in \{12, 14, 16, 18, 20\}$ at $(N = 256, q = 2^{30}+3)$, `Mod_Droplet_1024` outperforms both `NoMod_Tukey_1024` (by $\ge +25\text{ pp}$ on at least two weights $h$) and `Mod_Droplet_64` in the $28\%\text{–}36\%$ wrap transition.

---

## 2. Frozen Experimental Grid & Deterministic Seeds

$$\text{seed}(N, \text{stype}, \text{etype}, h, \text{trial}) = 7000000 + 10000 N + 1000\,\text{stype} + 500\,\text{etype} + 25 h + \text{trial}, \qquad \text{lattice\_seed} = 9000000 + 1000 N + \text{trial}.$$

1. **Suite `HE128-Dense` ($N = 128, q = 262{,}147$, 16 lattices $\times$ 5 weights = 80 instances/suite = 240 instances):**
   - `HE128D_Bin_Gauss`: Binary $s \in \{0,1\}^{128}$ ($h \in \{44, 52, 60, 64, 72\}$, including exact uniform dense binary $h = 64$), Gaussian $\sigma_e = 2.0$.
   - `HE128D_Tern_Gauss`: Balanced Ternary $s \in \{-1,0,+1\}^{128}$, $h \in \{48, 56, 64, 74, 85\}$, Gaussian $\sigma_e = 2.0$.
   - `HE128D_Tern_TernErr`: **Exact Ternary $s \in \{-1,0,+1\}^{128}$ + Exact Ternary Error $e \in \{-1,0,+1\}^{128}$**, $h \in \{48, 56, 64, 74, 85\}$ (up to **full uniform dense ternary $h = 85$**!).
2. **Suite `SALSA256-Fine` ($N = 256, q = 1{,}073{,}741{,}827 = 2^{30}+3$, 12 lattices $\times$ 5 weights = 60 instances/suite = 120 instances):**
   - `SALSA256F_Bin_Gauss`: Binary $s \in \{0,1\}^{256}$, Gaussian $\sigma_e = 2.0$, $h \in \{12, 14, 16, 18, 20\}$.
   - `SALSA256F_Tern_TernErr`: **Exact Ternary $s, e \in \{-1,0,+1\}^{256}$**, $h \in \{12, 14, 16, 18, 20\}$.

---

## 3. Matched $B = 1024 \to 16$ Funnel Architecture (Identical Budgets for `NoMod` & `Droplet`)

- **`NoMod_Tukey_64` & `NoMod_Tukey_1024`:**
  - Generates $B = 1024$ initial candidates (512 uniform row-subset WLS hypotheses + 512 multi-scale perturbations), runs 32 steps of exact $(X^\top X + \lambda I)^{-1}$-preconditioned Tukey natural gradient across $c \in \{3.0, 4.685, 6.0\}$, selects the top 18 lowest-loss candidates (always retaining the 3 `Oracle1` solutions and `Tukey_64` solutions so `Tukey_1024 >= Tukey_64` strictly!), and polishes all 18 via 24 steps of exact per-basin weighted Gauss–Newton IRLS.
- **`Hetero_Droplet_1`, `Mod_Droplet_1`, `Mod_Droplet_64`, `Mod_Droplet_1024`:**
  - Generates $B = 1024$ initial candidates (512 Fisher-weighted row-subset WLS hypotheses + 512 multi-scale toroidal basin hops), runs 32 steps of exact $(X^\top G_{\text{Fisher}} X + \lambda I)^{-1}$-preconditioned `Mod-Droplet` natural gradient on $S^1_q$, selects the top 18 lowest-loss toroidal basins (retaining `Mod_Droplet_1` and top `Mod_Droplet_64` basins so `Mod_Droplet_1024 >= Mod_Droplet_64` strictly!), and polishes all 18 via 24 steps of exact per-basin weighted Gauss–Newton IRLS.

---

## 4. Quantitative GO / KILL Criteria

- **EMPHATIC GO:** `Mod_Droplet_1024` beats `NoMod_Tukey_1024` by **$\ge +30\text{ pp}$** on dense `HE128` ($h \ge 56$, including non-trivial recovery at full uniform dense binary $h=64$ and uniform dense ternary $h=85$) AND beats `NoMod_Tukey_1024` by **$\ge +25\text{ pp}$** across the `SALSA-256` transition ($h \in \{12, 14, 16, 18\}$).
- **KILL / CEILING:** Both methods collapse identically at $h \ge 56$ ($N=128$) or $h \ge 14$ ($N=256$) with $< 10\text{ pp}$ separation.
