# Workspace Context & Research Rules (`AGENTS.md`)

This workspace continues a 6-month research program for **Prof. Carlos C. Rodríguez** (`omega0.xyz/omega8008`, `github.com/zeugirdoR`), transferred from an initial scouting & smoke-test session (Nov 29–30, 2026) onto this **System76 Pop!_OS + NVIDIA GPU** workstation.

## 1. Core Methodology Rules (Always Enforce)
1. **Strict Pre-Registration:** Before running any substantive GPU or multi-seed campaign, commit frozen predictions, baselines, parameter grids, seeds, and quantitative **GO / KILL** falsifiers (`PREREGISTRATION_*.md`) prior to generating data.
2. **Hostile Red-Team Ablations:** Never claim an improvement over a baseline without isolating optimizer/schedule artifacts from true geometric mechanisms (e.g., always give homoscedastic baselines identical annealing/regularization schedules).
3. **Zero Hype / Publish Negative Results Honestly:** When a pre-registered falsifier trips (as happened with Smoke Test B1 below), record it cleanly and pivot rather than moving goalposts.
4. **Plain-Language Onboarding:** Keep cryptographic and analytic-number-theory jargon grounded in clear geometric, probabilistic, and statistical-inference intuition.

## 2. Summary of Completed Work (Read `docs/` Before Proposing Plans)
All prior reports, derivations, and empirical scorecards are stored in `./docs/`:
- `./docs/research_roadmap.md` — Full 5-direction scouting analysis across Post-Quantum Cryptography and the post–Nov 20, 2026 Riemann Hypothesis landscape (following the Alpöge/Sernau Lean 4 formalization of classical RH & Dirichlet GRH).
- `./docs/prelim_dossier_and_smoke_tests.md` — Ground-truth baselines, algebraic catch showing flat-tangent homoscedastic self-dual ($\nu=1/2$) Droplet reduces identically to `NoMod`'s Tukey biweight, and pre-registered smoke-test designs.
- `./docs/smoke_test_scorecard.md` — Full empirical results & red-team ablations from `./PREREGISTRATION.md`:
  1. **Track A (`Droplet-LWE` vs. `NoMod` `arXiv:2510.02162`) — EMPHATIC GO:**  
     In `./run_smoke_a.py` + `./audit_smoke_a_ablation.py` ($n=64, q=3329, \sigma_e=2.0$, 120 Ring-LWE instances), at Hamming weight $h=16$ (`27.0%` modular wraps), `NoMod` Tukey (both standard and oracle-grid) scored **`0.0%`**, unbounded Fisher WLS (`1/||u_i||^2` alone) scored **`0.0%`**, and annealed homoscedastic Tukey scored **`0.0%`**, whereas **`Hetero-Droplet`** (exact row noise $\sigma_i = \|u_i\|_2 \sigma_e$ + curved $I_{1/2}$ Hellinger sphere) hit **`75.0%`** and **`Mod-Droplet`** (+ toroidal $S^1_q$ nearest-sheet unwrapping with Fisher horizon cutoff) hit **`95.8%`** (`29.2%` vs. `0.0%` at $h=20$).
  2. **Track B2 (`Declustered Zeta & CUE Extreme Value Theory` via `creative-diffusion`) — EMPHATIC GO:**  
     In `./run_smoke_b2.py` (`smoke_b2_zeta.rs`), Ferro–Segers extremal-index declustering ($\hat{\theta} \in [0.07, 0.38]$) and GPD fits revealed a monotonic **bounded Weibull tail index $\hat{\xi} < 0$** (all 95% CIs strictly $< -0.15$) relaxing smoothly across $\zeta(\frac{1}{2}+it)$ ($T = 10^5 \to 10^8$, $N_{\text{eff}} \in [1.54, 2.64]$, $\hat{\xi}: -0.342 \to -0.262$) and Haar $U(N)$ ($N = 4 \to 12$, $\hat{\xi}: -0.276 \to -0.179$), cutting out-of-sample KS error vs. Gumbel ($\xi=0$) by **`76.2%–79.2%`**.
  3. **Track B1 (`lsernau/grh-lean` Module-DAG Ollivier–Ricci Curvature) — SHELVED AS PRIMARY TRACK:**  
     Tripped our pre-registered `1.50x` enrichment falsifier (`0.92x` vs. degree centrality on all 794 modules; `1.10x` on the 219 `New/*` modules), though `CIC_200` beat `BPE_200` (`4.366` vs. `4.429` held-out bpc) and reading `New/Main.lean` revealed `star_inequality` is a Gram-determinant covolume sandwich.

## 3. Immediate Phase-1 Objectives on This System76 Pop!_OS + GPU Machine
1. Run `./setup_sys76_env.sh` (or inspect GPU/RAM with `nvidia-smi`, `free -h`, `lscpu`) to verify CUDA, Rust, `fpylll`/`flatter` lattice reduction tools, PyTorch/JAX CUDA, and `google-genai`.
2. **Phase 1A (`Droplet-LWE` Scale-Up):** Benchmark `Hetero-Droplet` and `Mod-Droplet` directly against `NoMod` (`arXiv:2510.02162`) and `facebookresearch/LWE-benchmarking` at full cryptographic dimensions ($n \in \{128, 256, 350, 512\}$, binary & sparse ternary secrets, progressive BKZ/`flatter` reduction).
3. **Phase 1B (`Zeta & Open GL(2) L-Function EVT Atlas`):** Scale GPU-batched Riemann–Siegel / Odlyzko–Schönhage and $U(N)$ ($N \le 64$) + $GL(2)$ modular-form/elliptic-curve $L$-functions (where GRH remains open!) to lock a quantitative finite-$N_{\text{eff}}$ Weibull-to-FHK crossover law.
