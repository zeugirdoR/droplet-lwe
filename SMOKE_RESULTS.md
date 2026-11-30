# Pre-Registered Smoke Test Results (`SMOKE_RESULTS.md`)

**Executed:** 2026-11-30  
**Protocol:** Locked in `PREREGISTRATION.md` prior to execution.  
**Reproducible Artifacts:** `results_smoke_a.json`, `results_smoke_a_ablation.json`, `results_smoke_b1.json`, `results_smoke_b2.json`.

## Summary Verdicts

1. **Smoke Test A (`Droplet-LWE` vs. `NoMod` Tukey):** **STRONG GO** (`+95.8 pp` over oracle-tuned `NoMod` at $h=16$; red-team ablation confirmed `0.0%` for unbounded Fisher WLS alone and `0.0%` for annealed homoscedastic Tukey alone vs. `75.0%` `Hetero-Droplet` and `95.8%` `Mod-Droplet`).
2. **Smoke Test B1 (`lsernau/grh-lean` Module-DAG Curvature & CIC):** **NO-GO / SHELVE AS PRIMARY TRACK** (`0.92x` vs. degree product on full 794-node graph; `1.10x` on 219-node `New/*` subgraph—both below the pre-registered `1.50x` bar, though `CIC_200` modestly beat `BPE_200` at `4.3663` vs. `4.4288` held-out bits/char).
3. **Smoke Test B2 (`Declustered Zeta & CUE Extreme Value Theory`):** **STRONG GO** (`+79.2%` and `+76.2%` out-of-sample KS error reduction over Gumbel at $T = 10^7, 10^8$ vs. `25%` bar; monotonic negative Weibull tail index $\hat{\xi} < 0$ across all 7 scales with all 95% CIs strictly below zero).
