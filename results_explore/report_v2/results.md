# Numbers computed for the v2 report (final trained models in results/, test set, 1000 paths)

Scripts in `scripts/` (run from the FinMath root with `PYTHONPATH=src .venv/Scripts/python <script> [out.png]`).
They reload the trained policies; nothing is retrained or written into results/.

## Per-trade cap utilisation |h_k^F| / (alpha c / n_{j+1})  (Table "constraint_utilization")
Scripts: `cap_util_final.py` (pi = 0), `cap_util_prem.py` (pi = 1.5)

| run | max | mean | max buy | max sell | trades > 90% cap | last trading day |
|---|---|---|---|---|---|---|
| 02 sfmod_a0.1 | 48.5% | 19.6% | 14.6% | 48.5% | 0 | 291 |
| 03 sfmod_a0.5 | 10.1% | 4.1% | 4.9% | 10.1% | 0 | 291 |
| 14 sfmod_a0.1_prem1.5 | 52.4% | 29.2% | 0 | 52.4% | 0 | 291 |
| 15 sfmod_a0.5_prem1.5 | 15.8% | 6.7% | 0 | 15.8% | 0 | 291 |

## End-of-month open forward position for next month (mean over paths, share of c), months 0..11
Scripts: `sfmod_hedge_plot.py`, `sfmod_prem_hedge_plot.py`, `sfmod_cum_hedge_plot.py`

| run | positions | 5% quantile (min over days) |
|---|---|---|
| 02 sfmod_a0.1 | 0.27, 0.196, -0.157, -0.286, -0.885, -0.901, -0.934, -0.939, -0.793, -0.35, 0, 0 | -1.126 |
| 03 sfmod_a0.5 | 0.434, 0.594, 0.133, 0.039, -0.63, -0.86, -0.952, -0.763, -0.908, -0.567, 0, 0 | -1.139 |
| 14 sfmod_a0.1_prem1.5 | -0.166, -0.551, -0.925, -1.026, -1.086, -1.057, -1.132, -0.84, -1.045, -0.69, 0, 0 | -1.283 |
| 15 sfmod_a0.5_prem1.5 | -0.191, -0.262, -1.006, -1.453, -1.455, -1.465, -1.317, -0.444, -1.115, -1.029, 0, 0 | -1.644 |
| 12 sfmod_a0.1_cum | 0.093, 0.025, 0.097, -0.071, -0.1, -0.1, -0.099, -0.1, -0.097, -0.05, 0, 0 | -0.100 |
| 13 sfmod_a0.5_cum | 0.332, 0.179, 0.066, -0.196, -0.498, -0.5, -0.5, -0.5, -0.486, -0.367, 0, 0 | -0.500 |

Observations: with pi = 1.5 the storage is full from ~day 90 (vs ~day 150 without premium);
cumulative alpha = 0.1 fills the storage only to ~0.3c.

## Cumulative cap + premium pi = 1.5 (results/16, 17; trained 2026-12-08, log: logs/train_cum_prem1.5.log)

| run | test mean | std | CE (r=10) | ratio to LSMC | peak fill |
|---|---|---|---|---|---|
| 16 sfmod_a0.1_cum_prem1.5 | 0.847 | 0.214 | 0.687 | 0.75 | 0.33 |
| 17 sfmod_a0.5_cum_prem1.5 | 3.588 | 0.450 | 2.573 | 3.20 | 1.00 |

End-of-month positions (script `sfmod_cum_compare_plot.py`, figure `figures/sfmod_cum_compare.png`, log `logs/cum_compare.log`):
- 16: -0.097, then -0.1 in every month 1..9 (at the cap from month 0, also while the storage is empty); storage max ~0.33c
- 17: -0.033, then -0.497..-0.5 in months 1..9; storage max 1.0c, filled earlier than without premium

## Forward premium (market.py:243)
F = E[mean spot next month] * exp(pi * (n_j - k) / 365); tau <= 31 days -> for pi = 1.5 at most ~13.6% above expected spot.

## Figures produced (report/brouillons/v2/new_figures/)
- sfmod_hedge.png, sfmod_prem_hedge.png (no longer used), sfmod_hedge_compare.png, sfmod_cum_hedge.png
- sfmod_a0.5_results.png = copy of results/03_sfmod_a0.5/results.png

## Summary box plot (report Fig. in Section 4.6)
Script `scripts/summary_boxplot.py`, figure `figures/summary_boxplot.png` (copied to report/brouillons/v2/new_figures/), log `logs/summary_boxplot.log`.
Test means reproduce Table "baseline_results" exactly (LSMC 1.122 ... cumulative a0.5 pi1.5 3.588).

## Seed study (stopped 2026-12-08, dropped from the report)
`scripts/seed_study.py` + `run_seed_study.sh`; only partial runs in `seeds/` (B_a0.1_s1..s4 started, none finished). Section 4.4.5 removed.
