# Side experiments (investigation, not part of the final run)

These runs were made while investigating the differences from the paper. The dated log with
all tables and conclusions is `report/brouillons/findings_log.md`. The final results are in `results/`, the earlier runs in `results_previous/`.

**All runs here except `pi1.5_seeds/` use the v1 code** (git tag `v1-before-normalisation`). The scripts in `scripts/`
change it at runtime: they add the Z / ZF inputs or swap in the cumulative-cap rollout.
Both features are now part of `src/` (v2). The scripts are kept to document what was run;
they are not maintained and do not run on the v2 code.

Unless noted, the numbers are on the 100 test paths, in M EUR, and r = 3 for SMod, r = 10 for SFMod.
Each folder has the same files as in `results/` (without `policy.pt`).

| Folders | Script | Question |
|---|---|---|
| `smod_r1`, `smod_r0.1` | `explore.py` | Is SMod's partial filling caused by risk aversion? (yes) |
| `sfmod_a*_prem0.5`, `sfmod_a*_prem1.0` | `explore.py` | Does α = 0.5 overtake α = 0.1 with a larger forward premium? |
| `smod_r0.1_lr0.005*`, `smod_r0.1_dev_lr0.005` | `explore2.py` | Why does risk-neutral SMod stop at the intrinsic plan? (lr, batch, fresh paths: no effect; extra price-deviation input: fixes it) |
| `smod_r0.1_Z_lr*` | `explore3.py` | The clean fix: spot standardised per day over the training paths (Z) |
| `sfmod_a*_prem{0,0.1}_Z` | `explore4.py` | Does Z / ZF change SFMod? (barely) |
| `sfmod_a*_prem0_Z_r{1,0.1}` | `explore5.py` | SFMod with Z at a lower risk aversion; `fresh_eval.py` checks these on 10 000 fresh paths |
| `sfmod_a{0.1,0.5,1}_cum` | `explore6.py` | Cumulative forward cap (total position per month ≤ α·c); `cap_diag.py` shows that the per-trade cap never binds |
| `sfmod_a*_cum_prem*` | `explore7.py` | Cumulative cap + forward premium |
| `sfmod_a*_per_prem{1.5,2,3}` | `explore8.py` | Per-trade cap + large premium: matching the paper's SFMod means |
| `pi1.5_seeds/` | `seeds.py` | π = 1.5: does the α ranking depend on the inputs or on the training seed? (the seed; **runs on the v2 code**) |

`diag_r01.py` is the saturation diagnosis of the risk-neutral SMod (output distribution and price sensitivity).
