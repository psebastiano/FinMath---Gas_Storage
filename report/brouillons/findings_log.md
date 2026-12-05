# Findings log (side experiments, not in `EXPERIMENTS`)

Outputs: `FinMath/results_explore/<name>/` (not committed). Numbers are on the test set (100 paths), in M EUR.

---

## 2026-12-04: Why SMod (r = 3) only partially fills the storage

**Question:** is the partial filling (mean peak ≈ 43 %) caused by risk aversion, as written in the report (4.2), or by a training failure?

**Test:** SMod with lower risk aversion, everything else the same as baseline.

| r | mean | std | CE (at own r) | mean peak fill |
|---|---|---|---|---|
| 3 (baseline, `01_smod`) | 0.471 | 0.477 | 0.136 | 0.43 |
| 1 (`smod_r1`) | 0.919 | 1.005 | 0.427 | 0.81 |
| 0.1 (`smod_r0.1`) | 0.969 | 1.441 | 0.870 | 1.00 |
| intrinsic | 0.994 | 1.438 | | 1.00 |
| LSMC | 1.128 | 1.356 | | |

**Result:** the fill grows steadily as r falls, so the report's interpretation (risk aversion) is confirmed.

**New finding:** at r = 0.1 (almost risk-neutral), SMod converges to the **intrinsic** strategy, not to LSMC:
- the same deterministic fill curve on all 100 paths;
- mean and std almost equal to intrinsic's;
- it does not react to price moves, so it misses LSMC's flexibility value (≈ +0.13 M EUR).

In the paper, SMod ≈ LSMC. To be investigated (see next entry).

---

## 2026-12-04: Why risk-neutral SMod stops at the intrinsic plan

**Diagnosis** (`smod_r0.1`, test rollout):
- 90 % of the network outputs are < 0.01 or > 0.99. The median output logit is 7.1, where the sigmoid slope is ≈ 0.001.
- A +10 % price shock changes the output by 0.0005, so the network does not react to price. Its flow is identical on all paths (std across paths 0 MWh).
- LSMC's flow differs between paths on 98 % of days (mean std across paths ≈ 1050 MWh).

**Explanation:** the seasonal plan gives a strong and consistent gradient. With lr = 0.05, the outputs are driven to the bang-bang extremes, the output sigmoid **saturates**, and its gradient vanishes. The weaker price-reaction signal can then no longer be learned.

**Fixes being tested** (all r = 0.1, 1000 epochs):
- `lr0.005`: 10× lower learning rate
- `lr0.005_b256`: plus batch 256 (less gradient noise)
- `lr0.005_fresh`: plus new simulated paths every batch
- `dev_lr0.005`: plus an extra input D = log(S_k / E[S_k]) / 0.3, the price deviation from its seasonal expectation

**Results** (r = 0.1, test set):

| Variant | mean | std | CE (r = 0.1) | flow std across paths |
|---|---|---|---|---|
| baseline (lr 0.05) | 0.969 | 1.441 | 0.870 | 0 MWh |
| `lr0.005` | 0.968 | 1.440 | 0.869 | 0.8 |
| `lr0.005_b256` | 0.969 | 1.442 | 0.870 | 10.6 |
| `lr0.005_fresh` | 0.968 | 1.440 | 0.869 | 0.6 |
| **`dev_lr0.005`** (input D) | **1.100** | 1.385 | **1.006** | **667** |
| intrinsic | 0.994 | 1.438 | 0.895 | |
| LSMC | 1.128 | 1.356 | 1.038 | ≈ 1050 |

Train set: `dev_lr0.005` 1.124 vs LSMC 1.154.

**Conclusion:** the learning rate, batch size and amount of data do not matter. The **input representation** does: with D, the network reacts to prices and nearly reaches LSMC. The saturation is a symptom, not the cause. The informative part of the price is its deviation from the usual level of that day, and `S / price_scale` (≈ 1 ± 0.3, not centred) hides it from the sigmoid layers. LSMC also standardises S per day before its regression.

D uses the model's E[S_k], which a real operator would not know exactly. Next test: standardise S per day with the mean and std of the **training paths** (as LSMC does), `Z = (S_k − mean_k) / std_k`, with lr 0.05 and 0.005.

---

## 2026-12-04: SFMod with larger forward premiums (does α = 0.5 overtake α = 0.1?)

SFMod, r = 10, test set. Forward priced at F = E[next month's spot] · exp(π τ / 365).

| π (per year) | α | mean | std | CE (r = 10) | spot part / fwd part |
|---|---|---|---|---|---|
| 0 (`02`, `03`) | 0.1 / 0.5 | 1.059 / 1.030 | 0.127 / 0.295 | 0.987 / 0.533 | −20.4 / +21.5 (α = 0.1) |
| 0.1 (`08`, `09`) | 0.1 / 0.5 | 1.157 / 1.123 | 0.141 / 0.195 | 1.059 / 0.904 | |
| 0.5 | 0.1 / 0.5 | 1.618 / 1.551 | 0.170 / 0.446 | 1.465 / 0.627 | −25.7 / +27.3 (α = 0.1) |
| 1.0 | 0.1 / 0.5 | 2.358 / **2.436** | 0.292 / 0.676 | 1.818 / 1.220 | −35.1 / +37.5 (α = 0.5) |
| LSMC | | 1.128 | 1.356 | −1.308 | |

**Result:** the mean rises with the premium for both α. At π = 1.0, α = 0.5 overtakes α = 0.1 in **mean**, with a higher std, which is the paper's pattern. So the paper's α ranking is consistent with forwards that earn a premium.

**Caveats:**
- The CE at r = 10 still prefers α = 0.1: the extra std of α = 0.5 costs more than its extra mean.
- π = 1.0 (≈ 8 % per month) is unrealistic. Our simulator reproduces the direction of the paper's α effect, not its size.

The storage fills completely in all runs (mean peak fill 1.00).

**Result of the clean fix** (r = 0.1): an extra input Z = (S_k − mean_k) / std_k, where mean_k and std_k are computed over the **training paths** on each day (Z = 0 on day 0, where all paths share S_0 and std = 0).

| Variant | train mean | test mean | test std | CE (r = 0.1) | flow std across paths |
|---|---|---|---|---|---|
| `Z_lr0.05` (default lr) | 1.143 | 1.104 | 1.408 | 1.007 | 768 MWh |
| `Z_lr0.005` | 1.126 | 1.104 | 1.377 | 1.012 | 727 MWh |
| LSMC | 1.154 | 1.128 | 1.356 | 1.038 | ≈ 1050 |

**Conclusion:** with a per-day standardised spot input, the risk-neutral network nearly reaches LSMC (train 1.143 vs 1.154, test 1.104 vs 1.128), at the paper's default learning rate. No model knowledge is needed: the statistics come from the training data, the same normalisation LSMC uses. The paper only says "network inputs normalized", so this is a valid reading of it.

Open question: does this change the r = 3 SMod and the SFMod results? It would require adding "Z" to `build_features` and rerunning all experiments.

---

## 2026-12-05: SFMod with standardised inputs (Z for spot, ZF for forward), and at low r

Test set (100 paths), M EUR. "v1" = the original runs without Z.

| α | π | r | v1 mean / std | with Z: mean / std | CE with Z |
|---|---|---|---|---|---|
| 0.1 | 0 | 10 | 1.059 / 0.127 | 1.070 / 0.142 | 0.951 |
| 0.5 | 0 | 10 | 1.030 / 0.295 | 1.033 / 0.464 | 0.483 |
| 0.1 | 0.1 | 10 | 1.157 / 0.141 | 1.158 / 0.150 | 1.052 |
| 0.5 | 0.1 | 10 | 1.123 / 0.195 | 1.177 / 0.336 | 0.602 |
| 0.1 | 0 | 1 | | 1.158 / 0.457 | 1.055 (LSMC 0.312) |
| 0.5 | 0 | 1 | | 1.143 / 0.504 | 1.008 |
| 0.1 | 0 | 0.1 | | 1.485 / 3.032 | 1.046 (LSMC 1.038) |
| 0.5 | 0 | 0.1 | | 1.519 / 3.255 | 1.003 |

**Check on 10 000 fresh simulated paths** (saved models, no retraining), because a mean of 1.5 with fair forwards (π = 0) is suspicious:

| | train (900) | test (100) | fresh (10 000) ± s.e. |
|---|---|---|---|
| α 0.1, r 0.1 | 1.748 | 1.485 | 1.077 ± 0.030 |
| α 0.5, r 0.1 | 1.797 | 1.519 | 1.072 ± 0.036 |
| α 0.1, r 1 | 1.188 | 1.158 | 1.108 ± 0.005 |
| α 0.5, r 1 | 1.171 | 1.143 | 1.097 ± 0.005 |
| LSMC | 1.154 | 1.128 | 1.092 ± 0.013 |

**Conclusions:**
1. Z barely changes SFMod at r = 10. The fix matters mainly for SMod.
2. At r = 0.1, SFMod takes large speculative forward positions that overfit the 900 training paths. Out of sample, they are worth nothing, as fair forwards should be. **No bug.**
3. With fair forwards, a lower r does not create an α effect: both α values end at LSMC's level. The paper's strong α effect is therefore most likely due to its forward data (a premium), not to the scale of r alone.
4. **100 test paths are too few** to compare the means of risky strategies (s.e. ≈ 0.3 at std 3). Proposal for v2: also evaluate on 10 000 fresh simulated paths.

---

## 2026-12-05: The α cap never binds in v1; with a cumulative cap, α matters

**Question:** why does α not change SFMod in our runs, while in the paper α = 0.5 earns much more than α = 0.1?

**Diagnosis of the v1 models** (`02_sfmod_a0.1`, `03_sfmod_a0.5`, test set): our rollout caps each daily forward trade, |h_f| ≤ α c / n_next (the paper's eq. 16 read literally). Trades accumulate over the ~29 trading days before delivery, so the monthly position can reach about 3 c (α = 0.1) or 15 c (α = 0.5).
- The network sells about 0.8 to 0.9 c per month while the storage is full. This is a rolling front-month hedge of the stored gas.
- The trades use on average 20 % of the cap (α = 0.1) and 4 % of it (α = 0.5). No trade ever exceeds 90 % of the cap.
- So α is not a constraint at all: both models reach the same hedge. α = 0.5 only maps the output onto a 5× wider range, which makes the positions noisier (higher std).

The paper says eq. (16) "ensures that the maximally traded amount can be stored". This is only true for a cap on the **total** position per delivery month (|d_j| n ≤ α c). `ModelConfig.fwd_cap = "cumulative"` existed but was never implemented in `rollout`.

**Test:** cumulative cap, where the network output sets the total position for next month in [−α c/n, α c/n]. Settings: π = 0, r = 10, batch 64. Outputs in `results_explore/sfmod_a*_cum`.

| α | cap | train mean | test mean | test std | CE (r = 10) | peak fill |
|---|---|---|---|---|---|---|
| 0.1 | cumulative | 0.373 | 0.360 | 0.191 | 0.225 | 0.39 |
| 0.5 | cumulative | 1.058 | 1.055 | 0.298 | 0.717 | 1.00 |
| 1.0 | cumulative | 1.069 | 1.047 | 0.287 | 0.743 | 1.00 |
| 0.1 | per-trade (v1) | 1.055 | 1.059 | 0.127 | 0.987 | 1.00 |
| 0.5 | per-trade (v1) | 1.046 | 1.030 | 0.295 | 0.533 | 1.00 |
| LSMC | | 1.154 | 1.128 | 1.356 | −1.308 | |

**Result:** with the cumulative cap, α matters, in the paper's direction.
- At α = 0.1, only 10 % of the storage can be hedged. At r = 10, the network then fills only 39 % of the storage, and the mean drops to 0.36.
- At α = 0.5, the mean is 1.06 with a higher std, which is the paper's pattern (higher α → higher mean and higher std).
- Above 0.5, the effect saturates (α = 1.0 ≈ α = 0.5).

**Remaining gap:** the level. With fair forwards, the forward P&L is zero in expectation, so SFMod cannot exceed the storage value (LSMC ≈ 1.1, perfect foresight 1.88). The paper's SFMod mean (4.4 to 5.7 M CHF) is 3 to 4 times its LSMC (1.45), and the paper says its P&L "originates mostly from forward trading". This points to a positive expected forward return in the Axpo data (a premium or drift), which our π experiments mimic.

**Side note:** under the cumulative cap, the std at α ≥ 0.5 (0.29) is higher than for the per-trade α = 0.1 model (0.13). A possible reason is that the per-trade parametrisation can adjust the position in small daily steps.

---

## 2026-12-05: Can a forward premium reproduce the paper's SFMod numbers?

The paper reports million CHF from Axpo's data, so only ratios can be compared. In the paper: SFMod α = 0.1 ≈ 3.1 × LSMC, α = 0.5 ≈ 3.9 × LSMC (ratio α0.5/α0.1 = 1.28), and the SFMod std ≈ 2.3 to 2.6 × the LSMC std. Our test LSMC: mean 1.128, std 1.356. All runs: r = 10, test set. Outputs in `results_explore/sfmod_a*_{cum,per}_prem*`.

**Cumulative cap** (`sfmod_a*_cum_prem*`):

| π | α 0.1 mean (× LSMC) / std / fill | α 0.5 mean (× LSMC) / std | α0.5/α0.1 |
|---|---|---|---|
| 0 | 0.36 (0.32) / 0.19 / 0.39 | 1.06 (0.94) / 0.30 | 2.9 |
| 0.5 | 0.48 (0.42) / 0.21 / 0.34 | 1.66 (1.47) / 0.37 | 3.5 |
| 1 | 0.64 (0.57) / 0.18 / 0.29 | 2.57 (2.28) / 0.45 | 4.0 |
| 2 | 1.06 (0.94) / 0.18 / 0.25 | 4.83 (4.28) / 0.55 | 4.5 |

**Per-trade cap** (`sfmod_a*_per_prem*`; π ≤ 1 from the earlier entry):

| π | α 0.1 mean (× LSMC) / std | α 0.5 mean (× LSMC) / std | α0.5/α0.1 |
|---|---|---|---|
| 0.5 | 1.62 (1.43) / 0.17 | 1.55 (1.37) / 0.45 | 0.96 |
| 1 | 2.36 (2.09) / 0.29 | 2.44 (2.16) / 0.68 | 1.03 |
| 1.5 | **3.52 (3.12)** / 0.34 | **4.05 (3.59)** / 0.71 | **1.15** |
| 2 | 9.60 (8.5) / 1.46 | 28.7 (25.5) / 7.31 | 3.0 |
| 3 | 18.7 (16.5) / 2.44 | 89.2 (79) / 17.2 | 4.8 |

**Results:**
- The cumulative cap cannot match the paper. Premium income scales with the allowed volume, so α0.5/α0.1 is 3 to 4.5, far above 1.28.
- The per-trade cap with π ≈ 1.5 matches the paper's **means**: 3.1× and 3.6× LSMC, ratio 1.15 (paper: 3.1×, 3.9×, 1.28). Above π ≈ 1.5, it becomes worth selling at the cap, and the P&L explodes (forward cash flows of 100 to 700 M EUR).
- π = 1.5 per year is not realistic: forwards are priced 6 % to 28 % above the expected spot, depending on time to delivery.
- **The std does not match:** ours is 0.3 to 0.5 × LSMC's std at π = 1.5, while the paper's is 2.3 to 2.6 ×. In our simulator, the forward tracks next month's average spot almost exactly, so selling at a premium is almost riskless. In the paper's data, forward trading is clearly risky. This suggests forwards that move partly independently of the spot (basis noise), which our one-factor model cannot produce.

**Conclusion:** the paper's α effect needs (1) a loose cap (per-trade reading) and (2) forwards with a large positive expected return relative to the later spot, plus (3) extra noise between the forward and the spot to explain the high std. Our simulator lacks (2) and (3) by construction (fair, one-factor forwards). This is a data difference, not an implementation error.

---

## 2026-12-05: Final run (v2) — Z / ZF inputs, 10 000 fresh evaluation paths

The v1 state is at git tag `v1-before-normalisation`, with its results in `results_v1/`. In v2:
- the inputs Z / ZF are part of `build_features`;
- `fwd_cap="cumulative"` is implemented;
- every model is also evaluated on 10 000 freshly simulated paths ("fresh"; training is still on the paper's 900 paths).

Results in `results/`. Fresh paths, M EUR. On the baseline market, LSMC on the fresh paths: mean 1.124, std 1.278; intrinsic: 1.043, 1.371.

| Experiment | r | fresh mean | std | CE (own r) | LSMC CE | peak fill | v1 test mean |
|---|---|---|---|---|---|---|---|
| 01 smod | 3 | 0.556 | 0.480 | 0.209 | −0.600 | 0.57 | 0.471 |
| 04 smod_day | 3 | 0.570 | 0.526 | 0.201 | −0.600 | 0.58 | 0.505 |
| 05 smod_b128 | 3 | 0.528 | 0.468 | 0.215 | −0.600 | 0.52 | 0.516 |
| 07 smod_b256 | 3 | 0.530 | 0.461 | 0.221 | −0.600 | 0.53 | 0.513 |
| 06 smod_hivol (LSMC 1.638) | 3 | 0.387 | 0.435 | 0.157 | −2.400 | 0.29 | 0.345 |
| 10 smod_r1 | 1 | 0.964 | 0.940 | 0.547 | 0.403 | 0.90 | (0.919, side run) |
| 11 smod_r0.1 | 0.1 | **1.117** | 1.313 | 1.032 | 1.043 | 0.99 | (0.969, side run) |
| 02 sfmod_a0.1 | 10 | 1.067 | 0.125 | 0.971 | −2.120 | 1.00 | 1.059 |
| 03 sfmod_a0.5 | 10 | 1.032 | 0.273 | 0.618 | −2.120 | 1.00 | 1.030 |
| 08 sfmod_a0.1_prem (π 0.1) | 10 | 1.152 | 0.141 | 1.038 | −2.120 | 1.00 | 1.157 |
| 09 sfmod_a0.5_prem (π 0.1) | 10 | 1.115 | 0.212 | 0.926 | −2.120 | 1.00 | 1.123 |
| 12 sfmod_a0.1_cum | 10 | 0.422 | 0.209 | −0.010 | −2.120 | 0.44 | |
| 13 sfmod_a0.5_cum | 10 | 1.062 | 0.286 | 0.632 | −2.120 | 1.00 | |
| 14 sfmod_a0.1_prem1.5 | 10 | 3.743 | 0.412 | −4.098 | −2.120 | 1.00 | |
| 15 sfmod_a0.5_prem1.5 | 10 | 3.612 | 0.432 | −6.772 | −2.120 | 1.00 | |

(The LSMC CE for the premium markets is evaluated on their own market; the values above are for the baseline market.)

**Findings:**
- **Risk-neutral SMod = LSMC** (1.117 vs 1.124 on 10 000 paths). The input fix works in the final code.
- SMod at r = 3 gains from Z: 0.47 → 0.56, with peak fill 0.43 → 0.57. It still fills only partly, because r = 3 on a P&L in millions is strongly risk-averse.
- SFMod is unchanged by Z / ZF. The per-trade cap gives no α effect; the cumulative cap gives the paper's direction (0.42 → 1.06).
- **π = 1.5:** both α values reach about 3.3 × LSMC, but the α ranking from the side runs (3.1× / 3.6×) did not survive. That regime is not robust.
- **CE on 10 000 paths and rare extreme paths:** with r = 10, the CE is dominated by the worst path. At π = 1.5, all 900 training paths give more than +1.9, but 6 of the 10 000 fresh paths are negative (worst −5.0 for α = 0.1, −7.7 for α = 0.5). That gives CE ≈ −5 + log(10 000)/10 ≈ −4.1. The network never saw such extreme paths in training. The test and fresh means agree, but CEs at high r on large samples must be read with care.
