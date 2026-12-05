# Recap: from the first results to the final run (for the report update)

Gab, this note sums up what changed in the results and why, so you can update Section 4. All numbers are in **M EUR**. The paper reports M CHF on Axpo's data, so only patterns and ratios relative to LSMC are comparable.

Where things are:
- **Final results:** `results/` (15 experiments, 10 000 paths: 9000 train / 1000 test)
- **Earlier runs:** `results_previous/v1_before_normalisation/` (git tag `v1-before-normalisation`) and `results_previous/v2_900_train_paths/` (with the fixes, paper's 900 / 100 split)
- **Side experiments:** `results_explore/` (see its README)
- **Dated log with every table:** `report/brouillons/findings_log.md`

**Which run each number comes from.** Many numbers below come from the investigation, not from the final run. Each one is labelled:
- **[v1]**: the first run (1000 paths, 900 train / 100 test, spot input not standardised);
- **[side run]**: a side experiment, on the same 900 / 100 data (see `results_explore/`);
- **[final]**: the final run in `results/` (10 000 paths, 9000 train / 1000 test, with Z / ZF), test set.

Where a finding was made on an earlier run, the corresponding [final] value is given next to it when we have it. Use the [final] values in the report's result tables. The [v1] and [side run] values are for the "how we found it" part.

---

## 1. Starting point

| Model | [v1] mean / std (100 test paths) | [final] mean / std (1000 test paths) | Paper (M CHF) |
|---|---|---|---|
| SMod, r = 3 | 0.471 / 0.477 | 0.456 / 0.410 | 1.437 / 1.019, ≈ LSMC |
| SFMod α = 0.1, r = 10 | 1.059 / 0.127 | 1.051 / 0.183 | 4.43 / 2.53 |
| SFMod α = 0.5, r = 10 | 1.030 / 0.295 | 1.026 / 0.404 | 5.66 / 2.84 |
| LSMC | 1.128 / 1.356 | 1.122 / 1.290 | 1.448 / 1.110 |

In v1, there were two gaps with the paper:
- **SMod** earned only about half of LSMC.
- **SFMod** showed no effect of α.

---

## 2. Implementation issues found and fixed

These three points belong in the report, e.g. as a subsection "Implementation issues and their resolution".

### 2.1 Loss overflow → stable loss (already in the report)

- **Problem:** the paper's −mean U(W), with U(x) = (1 − e^{−rx})/r, overflows in float32 for losses on large P&L.
- **Fix:** we minimise (logsumexp(−rW) − log B)/r = −CE on the batch. It has the same optimal strategy. Section "Numerically Stable Loss Function" and Appendices A/B are already written.

### 2.2 Input normalisation (the important one)

| Step | What we did | Result |
|---|---|---|
| Question | Is SMod's partial filling (peak fill 43% [v1]) caused by risk aversion or by a training failure? | Lower r gives more filling: r = 1 → 81%, r = 0.1 → 100% [side run]. So it's risk aversion, as the report says. [final]: r = 3 / 1 / 0.1 → 48% / 84% / 100%. |
| Then | But at r = 0.1, SMod equalled the **intrinsic** strategy, not LSMC [side run]: mean 0.969 vs intrinsic 0.994 and LSMC 1.128. | Same plan on every path: the network ignored the price. |
| Diagnosis | Looked at the network outputs [side run] | 90% of the outputs were at 0 or 1 (saturated sigmoid). A +10% price shock changed the output by 0.0005. |
| Tried | Lower learning rate, bigger batch, fresh paths every batch [side runs] | No effect: means 0.968 to 0.969. |
| Root cause | The spot input was S / mean(S) ≈ 1 ± 0.3: not centred. | The price deviation, the informative part, was invisible to the network. |
| **Fix** | New input **Z = (S_k − mean_k) / std_k**, with mean and std per day over the **training paths** (as LSMC standardises S per day). **ZF** is the same for the forward. Z = 0 on day 0, where all paths start at S_0. | Risk-neutral SMod now reaches LSMC: train 1.143 vs 1.154 [side run]; **1.104 vs 1.122 [final]**. |

The paper only says the inputs are "normalized", so this is a legitimate reading of it.

### 2.3 Forward cap α: never binding

- **Our cap:** we implemented eq. (16) literally. Each **daily** forward trade is capped, |h_k| ≤ α·c / (days in the delivery month).
- **Why it never binds:** trades add up over the ~29 trading days before delivery. At α = 0.1, the monthly position can reach about **3·c**; at α = 0.5, about **15·c**.
- **What the network actually does:** it sells about 0.8–0.9·c per month while the storage is full ([v1] and [final] alike). This is a rolling front-month hedge of the stored gas.
  - No trade ever reaches 90% of the cap.
  - The largest trade uses 48% of the cap at α = 0.1 and 10% at α = 0.5 [final].
  - On average, the trades use 20% of the cap at α = 0.1 and 4% at α = 0.5 ([v1] and [final] alike).
  - So α = 0.1 and α = 0.5 are in practice the same model. α = 0.5 only maps the network output onto a 5× wider range, which makes it noisier (higher std).
- **The other reading:** the paper justifies (16) by saying it "ensures that the maximally traded amount can be stored". That only holds for a cap on the **total** position per delivery month (≤ α·c). We implemented this as `fwd_cap="cumulative"` and kept per-trade as the default (the literal reading).

---

## 3. SFMod vs the paper: what explains the α effect

1. **Our forwards are "fair".** F_k = E[average spot of next month | day k], so forward trades earn zero on average and can only hedge.
   - This also bounds SFMod's mean by the storage value (≈ LSMC).
   - The paper's SFMod earns **3–4 × its LSMC** (paper numbers), and its P&L "originates mostly from forward trading".
   - So the Axpo forwards must have a positive expected return relative to the later spot.
2. **Forward premium π** (F priced at E[spot] · e^{π τ/365}):
   - with the per-trade cap, the mean rises with π [side runs]. For example, α = 0.1: 1.06 / 1.16 / 1.62 / 2.36 at π = 0 / 0.1 / 0.5 / 1. [final], π = 0.1: 1.12;
   - only at π ≈ 1.5 per year does SFMod reach about 3 × LSMC, the paper's order of magnitude (final run: α = 0.1 → 3.39, α = 0.5 → 3.72, LSMC 1.12). That means forwards priced 6–28% above the expected spot, which is not realistic.
   - At π = 1.5, α = 0.5 usually has the higher mean, but this **depends on the training seed** (see the seed study below).
   - In the training objective (CE), α = 0.5 is worse in every run, although it can do everything α = 0.1 can. Its output is mapped onto a 5× wider range, so it is harder to train, not better.
   - The network then sells forwards worth 9 to 13 × the capacity over the year [side runs, seed study]: it harvests the premium, which is no longer storage trading.
3. **The cumulative cap reproduces the paper's direction for α** (0.35 → 1.05, see §4):
   - With α = 0.1, only 10% of the gas can be hedged, so at r = 10 the network fills only 33% of the storage.
   - The same direction appeared in the side run: 0.36 → 1.06, fill 39% [side run].
   - Combined with a premium, the α gap becomes far too large: α0.5/α0.1 = 3 to 4.5, instead of the paper's 1.28 [side runs, π = 0.5 to 2; not in the final run].
4. **The std doesn't match either:**
   - ours is far below LSMC's std (e.g. 0.18 and 0.40 vs 1.29 [final]);
   - in the paper, SFMod's std is about 2.5 × LSMC's;
   - in our one-factor simulator, the forward follows the spot closely, so forward trading is almost riskless. In the Axpo data, it clearly is not.
5. **Lower r doesn't create an α effect** with fair forwards [side runs at r = 1 and 0.1; not in the final run].
   - A test mean of 1.5 at r = 0.1 looked like a bug [side run]. On 10 000 new paths it was 1.07: overfitting, not a bug.
   - This is why the final runs use **10 000 paths: 9000 for training, 1000 for testing** (instead of the paper's 900 / 100).

### Seed study at π = 1.5 (`results_explore/pi1.5_seeds/`) [side runs]

In the first π = 1.5 run, α = 0.5 was ahead of α = 0.1 at π = 1.5; in a later run with the Z / ZF inputs, the order flipped. To check, we used the 900 / 100 setup, both input sets, both α values and training seeds 0, 1, 2. Test means:

| | v1 inputs (no Z) | v2 inputs (with Z / ZF) | training objective (CE) |
|---|---|---|---|
| α = 0.1 | 3.52 / 3.60 / 3.49 | 3.75 / 3.61 / 3.65 | 2.1 to 2.8 |
| α = 0.5 | 4.05 / 3.84 / 4.22 | 3.61 / 4.78 / 3.99 | −0.3 to 2.4 |

- **The flip was seed luck.** On average, α = 0.5 has the higher mean with both input sets.
- **α = 0.5 is less stable, and worse in what training optimises** (the CE), in all 6 runs.
- **This is an optimisation shortfall.** With the per-trade cap, α = 0.5 can do everything α = 0.1 can, so its best strategy is at least as good. It is harder to train, because its output covers a 5× wider range.
- **For the report:** at π = 1.5, the mean ranking of α depends on the seed and must not be read as an α effect.

**Conclusion for the report:** SMod reproduces the paper. SFMod reproduces the hedging behaviour and the very high CE. The paper's strong α effect needs forwards with a large expected profit and extra forward-vs-spot noise, which our simulator doesn't have by construction. **This is a data difference, not an implementation error.**

---

## 4. Final results (`results/`)

**Data: 10 000 simulated paths per market, 9000 for training (networks and LSMC), 1000 for testing.** All numbers below are on the **test set**. On the baseline market, LSMC has mean 1.122 / std 1.290 (train 1.112), and intrinsic 1.030 / 1.367. With 9000 training paths, train and test means agree to within about 0.01: no overfitting.

| # | Experiment | r | mean | std | CE (own r) | LSMC CE (same r) | peak fill |
|---|---|---|---|---|---|---|---|
| 01 | smod | 3 | 0.456 | 0.410 | 0.227 | −0.613 | 0.48 |
| 04 | smod_day (one net per day) | 3 | 0.461 | 0.431 | 0.220 | −0.613 | 0.47 |
| 05 | smod_b128 | 3 | 0.418 | 0.373 | 0.225 | −0.613 | 0.44 |
| 07 | smod_b256 | 3 | 0.459 | 0.404 | 0.228 | −0.613 | 0.48 |
| 06 | smod_hivol (vol 0.05; LSMC mean 1.679) | 3 | 0.313 | 0.362 | 0.150 | −2.314 | 0.25 |
| 10 | smod_r1 | 1 | 0.886 | 0.834 | 0.552 | 0.386 | 0.84 |
| 11 | **smod_r0.1** | 0.1 | **1.104** | 1.283 | 1.023 | 1.040 | 1.00 |
| 02 | sfmod_a0.1 | 10 | 1.051 | 0.183 | **0.864** | −1.726 | 1.00 |
| 03 | sfmod_a0.5 | 10 | 1.026 | 0.404 | 0.322 | −1.726 | 1.00 |
| 08 | sfmod_a0.1_prem (π = 0.1) | 10 | 1.120 | 0.177 | 0.954 | | 1.00 |
| 09 | sfmod_a0.5_prem (π = 0.1) | 10 | 1.111 | 0.350 | 0.485 | | 1.00 |
| 12 | sfmod_a0.1_cum | 10 | 0.346 | 0.170 | 0.231 | −1.726 | 0.33 |
| 13 | sfmod_a0.5_cum | 10 | 1.052 | 0.292 | 0.533 | −1.726 | 1.00 |
| 14 | sfmod_a0.1_prem1.5 | 10 | 3.389 | 0.279 | 2.266 | | 1.00 |
| 15 | sfmod_a0.5_prem1.5 | 10 | 3.717 | 0.735 | −0.189 | | 1.00 |

How to read the table:
- **SMod reaches LSMC when risk-neutral** (r = 0.1: 1.104 vs 1.122). At r = 3, it trades mean for safety: it fills only about half of the storage, but has the best CE.
- **The SMod variants** (batch size, one net per day) are all within 0.42–0.46. The architecture and the batch size don't matter.
- **SFMod with the per-trade cap:** α = 0.1 and α = 0.5 have about the same mean; α = 0.5 only has a higher std. SFMod has by far the best CE.
- **Cumulative cap:** α matters (0.35 → 1.05), in the paper's direction.
- **Training noise:** retraining the same experiment on another data set or seed moves the SMod r = 3 mean by up to about 0.1 (0.46 here, 0.56 in the 900-path run). Only differences larger than that are meaningful.

### What changed from v1 to the final run

| | v1 (900 / 100, no Z) | final (9000 / 1000, with Z) |
|---|---|---|
| SMod r = 3: mean / peak fill | 0.471 / 0.43 | 0.456 / 0.48 |
| SMod r = 0.1 | 0.969 = intrinsic | **1.104 ≈ LSMC 1.122** |
| SFMod α = 0.1 / α = 0.5 | 1.059 / 1.030 | 1.051 / 1.026 |

### Suggested report changes

1. Section 4.1:
   - add Z/ZF to the list of inputs;
   - change the data to 10 000 paths, split 9000 / 1000, and say why: 100 test paths are too few, and 900 training paths overfit at low r.
2. New subsection "Implementation issues and their resolution": §2 of this note, with the v1-vs-final table.
3. Section 4.2, SMod:
   - use the final numbers;
   - add the r-sensitivity (r = 3 / 1 / 0.1: fill 0.48 / 0.84 / 1.00), with r = 0.1 ≈ LSMC;
   - figures: `results/01_smod/results.png` and `results/11_smod_r0.1/results.png`.
4. Section 4.3, SFMod:
   - the hedging interpretation stays;
   - add the cap-binding analysis (§2.3);
   - add the cumulative-cap results (12, 13);
   - present the premium discussion as in §3 (π = 0.1 table plus the π = 1.5 check, with the seed caveat).
5. Section 4.4: the batch-size, one-net-per-day and high-volatility variants, with the final numbers.
6. Figure paths changed: there are now 4 markets (`comparison_market0..3.png`), and the report's figures still point to the v1 files.

---

## 5. Using the repo for the report

- **Get it:** `git pull`. The README explains how to install and run, but nothing needs to be rerun: all numbers and figures are committed.
- **Numbers for the tables:** `results/NN_<name>/stats.json`.
  - For the model and the benchmarks, on `train` and `test`: `mean`, `median`, `std`, `CE` (at the experiment's own r).
  - Also `mean_peak_fill`.
  - Everything in one file: `results/all_stats.json`.
- **Figures:**
  - `results/NN_<name>/results.png`: storage levels, training loss, P&L histograms;
  - `results/NN_<name>/market.png`;
  - `results/comparison_market<i>.png`: all models on the same market (market 0 = baseline; the plot titles name the other markets).
  - On Overleaf, upload them under the same path (`results/...`), so that the `\includegraphics` paths stay the same.
- **Earlier runs (for the v1-vs-final table):** `results_previous/`.
- **Experiment definitions:** `src/gas_storage/experiments.py`. The folders are numbered in its order, and each `config.json` holds the full settings.
- **Draft LaTeX:** `report/brouillons/latex_work/main.tex` already contains the stable-loss section and Appendices A/B, but still with the v1 numbers and figures.
- **Open notation questions:** `report/brouillons/notation_to_discuss.md`.
