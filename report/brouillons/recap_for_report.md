# Recap: from the first results to the final run (for the report update)

Gab, this note sums up what changed in the results and why, so you can update Section 4. All numbers are in **M EUR**. The paper reports M CHF on Axpo's data, so only patterns and ratios relative to LSMC are comparable.

Where things are:
- **Final results (v2):** `results/` (15 experiments)
- **First results (v1):** `results_v1/` (git tag `v1-before-normalisation`)
- **Side experiments:** `results_explore/` (see its README)
- **Dated log with every table:** `report/brouillons/findings_log.md`

---

## 1. Starting point (v1)

| Model (test set, 100 paths) | mean | std | Paper (M CHF) |
|---|---|---|---|
| SMod, r = 3 | 0.471 | 0.477 | 1.437 / 1.019, ≈ LSMC |
| SFMod α = 0.1, r = 10 | 1.059 | 0.127 | 4.43 / 2.53 |
| SFMod α = 0.5, r = 10 | 1.030 | 0.295 | 5.66 / 2.84 |
| LSMC | 1.128 | 1.356 | 1.448 / 1.110 |

There were two gaps with the paper:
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
| Question | Is SMod's partial filling (43%) caused by risk aversion or by a training failure? | Lower r gives more filling (r = 1 → 81%, r = 0.1 → 100%), so it's risk aversion, as the report says. |
| Then | But at r = 0.1, SMod equalled the **intrinsic** strategy, not LSMC. | Same plan on every path: the network ignored the price. |
| Diagnosis | Looked at the network outputs | 90% of the outputs were at 0 or 1 (saturated sigmoid). A +10% price shock changed the output by 0.0005. |
| Tried | Lower learning rate, bigger batch, fresh paths every batch | No effect. |
| Root cause | The spot input was S / mean(S) ≈ 1 ± 0.3: not centred. | The price deviation, the informative part, was invisible to the network. |
| **Fix** | New input **Z = (S_k − mean_k) / std_k**, with mean and std per day over the **training paths** (as LSMC standardises S per day). **ZF** is the same for the forward. Z = 0 on day 0, where all paths start at S_0. | Risk-neutral SMod now reaches LSMC: **1.117 vs 1.124** on 10 000 paths. |

The paper only says the inputs are "normalized", so this is a legitimate reading of it.

### 2.3 Forward cap α: never binding

- **Our cap:** we implemented eq. (16) literally. Each **daily** forward trade is capped, |h_k| ≤ α·c / (days in the delivery month).
- **Why it never binds:** trades add up over the ~29 trading days before delivery. At α = 0.1, the monthly position can reach about **3·c**; at α = 0.5, about **15·c**.
- **What the network actually does:** it sells about 0.8–0.9·c per month while the storage is full. This is a rolling front-month hedge of the stored gas.
  - No trade ever reaches 90% of the cap.
  - So α = 0.1 and α = 0.5 are in practice the same model. α = 0.5 only maps the network output onto a 5× wider range, which makes it noisier (higher std).
- **The other reading:** the paper justifies (16) by saying it "ensures that the maximally traded amount can be stored". That only holds for a cap on the **total** position per delivery month (≤ α·c). We implemented this as `fwd_cap="cumulative"` and kept per-trade as the default (the literal reading).

---

## 3. SFMod vs the paper: what explains the α effect

1. **Our forwards are "fair".** F_k = E[average spot of next month | day k], so forward trades earn zero on average and can only hedge.
   - This also bounds SFMod's mean by the storage value (≈ LSMC).
   - The paper's SFMod earns **3–4 × its LSMC**, and its P&L "originates mostly from forward trading".
   - So the Axpo forwards must have a positive expected return relative to the later spot.
2. **Forward premium π** (F priced at E[spot] · e^{π τ/365}):
   - with the per-trade cap, the mean rises with π;
   - only at π ≈ 1.5 per year does SFMod reach about 3.3 × LSMC, the paper's order of magnitude. That means forwards priced 6–28% above the expected spot, which is not realistic.
   - The ranking α = 0.5 > α = 0.1 is **not robust** there: it appeared with the v1 inputs, not in the final run.
3. **The cumulative cap reproduces the paper's direction for α** (0.42 → 1.06, see the table below):
   - With α = 0.1, only 10% of the gas can be hedged, so at r = 10 the network fills only 44% of the storage.
   - Combined with a premium, the α gap becomes far too large (3 to 4.5× instead of the paper's 1.28×).
4. **The std doesn't match either:**
   - ours is far below LSMC's std;
   - in the paper, SFMod's std is about 2.5 × LSMC's;
   - in our one-factor simulator, the forward follows the spot closely, so forward trading is almost riskless. In the Axpo data, it clearly is not.
5. **Lower r doesn't create an α effect** with fair forwards (tested at r = 1 and 0.1).
   - A test mean of 1.5 at r = 0.1 looked like a bug. On 10 000 fresh paths it was 1.07, which is overfitting, not a bug.
   - This is why v2 evaluates everything on 10 000 fresh paths.

**Conclusion for the report:** SMod reproduces the paper. SFMod reproduces the hedging behaviour and the very high CE. The paper's strong α effect needs forwards with a large expected profit and extra forward-vs-spot noise, which our simulator doesn't have by construction. **This is a data difference, not an implementation error.**

---

## 4. Final results (v2, `results/`)

Evaluation on **10 000 fresh paths**. The models are still trained on the paper's 900 paths, and the 100-path test set is still in `stats.json`. On the baseline market, LSMC has mean 1.124 / std 1.278, and intrinsic 1.043 / 1.371.

| # | Experiment | r | mean | std | CE (own r) | LSMC CE (same r) | peak fill |
|---|---|---|---|---|---|---|---|
| 01 | smod | 3 | 0.556 | 0.480 | 0.209 | −0.600 | 0.57 |
| 04 | smod_day (one net per day) | 3 | 0.570 | 0.526 | 0.201 | −0.600 | 0.58 |
| 05 | smod_b128 | 3 | 0.528 | 0.468 | 0.215 | −0.600 | 0.52 |
| 07 | smod_b256 | 3 | 0.530 | 0.461 | 0.221 | −0.600 | 0.53 |
| 06 | smod_hivol (vol 0.05; LSMC mean 1.638) | 3 | 0.387 | 0.435 | 0.157 | −2.400 | 0.29 |
| 10 | smod_r1 | 1 | 0.964 | 0.940 | 0.547 | 0.403 | 0.90 |
| 11 | **smod_r0.1** | 0.1 | **1.117** | 1.313 | 1.032 | 1.043 | 0.99 |
| 02 | sfmod_a0.1 | 10 | 1.067 | 0.125 | **0.971** | −2.120 | 1.00 |
| 03 | sfmod_a0.5 | 10 | 1.032 | 0.273 | 0.618 | −2.120 | 1.00 |
| 08 | sfmod_a0.1_prem (π = 0.1) | 10 | 1.152 | 0.141 | 1.038 | | 1.00 |
| 09 | sfmod_a0.5_prem (π = 0.1) | 10 | 1.115 | 0.212 | 0.926 | | 1.00 |
| 12 | sfmod_a0.1_cum | 10 | 0.422 | 0.209 | −0.010 | −2.120 | 0.44 |
| 13 | sfmod_a0.5_cum | 10 | 1.062 | 0.286 | 0.632 | −2.120 | 1.00 |
| 14 | sfmod_a0.1_prem1.5 | 10 | 3.743 | 0.412 | −4.098 * | | 1.00 |
| 15 | sfmod_a0.5_prem1.5 | 10 | 3.612 | 0.432 | −6.772 * | | 1.00 |

\* **CE at high r on 10 000 paths.** With r = 10, the CE is dominated by the single worst path. At π = 1.5, all 900 training paths give more than +1.9, but 6 of the 10 000 fresh paths are negative (worst −5.0 and −7.7). So the CE ≈ worst loss + log(10 000)/10. The network never saw such extreme price paths in training. Report the mean and std here, and mention this effect if the CE is shown.

### What changed from v1 to v2

| | v1 (test) | v2 (fresh) |
|---|---|---|
| SMod r = 3: mean / peak fill | 0.471 / 0.43 | 0.556 / 0.57 |
| SMod r = 0.1 | 0.969 = intrinsic | **1.117 ≈ LSMC 1.124** |
| SFMod α = 0.1 / α = 0.5 | 1.059 / 1.030 | 1.067 / 1.032 (Z/ZF barely matter for SFMod) |

### Suggested report changes

1. Section 4.1:
   - add Z/ZF to the list of inputs;
   - add the 10 000-path evaluation;
   - say the networks are trained on the paper's 900 paths.
2. New subsection "Implementation issues and their resolution": §2 of this note, with the v1-vs-v2 table.
3. Section 4.2, SMod:
   - use the v2 numbers;
   - add the r-sensitivity (r = 3 / 1 / 0.1: fill 0.57 / 0.90 / 0.99), with r = 0.1 ≈ LSMC;
   - figures: `results/01_smod/results.png` and `results/11_smod_r0.1/results.png`.
4. Section 4.3, SFMod:
   - the hedging interpretation stays;
   - add the cap-binding analysis (§2.3);
   - add the cumulative-cap results (12, 13);
   - present the premium discussion as in §3 (π = 0.1 table plus the π = 1.5 check).
5. Section 4.4: the batch-size, one-net-per-day and high-volatility variants, with v2 numbers.
6. Figure paths changed: the comparison plots are now on the fresh paths, and there are 4 markets (`comparison_market0..3.png`). The figures in the report still point to the v1 files.
