# To explore later

## Filtered probability space, ℙ vs ℚ (paper §1, last paragraph)

> "(Ω, 𝓕, 𝔽, ℙ) with 𝔽 = (𝓕_k) a filtered probability space with real-world measure ℙ. Additionally, we assume the existence of an equivalent risk-neutral measure ℚ."

**Status:** understood the idea, need practice before using it in the report.

### Cheat sheet
| symbol | meaning | in our problem |
|---|---|---|
| 𝕋 = {0,…,K−1} | trading days | K = 351 |
| Ω | set of all scenarios | all possible price paths |
| ω ∈ Ω | one scenario | one price path |
| 𝓕 | events we can assign probabilities to (σ-algebra) | e.g. "S_100 > 30" |
| ℙ | real-world probabilities | how the simulator generates paths |
| 𝓕_k | information known on day k (grows over time) | prices up to day k |
| 𝔽 = (𝓕_k) | filtration = how information arrives | — |
| h_k is 𝓕_k-measurable | **no peeking**: decide only with info known at k | network input = (k, H_k, S_k) only |
| ℚ equivalent to ℙ | same impossible events, different probabilities | — |
| ℚ risk-neutral | prices have zero drift (martingales) | — |
| ℚ exists ⇔ no arbitrage | Fundamental Theorem of Asset Pricing | paper assumes it, never really uses it |

### Toy example (2-day coin-flip market)
Price starts at 20 and moves ±5 each day.

Ω = {UU, UD, DU, DD}
- 𝓕_0: know nothing
- 𝓕_1: know if first move was U ({UU,UD}) or D ({DU,DD})
- 𝓕_2: know everything
- The day-1 action must be identical in UU and UD (no peeking).

ℙ: up probability 0.6 → E_ℙ[S_1] = 21 (upward drift)
ℚ: up probability 0.5 → E_ℚ[S_1] = 20 (no drift, martingale)

Buy at day 0 and sell at day 1: expected profit **+1 under ℙ**, **0 under ℚ**.

### Why it matters for the report
- SFMod makes most of its profit from forward trading. Under ℚ, forward trading has zero expected P&L.
- So SFMod's extra profit likely comes from **drift / risk premia in the ℙ scenarios** (Axpo's generator), not from smarter storage operation.
- Experiment idea: simulate forwards **with vs without drift** and compare SFMod vs SMod.

### To practice
- [ ] Redo the coin example with 3 days; list 𝓕_1, 𝓕_2.
- [ ] Find q for a market with interest rate r > 0 (discounting).
- [ ] Write 1 paragraph for the report explaining ℙ vs ℚ in our setting.
- [ ] Check: in our simulator, is the forward a martingale? Under which measure?
