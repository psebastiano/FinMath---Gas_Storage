# Report: notation to agree on

Line numbers refer to `report/brouillons/latex_work/main.tex`.

## 1. Network parameters: θ or **w**?

| Where | Symbol | Lines |
|---|---|---|
| Ch. 3 (Deep Hedging, SMod) | θ, e.g. `g_θ`, `max_{θ∈Θ}`, `W_{K-1}(θ)` | 426–555 |
| Ch. 4 (Training Configuration + stable loss) | bold **w**, e.g. `L(w)`, `W^i(w)` | 714–852 |

The same thing (all weights and biases of the 12 sub-networks; `policy.parameters()` in the code) has two names.

**Problems:**
- Bold **w** is easy to confuse with capital **W** (terminal P&L): `W^i(w)` = "P&L on path i with parameters w".
- θ is *also* used for the OU mean reversion in 4.1 (line 623: "θ = 0.0035 per day").

**Proposal:** use θ for the network parameters everywhere (as in Ch. 3 and in the paper), and rename the OU mean reversion to κ_OU or λ. Note that **κ** is already taken by the transaction costs. Alternatively keep θ for the OU parameter and switch the network parameters to **w** everywhere, but then the W/w clash remains.

## 2. Terminal P&L: `W_{K-1}` or `W`?

- Ch. 3 follows the paper: `W_{K-1}` (lines 358–555).
- Ch. 4 uses `W` / `W^i` without the index, and also `P&L(w)` in eq. (4.3) (line 718).

**Proposal:** say once in 4.1 that "W^i denotes the terminal P&L W_{K-1} on path i", and replace `P&L(w)` in eq. (4.3) with `W(θ)`.

## 3. Withdrawal bound: `l_k` or `ℓ_k`?

- Ch. 2 (line 185): `l_k`
- Ch. 3 (lines 321–340): `\ell_k`, with tilde versions

**Proposal:** use `\ell_k` everywhere.

## 4. Storage level: `H_k^S` or `H_k`?

- Ch. 3: `H_k^S` (spot-only model, as in the paper)
- Ch. 4: `H_k` (line 949; also in the figure labels `H_k / c`)

In SFMod the level is no longer spot-only, so `H_k` is fine in Ch. 4. One sentence saying so would be enough.

## 5. `Parameters.tex` vs. the paper (arXiv v2) vs. our code

| Item | Parameters.tex | Paper v2 | Our code / report Ch. 4 |
|---|---|---|---|
| Risk aversion symbol | γ | r | r |
| Forward cap symbol | λ | α | α |
| Number of scenarios M | 10 000 | 1 000 | 1 000 |
| Train / test | 6000 / 4000 | 900 / 100 | 900 / 100 |
| Learning rate | 0.001 | 0.05 | 0.05 |
| Risk aversion SFMod | 3 | 10 (footnote 3, p. 14) | 10 |
| Batch size SFMod | 64 | 100 (p. 14) | 64 |

Perhaps `Parameters.tex` was written from a different version of the paper. Worth checking which version we cite. If it's v2, the table needs fixing.

Our SFMod uses batch 64, not the paper's 100. Our batch-size experiments show this doesn't matter, but the report should say so.

## 6. To decide together

- [ ] θ vs **w** for network parameters, plus a new name for the OU mean reversion
- [ ] `W_{K-1}` vs `W`: one sentence in 4.1
- [ ] `l_k` → `\ell_k` in Ch. 2
- [ ] `Parameters.tex`: which paper version, and fix the numbers
- [ ] SFMod batch size: 64 (ours) vs 100 (paper). Mention it, or rerun with 100?
