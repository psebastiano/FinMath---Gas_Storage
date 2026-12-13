# FinMath – Gas Storage

Seminar project for **Machine Learning in Financial Mathematics** (LMU Munich, WS 2026/27, Zhipeng Huang).

We study and reimplement in PyTorch:

> N. Curin, M. Kettler, X. Kleisinger-Yu, V. Komaric, T. Krabichler, J. Teichmann, H. Wutte.
> *A deep learning model for gas storage optimization.* Decisions in Economics and Finance 44 (2021), arXiv:2102.01980.

The paper optimizes the operation plan of an underground natural gas storage facility with a
deep-hedging-style neural policy, and compares it with a least-squares Monte Carlo (LSMC) baseline.
We reimplement both models:
- **SMod**: spot trading only;
- **SFMod**: spot trading plus front-month forwards.

We train them on simulated prices and compare them with three benchmarks: intrinsic, LSMC and perfect foresight.

## Deliverables

| What | Deadline |
|---|---|
| Group + paper confirmation | 31 Oct 2026 |
| Report (≥ 8 pages) + code + slides (Moodle) | 13 Dec 2026 |
| Presentation | 1 Feb 2027, 16:15 |

## Layout

```
main.py              runs all experiments of src/gas_storage/experiments.py and writes results/
src/gas_storage/     simulator, storage contract, policy networks, rollout, training, benchmarks
results/             FINAL results: one folder per experiment + summary files
results_previous/    earlier runs (see "Earlier runs" below)
results_explore/     side experiments from the investigation (see its README)
report/              LaTeX report; report/brouillons/findings_log.md = dated log of the investigation
slides/              presentation
notes/               design notes
tests/               benchmark tests
notebooks/           run_all.ipynb: setup on Colab
```

The ZIP submitted on Moodle contains only what is needed to run the code (`main.py`, `src/`, `tests/`, `notebooks/`) and the final `results/`; the other folders are in the GitHub repository.

## Results

Every experiment folder `results/NN_<name>/` contains:

| File | Content |
|---|---|
| `config.json` | the full configuration (model, training, market, data) |
| `stats.json` | mean, median, std and certainty equivalent (CE) of the terminal P&L, for the model and the benchmarks, on the training and test sets, plus the mean peak storage fill |
| `results.png` | storage levels (test set), training loss, and P&L histograms on the training and test sets |
| `market.png` | the simulated prices |
| `loss.json` | the training loss per epoch |

Data: **10 000 simulated paths per market, 9000 for training and 1000 for testing.** The networks
and LSMC are fitted on the training paths only. The paper uses 1000 paths (900 / 100); with only
100 test paths, the means of risky strategies are too noisy to compare.

Summary files:
- `results/all_stats.json`: all statistics in one file;
- `results/comparison_market<i>.png`: P&L of all models trained on the same market, on the test set.

The trained weights (`policy.pt`) are not in git, so `python main.py` trains everything again after a fresh clone.

### Earlier runs (`results_previous/`)

| Folder | What | Data |
|---|---|---|
| `v1_before_normalisation/` | first complete run, before the fixes below (also git tag `v1-before-normalisation`) | 1000 paths, 900 / 100 |
| `v2_900_train_paths/` | with the fixes, trained on the paper's 900 paths, also evaluated on 10 000 extra paths ("fresh") | 1000 paths, 900 / 100 |

Two problems were found after the first run:

1. **Input normalisation.**
   - In v1, the network saw the spot as `S / mean(S)` ≈ 1 ± 0.3. That isn't centred, so the output sigmoid saturated and the network ignored price moves.
   - As a result, risk-neutral SMod converged to the intrinsic strategy instead of LSMC.
   - Fix: the inputs `Z = (S_k − mean_k) / std_k` and `ZF` (the same for the forward), standardised per day over the training paths, as LSMC does.
2. **Forward cap α.**
   - The paper's eq. (16) caps each daily forward trade. Read literally (`fwd_cap="per_trade"`, the default), the cap never binds, so α has no effect.
   - Added: the alternative reading `fwd_cap="cumulative"`: the total position per delivery month is at most α·c.

The details and all side experiments are in `report/brouillons/findings_log.md`.

## Installation

The reference environment is the Colab runtime 2026.01:
- Python 3.12.12
- NumPy 2.0.2
- SciPy 1.16.3
- Matplotlib 3.10.0
- PyTorch 2.9.0

### 1. Clone

```bash
git clone https://github.com/psebastiano/FinMath---Gas_Storage.git
cd FinMath---Gas_Storage
```

### 2. Create the virtual environment and install

With plain Python 3.12:

```bash
python -m venv .venv
# activate it:
.venv\Scripts\activate            # Windows (cmd / PowerShell)
source .venv/bin/activate         # Linux / macOS
pip install -r requirements.txt
pip install -e .                  # installs the gas_storage package from src/
```

Or with [uv](https://docs.astral.sh/uv/), which installs the exact Python version:

```bash
uv python install 3.12.12
uv venv --python 3.12.12 .venv
uv pip install --python .venv -r requirements.txt --index-strategy unsafe-best-match
uv pip install --python .venv -e .
```

`requirements.txt` points to the CUDA 12.6 wheels of PyTorch. The code runs on the CPU, and the CPU wheel works as well.

For development (a Jupyter kernel for the notebook), install `requirements-dev.txt` instead of `requirements.txt`.

### On Colab

Open `notebooks/run_all.ipynb` and select runtime version **2026.01**. The first cell clones this repository and installs the package. Then run `!python main.py` in a new cell.

## Running

With the virtual environment activated:

```bash
python main.py                         # all experiments; reuses models already trained in results/
python main.py --main                  # only the 6 main experiments (reproduction of the paper; no summary files)
python main.py --retrain               # train everything again
python main.py --only smod,sfmod_a0.1  # only these experiments (no summary files)
```

Total run time on a laptop CPU: roughly 1 to 2 hours for the 17 experiments (the training time does not depend on the number of paths, since each step uses a batch of 64 paths; fitting LSMC on 9000 paths adds a few minutes per market). With `--only`, several experiments can run in parallel, in separate terminals. Afterwards, a plain `python main.py` reuses the trained models and writes the summary files.

The experiments are defined in `src/gas_storage/experiments.py`, and the folders are numbered in that order. The main experiments (`MAIN_EXPERIMENTS` in the same file) are 01 `smod`, 02 `sfmod_a0.1`, 03 `sfmod_a0.5`, 11 `smod_r0.1`, 14 `sfmod_a0.1_prem1.5` and 15 `sfmod_a0.5_prem1.5`; all others are additional investigations.

To reproduce the v1 results: `git checkout v1-before-normalisation`, then `python main.py`.
