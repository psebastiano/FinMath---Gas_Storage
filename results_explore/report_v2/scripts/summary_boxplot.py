"""Box plot of the test-set terminal P&L for the models of the summary table (report Section 4.6).

Run from the FinMath root: PYTHONPATH=src .venv/Scripts/python -u <this script> <out.png>
Reloads the trained policies in results/ (nothing retrained or written there).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path.cwd()))
import main as M                                     # noqa: E402
from gas_storage.experiments import EXPERIMENTS      # noqa: E402

out_png = Path(sys.argv[1])
runs = [  # (experiment, folder, label, group colour)
    ("smod", "01_smod", "SMod\nr=3", "C0"),
    ("smod_r0.1", "11_smod_r0.1", "SMod\nr=0.1", "C0"),
    ("sfmod_a0.1", "02_sfmod_a0.1", "per-trade\nα=0.1, π=0", "C1"),
    ("sfmod_a0.5", "03_sfmod_a0.5", "per-trade\nα=0.5, π=0", "C1"),
    ("sfmod_a0.1_prem1.5", "14_sfmod_a0.1_prem1.5", "per-trade\nα=0.1, π=1.5", "C3"),
    ("sfmod_a0.5_prem1.5", "15_sfmod_a0.5_prem1.5", "per-trade\nα=0.5, π=1.5", "C3"),
    ("sfmod_a0.1_cum", "12_sfmod_a0.1_cum", "cumulative\nα=0.1, π=0", "C2"),
    ("sfmod_a0.5_cum", "13_sfmod_a0.5_cum", "cumulative\nα=0.5, π=0", "C2"),
    ("sfmod_a0.1_cum_prem1.5", "16_sfmod_a0.1_cum_prem1.5", "cumulative\nα=0.1, π=1.5", "C4"),
    ("sfmod_a0.5_cum_prem1.5", "17_sfmod_a0.5_cum_prem1.5", "cumulative\nα=0.5, π=1.5", "C4"),
]

markets = {}
data, labels, colours = [], [], []
for name, folder, label, col in runs:
    exp = EXPERIMENTS[name]
    key = json.dumps(M.experiment_config(exp)["market"]) + json.dumps(M.experiment_config(exp)["data"])
    if key not in markets:
        markets[key] = M.prepare_market(exp.market, exp.data)
    mkt = markets[key]
    assert json.loads((M.RESULTS / folder / "config.json").read_text()) == M.experiment_config(exp)
    _, _, res = M.run_model(name, folder, exp, mkt)
    if not data:   # benchmarks once (spot-only: identical in every market)
        for b in ("LSMC", "intrinsic"):
            data.append(np.asarray(mkt["bench"]["test"][b], dtype=float))
            labels.append("LSMC" if b == "LSMC" else "Intrinsic")
            colours.append("grey")
    data.append(res["test"].pnl.double().numpy())
    labels.append(label)
    colours.append(col)

fig, ax = plt.subplots(figsize=(13, 4.8))
bp = ax.boxplot(data, labels=labels, showmeans=True, patch_artist=True, widths=0.6,
                flierprops=dict(markersize=2, alpha=0.4),
                meanprops=dict(marker="^", markerfacecolor="white", markeredgecolor="black", markersize=5))
for patch, col in zip(bp["boxes"], colours):
    patch.set_facecolor(col)
    patch.set_alpha(0.45)
ax.axhline(float(np.mean(data[0])), color="grey", ls="--", lw=0.8, label="LSMC mean")
ax.set_ylabel("terminal P&L [M EUR]")
ax.set_title("Terminal P&L, test set (1000 paths); triangles: means")
ax.tick_params(axis="x", labelsize=8)
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
out_png.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out_png, dpi=150)
print(json.dumps({l.replace("\n", " "): round(float(np.mean(d)), 3) for l, d in zip(labels, data)}, indent=1))
