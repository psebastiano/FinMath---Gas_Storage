"""Storage level vs open forward position (next month) for the trained SFMod, alpha = 0.1 and 0.5.

Run from the FinMath root:  .venv/Scripts/python <this script> <out.png>
Reuses the trained models in results/ (nothing is retrained or written there).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
import main as M                                     # noqa: E402
from gas_storage.experiments import EXPERIMENTS      # noqa: E402

out_png = Path(sys.argv[1])
runs = [("sfmod_a0.1_prem1.5", "14_sfmod_a0.1_prem1.5", r"$\alpha = 0.1$"), ("sfmod_a0.5_prem1.5", "15_sfmod_a0.5_prem1.5", r"$\alpha = 0.5$")]

exp0 = EXPERIMENTS["sfmod_a0.1_prem1.5"]
mkt = M.prepare_market(exp0.market, exp0.data)       # same market for both runs
test = mkt["test"]
c = mkt["spec"].capacity
ms = test.month_start.numpy()
K = test.n_days
days_in_month = np.diff(ms)
month_of_day = np.searchsorted(ms, np.arange(K), side="right") - 1

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
summary = {}
for ax, (name, folder, label) in zip(axes, runs):
    exp = EXPERIMENTS[name]
    assert json.loads((M.RESULTS / folder / "config.json").read_text()) == M.experiment_config(exp)
    _, _, res = M.run_model(name, folder, exp, mkt)          # reloads policy.pt
    r = res["test"]
    level = (r.level[:, 1:] / c).numpy()                    # H after day k
    h_f = r.h_fwd.numpy()
    # open position for next month, as total volume / c: cumulative trades of this month * days next month
    pos = np.zeros_like(h_f)
    for j in range(len(ms) - 1):
        a, b = ms[j], ms[j + 1]
        n_next = days_in_month[j + 1] if j + 1 < len(days_in_month) else 0
        pos[:, a:b] = np.cumsum(h_f[:, a:b], axis=1) * n_next / c
    days = np.arange(K)
    ax.plot(days, level.mean(0), color="C0", lw=2, label="storage level $H_k/c$")
    ax.plot(days, pos.mean(0), color="C3", lw=2, label="open forward position (next month) / $c$")
    lo, hi = np.percentile(pos, [5, 95], axis=0)
    ax.fill_between(days, lo, hi, color="C3", alpha=0.15, label="position, 5–95 % band")
    ax.axhline(0, color="grey", lw=0.8)
    for m in ms[1:-1]:
        ax.axvline(m, color="grey", lw=0.3, alpha=0.5)
    ax.set(title=f"SFMod, {label}, $\pi = 1.5$", xlabel="day $k$")
    # end-of-month position (the full contracted volume) as share of capacity
    eom = np.array([pos[:, ms[j + 1] - 1].mean() for j in range(len(ms) - 1)])
    summary[name] = {"min_end_of_month_pos_mean": float(eom.min()),
                     "end_of_month_pos_mean": [round(float(x), 3) for x in eom],
                     "min_pos_5pct": float(lo.min())}
axes[0].set_ylabel("share of capacity $c$")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1))
out_png.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out_png, dpi=150)
print(json.dumps(summary, indent=1))
