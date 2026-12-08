"""Storage level and open forward position (next month), SFMod without vs with premium, one panel per alpha.

Run from the FinMath root with PYTHONPATH=src: .venv/Scripts/python <this script> <out.png>
Reuses the trained models in results/ (nothing retrained or written there).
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
panels = [
    (r"$\alpha = 0.1$", [("sfmod_a0.1_cum", "12_sfmod_a0.1_cum", r"$\pi = 0$", "C0"),
                         ("sfmod_a0.1_cum_prem1.5", "16_sfmod_a0.1_cum_prem1.5", r"$\pi = 1.5$", "C3")]),
    (r"$\alpha = 0.5$", [("sfmod_a0.5_cum", "13_sfmod_a0.5_cum", r"$\pi = 0$", "C0"),
                         ("sfmod_a0.5_cum_prem1.5", "17_sfmod_a0.5_cum_prem1.5", r"$\pi = 1.5$", "C3")]),
]

summary = {}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
for ax, (title, runs) in zip(axes, panels):
    for name, folder, label, col in runs:
        exp = EXPERIMENTS[name]
        mkt = M.prepare_market(exp.market, exp.data)
        assert json.loads((M.RESULTS / folder / "config.json").read_text()) == M.experiment_config(exp)
        _, _, res = M.run_model(name, folder, exp, mkt)
        r = res["test"]
        test = mkt["test"]
        c = mkt["spec"].capacity
        ms = test.month_start.numpy()
        K = test.n_days
        dim = np.diff(ms)
        level = (r.level[:, 1:] / c).numpy()
        h_f = r.h_fwd.numpy()
        pos = np.zeros_like(h_f)
        for j in range(len(ms) - 1):
            a, b = ms[j], ms[j + 1]
            n_next = dim[j + 1] if j + 1 < len(dim) else 0
            pos[:, a:b] = np.cumsum(h_f[:, a:b], axis=1) * n_next / c
        days = np.arange(K)
        ax.plot(days, level.mean(0), color=col, lw=1.6, ls="--", label=f"{label}: storage level $H_k/c$")
        ax.plot(days, pos.mean(0), color=col, lw=1.8, label=f"{label}: open forward position / $c$")
        lo, hi = np.percentile(pos, [5, 95], axis=0)
        summary[name] = {"eom_pos_mean": [round(float(pos[:, ms[j + 1] - 1].mean()), 3) for j in range(len(ms) - 1)], "min_pos_5pct": round(float(lo.min()), 3), "level_max_mean": round(float(level.mean(0).max()), 3)}
        ax.fill_between(days, lo, hi, color=col, alpha=0.15, label=f"{label}: position, 5–95 % band")
    ax.axhline(0, color="grey", lw=0.8)
    for m in ms[1:-1]:
        ax.axvline(m, color="grey", lw=0.3, alpha=0.5)
    ax.set(title=f"SFMod, cumulative constraint, {title}, $r = 10$", xlabel="day $k$")
axes[0].set_ylabel("share of capacity $c$")
h, l = axes[0].get_legend_handles_labels()
order = [0, 3, 1, 4, 2, 5]
fig.legend([h[i] for i in order], [l[i] for i in order], loc="lower center", ncol=3, fontsize=9, frameon=False)
fig.tight_layout(rect=(0, 0.12, 1, 1))
out_png.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out_png, dpi=150)
print("saved", out_png)
print(json.dumps(summary, indent=1))
