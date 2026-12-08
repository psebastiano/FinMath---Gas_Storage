"""Table 4.7 for the final SFMod models: utilisation of the per-trade cap |h_k^F| <= alpha c / n_{j+1}.

Run from the FinMath root with PYTHONPATH=src. Reuses results/02, 03 (nothing retrained or written).
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path.cwd()))
import main as M                                     # noqa: E402
from gas_storage.experiments import EXPERIMENTS      # noqa: E402

out = {}
for name, folder in [("sfmod_a0.1_prem1.5", "14_sfmod_a0.1_prem1.5"), ("sfmod_a0.5_prem1.5", "15_sfmod_a0.5_prem1.5")]:
    exp = EXPERIMENTS[name]
    mkt = M.prepare_market(exp.market, exp.data)
    assert json.loads((M.RESULTS / folder / "config.json").read_text()) == M.experiment_config(exp)
    _, _, res = M.run_model(name, folder, exp, mkt)
    r = res["test"]
    ms = mkt["test"].month_start
    c = mkt["spec"].capacity
    n = (ms[1:] - ms[:-1]).float()
    J = len(n)
    cap_day = torch.zeros(r.h_fwd.shape[1])
    for j in range(J - 2):                       # trading months 0..J-3 (rollout: j <= J - 3)
        cap_day[int(ms[j]):int(ms[j + 1])] = exp.model.alpha * c / n[j + 1]
    on = cap_day > 0
    h = r.h_fwd[:, on]
    ratio = h.abs() / cap_day[on]
    buy = (h / cap_day[on]).clamp(min=0)
    sell = (-h / cap_day[on]).clamp(min=0)
    out[name] = {
        "max_util": float(ratio.max()), "mean_util": float(ratio.mean()),
        "max_buy_util": float(buy.max()), "max_sell_util": float(sell.max()),
        "share_trades_gt_90pct": float((ratio > 0.9).float().mean()),
        "max_after_k_nonzero": int(torch.nonzero(r.h_fwd.abs().amax(0) > 1e-6).max()),
    }
print(json.dumps(out, indent=1))
