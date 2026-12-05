"""How binding is the per-trade forward cap in the trained v1 SFMod models?"""
import json, torch
from pathlib import Path
import main
from gas_storage.experiments import EXPERIMENTS
for folder, name in [("02_sfmod_a0.1", "sfmod_a0.1"), ("03_sfmod_a0.5", "sfmod_a0.5")]:
    exp = EXPERIMENTS[name]
    mkt = main.prepare_market(exp.market)
    _, _, _, r = main.run_model(name, folder, exp, mkt)
    ms = mkt["test"].month_start; c = mkt["spec"].capacity
    n = (ms[1:] - ms[:-1]).float()
    cap_day = torch.zeros(r.h_fwd.shape[1])
    for j in range(len(ms) - 3):
        cap_day[int(ms[j]):int(ms[j+1])] = exp.model.alpha * c / n[j+1]
    on = cap_day > 0
    ratio = (r.h_fwd[:, on].abs() / cap_day[on])
    # total volume per delivery month = sum of daily trades in the month before * days of delivery
    vols = []
    for j in range(len(ms) - 3):
        vols.append(r.h_fwd[:, int(ms[j]):int(ms[j+1])].sum(1) * n[j+1])
    vols = torch.stack(vols, 1)      # (B, months) MWh delivered (+ buy / - sell)
    print(f"{name}: |h_f|/cap mean {ratio.mean():.3f}, share of trades > 90% of cap {(ratio > 0.9).float().mean():.3f}")
    print("   mean monthly forward volume / c per delivery month:", [round(v, 2) for v in (vols.mean(0) / c).tolist()])
    print("   max |volume| / c over paths and months:", round(float(vols.abs().max() / c), 2),
          " allowed by per-trade cap:", round(float(exp.model.alpha * (n[:-2]).max()), 2), "c")
