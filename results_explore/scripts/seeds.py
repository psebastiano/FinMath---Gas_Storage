"""pi = 1.5, per-trade cap, morning setup (1000 paths, 900/100): inputs v1 vs v2, alpha, training seed.
python seeds.py <alpha> <v1|v2> <seed>"""
import sys, json
from dataclasses import replace
from pathlib import Path
import torch
import main
from gas_storage.config import DataConfig, ModelConfig, TrainConfig
from gas_storage.experiments import Experiment
from gas_storage.market import SeasonalOUConfig
from gas_storage.objective import loss_fn

main.RESULTS = Path("results_explore/pi1.5_seeds")
a, feat, seed = float(sys.argv[1]), sys.argv[2], int(sys.argv[3])
features = ("k", "H", "S", "F") if feat == "v1" else ("k", "H", "S", "F", "Z", "ZF")
exp = Experiment(replace(ModelConfig.sfmod(alpha=a), features=features), train=TrainConfig(seed=seed),
                 market=SeasonalOUConfig(fwd_premium=1.5), data=DataConfig())
mkt = main.prepare_market(exp.market, exp.data)
name = f"a{a:g}_{feat}_s{seed}"
policy, history, res = main.run_model(name, name, exp, mkt)
main.save_results(name, name, exp, mkt, policy, history, res)
ms = mkt["train"].month_start; n = (ms[1:] - ms[:-1]).float(); c = mkt["spec"].capacity
cap = torch.zeros(res["train"].h_fwd.shape[1])
for j in range(len(ms) - 3):
    cap[int(ms[j]):int(ms[j + 1])] = a * c / n[j + 1]
on = cap > 0
out = {"alpha": a, "inputs": feat, "seed": seed}
for sp in ("train", "test"):
    r = res[sp]; ratio = r.h_fwd[:, on].abs() / cap[on]
    out[sp] = {"mean": float(r.pnl.mean()), "std": float(r.pnl.std()),
               "objective_CE": float(-loss_fn(r.pnl, 10.0)),
               "fwd_pnl": float(r.pnl_fwd.mean()),
               "use_of_cap": float(ratio.mean()), "share_at_cap": float((ratio > 0.95).float().mean()),
               "net_fwd_volume_over_c": float((r.h_fwd.sum(1) * 0 + sum(r.h_fwd[:, int(ms[j]):int(ms[j+1])].sum(1) * n[j+1] for j in range(len(ms) - 3))).mean() / c)}
(main.RESULTS / name / "seed_summary.json").write_text(json.dumps(out, indent=2))
print("SUMMARY", json.dumps(out), flush=True)
