"""SFMod with Z / ZF inputs at a lower risk aversion: python explore5.py <alpha> <premium> <r>"""
import sys
from dataclasses import replace
from pathlib import Path
import torch
torch.set_num_threads(2)
import main
import gas_storage.rollout as ro
from gas_storage.config import ModelConfig
from gas_storage.experiments import Experiment
from gas_storage.market import SeasonalOUConfig

main.RESULTS = Path("results_explore")
a, p, rr = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
exp = Experiment(replace(ModelConfig.sfmod(alpha=a), risk_aversion=rr, features=("k", "H", "S", "F", "Z", "ZF")),
                 market=SeasonalOUConfig(fwd_premium=p))
mkt = main.prepare_market(exp.market)
tr = mkt["train"]
mu, sd = tr.spot.mean(0), tr.spot.std(0)                  # per day, over training paths
muF, sdF = tr.fwd.mean(0), tr.fwd.std(0)                  # NaN in the last month (no forward)
def z(x, m, s):
    return torch.nan_to_num((x - m) / s, nan=0.0) if s > 1e-3 else torch.zeros_like(x)   # day 0: all paths equal
orig = ro.build_features
def build_features(k, level, market, price_scale, spec, cfg):
    x = orig(k, level, market, price_scale, spec, replace(cfg, features=("k", "H", "S", "F")))
    return torch.cat([x, z(market.spot[:, k], mu[k], sd[k])[:, None],
                      z(market.fwd[:, k], muF[k], sdF[k])[:, None]], dim=1)
ro.build_features = build_features
name = f"sfmod_a{a:g}_prem{p:g}_Z_r{rr:g}"
res = main.run_model(name, name, exp, mkt)
main.save_results(name, name, exp, mkt, *res)
r = res[3]
print(f"  {name}: spot {r.pnl_spot.mean():.3f}  fwd {r.pnl_fwd.mean():.3f}  "
      f"flow std across paths {r.flow.std(0).mean():.1f}  |h_fwd| mean {r.h_fwd.abs().mean():.1f}", flush=True)
