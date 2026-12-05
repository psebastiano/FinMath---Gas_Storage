"""Risk-neutral SMod with per-day standardised spot input Z (stats from the training paths): python explore3.py <lr>"""
import sys
from dataclasses import replace
from pathlib import Path
import torch
torch.set_num_threads(3)
import main
import gas_storage.rollout as ro
from gas_storage.config import ModelConfig, TrainConfig
from gas_storage.experiments import Experiment

main.RESULTS = Path("results_explore")
lr = float(sys.argv[1])
exp = Experiment(replace(ModelConfig.smod(), risk_aversion=0.1, features=("k", "H", "S", "Z")), train=TrainConfig(lr=lr))
mkt = main.prepare_market(exp.market)
mu, sd = mkt["train"].spot.mean(0), mkt["train"].spot.std(0)          # per day, over the training paths
orig = ro.build_features
def build_features(k, level, market, price_scale, spec, cfg):
    x = orig(k, level, market, price_scale, spec, replace(cfg, features=("k", "H", "S")))
    z = (market.spot[:, k] - mu[k]) / sd[k] if sd[k] > 1e-3 else torch.zeros_like(level)   # day 0: all paths equal
    return torch.cat([x, z[:, None]], dim=1)
ro.build_features = build_features
name = f"smod_r0.1_Z_lr{lr:g}"
res = main.run_model(name, name, exp, mkt)
main.save_results(name, name, exp, mkt, *res)
print(f"  {name}: std of flow across paths (mean over days) {res[3].flow.std(0).mean():.1f} MWh", flush=True)
