"""Risk-neutral SMod (r=0.1) variants: python explore2.py <variant>"""
import sys
from dataclasses import replace
from pathlib import Path
import torch
torch.set_num_threads(2)
import main
import gas_storage.rollout as ro
from gas_storage.config import ModelConfig, TrainConfig
from gas_storage.experiments import Experiment
from gas_storage.market import SeasonalOUConfig, SeasonalOUSimulator

main.RESULTS = Path("results_explore")
v = sys.argv[1]
model = replace(ModelConfig.smod(), risk_aversion=0.1)
train = TrainConfig()
if v == "lr0.005":       train = TrainConfig(lr=0.005)
if v == "lr0.005_b256":  train = TrainConfig(lr=0.005, batch_size=256)
if v == "lr0.005_fresh": train = TrainConfig(lr=0.005, fresh_paths=True)
if v == "dev_lr0.005":
    # extra input: log deviation of the spot from its expected seasonal level, ~ N(0, 0.3^2)
    train = TrainConfig(lr=0.005)
    model = replace(model, features=("k", "H", "S", "D"))
    logES = torch.log(SeasonalOUSimulator(SeasonalOUConfig()).expected_spot()).float()
    orig = ro.build_features
    def build_features(k, level, market, price_scale, spec, cfg):
        base = replace(cfg, features=tuple(f for f in cfg.features if f != "D"))
        x = orig(k, level, market, price_scale, spec, base)
        d = (torch.log(market.spot[:, k]) - logES[k]) / 0.3
        return torch.cat([x, d[:, None]], dim=1)
    ro.build_features = build_features
exp = Experiment(model, train=train)
name = f"smod_r0.1_{v}"
mkt = main.prepare_market(exp.market)
res = main.run_model(name, name, exp, mkt)
main.save_results(name, name, exp, mkt, *res)
F = res[3].flow
print(f"  {name}: std of flow across paths (mean over days) {F.std(0).mean():.1f} MWh", flush=True)
