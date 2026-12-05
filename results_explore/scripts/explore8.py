"""SFMod, forward premium, per-trade or cumulative cap: python explore8.py <alpha> <premium> per_trade|cumulative"""
import sys
from dataclasses import replace
from pathlib import Path
import torch
torch.set_num_threads(1)
sys.path.insert(0, str(Path(__file__).parent))
import rollout_cum
import main, gas_storage.train as gt
main.rollout = gt.rollout = rollout_cum.rollout
from gas_storage.config import ModelConfig
from gas_storage.experiments import Experiment
from gas_storage.market import SeasonalOUConfig

main.RESULTS = Path("results_explore")
a, p = float(sys.argv[1]), float(sys.argv[2])
exp = Experiment(replace(ModelConfig.sfmod(alpha=a), fwd_cap=sys.argv[3]), market=SeasonalOUConfig(fwd_premium=p))
mkt = main.prepare_market(exp.market)
name = f"sfmod_a{a:g}_{sys.argv[3][:3]}_prem{p:g}"
res = main.run_model(name, name, exp, mkt)
main.save_results(name, name, exp, mkt, *res)
for split, r in [("train", res[2]), ("test", res[3])]:
    print(f"  {name} {split}: mean {r.pnl.mean():.3f} std {r.pnl.std():.3f} spot {r.pnl_spot.mean():.3f} fwd {r.pnl_fwd.mean():.3f} "
          f"peak fill {(r.level.max(1).values / mkt['spec'].capacity).mean():.2f}", flush=True)
