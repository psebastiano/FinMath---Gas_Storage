"""Side experiments (not in EXPERIMENTS): python explore.py <out_dir> r|prem"""
import sys
from dataclasses import replace
from pathlib import Path
import main
from gas_storage.config import ModelConfig
from gas_storage.experiments import Experiment
from gas_storage.market import SeasonalOUConfig

main.RESULTS = Path(sys.argv[1])
if sys.argv[2] == "r":
    exps = {"smod_r1":   Experiment(replace(ModelConfig.smod(), risk_aversion=1.0)),
            "smod_r0.1": Experiment(replace(ModelConfig.smod(), risk_aversion=0.1))}
else:
    exps = {f"sfmod_a{a}_prem{p}": Experiment(ModelConfig.sfmod(alpha=a), market=SeasonalOUConfig(fwd_premium=p))
            for p in (0.5, 1.0) for a in (0.1, 0.5)}
markets = {}
for n, e in exps.items():
    k = repr(e.market)
    if k not in markets:
        markets[k] = main.prepare_market(e.market)
    res = main.run_model(n, n, e, markets[k])
    main.save_results(n, n, e, markets[k], *res)
    r = res[3]
    print(f"  {n}: spot part {r.pnl_spot.mean():.3f}  fwd part {r.pnl_fwd.mean():.3f}  "
          f"mean peak fill {(r.level.mean(0).max() / markets[k]['spec'].capacity):.2f}", flush=True)
