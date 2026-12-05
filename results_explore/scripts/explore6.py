"""SFMod with a cumulative forward cap (|monthly position| <= alpha c): python explore6.py <alpha> [batch]"""
import sys
from dataclasses import replace
from pathlib import Path
import torch
torch.set_num_threads(2)
sys.path.insert(0, str(Path(__file__).parent))
import rollout_cum
import main, gas_storage.train as gt
main.rollout = gt.rollout = rollout_cum.rollout
from gas_storage.config import ModelConfig, TrainConfig
from gas_storage.experiments import Experiment

main.RESULTS = Path("results_explore")
a = float(sys.argv[1]); b = int(sys.argv[2]) if len(sys.argv) > 2 else 64
exp = Experiment(replace(ModelConfig.sfmod(alpha=a), fwd_cap="cumulative"), train=TrainConfig(batch_size=b))
mkt = main.prepare_market(exp.market)
name = f"sfmod_a{a:g}_cum" + (f"_b{b}" if b != 64 else "")
res = main.run_model(name, name, exp, mkt)
main.save_results(name, name, exp, mkt, *res)
for split, r in [("train", res[2]), ("test", res[3])]:
    print(f"  {name} {split}: mean {r.pnl.mean():.3f} std {r.pnl.std():.3f} spot {r.pnl_spot.mean():.3f} fwd {r.pnl_fwd.mean():.3f} "
          f"peak fill {(r.level.max(1).values / mkt['spec'].capacity).mean():.2f}", flush=True)
