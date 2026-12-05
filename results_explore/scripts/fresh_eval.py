"""Evaluate saved side-experiment models on 10 000 fresh simulated paths (SFMod, Z / ZF, r = 0.1 and 1)."""
import torch, numpy as np
from dataclasses import replace
import gas_storage.rollout as ro
from gas_storage.config import DataConfig, ModelConfig
from gas_storage.market import SeasonalOUSimulator, SeasonalOUConfig, make_data
from gas_storage.storage import StorageSpec
from gas_storage.policy import PolicyNetworks, make_day_to_net
from gas_storage.benchmarks import lsmc_fit, lsmc_apply
sim = SeasonalOUSimulator(SeasonalOUConfig()); tr, te = make_data(sim, DataConfig()); spec = StorageSpec.paper(K=tr.n_days)
fresh = sim.simulate(10_000, seed=12345)
mu, sd, muF, sdF = tr.spot.mean(0), tr.spot.std(0), tr.fwd.mean(0), tr.fwd.std(0)
z = lambda x, m, s: torch.nan_to_num((x - m) / s, nan=0.0) if s > 1e-3 else torch.zeros_like(x)
orig = ro.build_features
def bf(k, level, market, ps, spec, cfg):
    x = orig(k, level, market, ps, spec, replace(cfg, features=("k", "H", "S", "F")))
    return torch.cat([x, z(market.spot[:, k], mu[k], sd[k])[:, None], z(market.fwd[:, k], muF[k], sdF[k])[:, None]], 1)
ro.build_features = bf
pol = lsmc_fit(tr, spec); l, _ = lsmc_apply(pol, fresh, spec)
print(f"LSMC on 10k fresh paths: mean {l.mean():.3f} (se {l.std()/100:.3f})")
for a in (0.1, 0.5):
    for r in (0.1, 1):
        cfg = replace(ModelConfig.sfmod(alpha=a), risk_aversion=r, features=("k","H","S","F","Z","ZF"))
        p = PolicyNetworks(6, 2, make_day_to_net(tr.month_start, "month"), 16, 1)
        p.load_state_dict(torch.load(f"results_explore/sfmod_a{a:g}_prem0_Z_r{r:g}/policy.pt"))
        with torch.no_grad():
            res = ro.rollout(p, fresh, spec, cfg, float(tr.spot.mean()))
        w = res.pnl.numpy()
        # forward leg valued at realised spot: cash paid for forwards + value of delivered gas at spot = fair-game check
        print(f"SFMod a={a} r={r}: mean {w.mean():.3f} (se {w.std()/100:.3f}) std {w.std():.3f}")
