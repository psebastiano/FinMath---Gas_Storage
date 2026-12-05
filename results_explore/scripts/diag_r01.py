"""Saturation diagnosis of risk-neutral SMod (r = 0.1): output distribution, price sensitivity, flow std across paths."""
import numpy as np, torch
from dataclasses import replace
from gas_storage.config import DataConfig, ModelConfig
from gas_storage.market import SeasonalOUSimulator, SeasonalOUConfig, make_data
from gas_storage.storage import StorageSpec, flow_bounds
from gas_storage.policy import PolicyNetworks, make_day_to_net
from gas_storage.rollout import build_features
from gas_storage.benchmarks import lsmc_fit, lsmc_apply
sim = SeasonalOUSimulator(SeasonalOUConfig()); tr, te = make_data(sim, DataConfig()); spec = StorageSpec.paper(K=tr.n_days)
cfg = replace(ModelConfig.smod(), risk_aversion=0.1)
p = PolicyNetworks(3, 1, make_day_to_net(tr.month_start, "month"), 16, 1)
p.load_state_dict(torch.load("results_explore/smod_r0.1/policy.pt")); ps = float(tr.spot.mean())
# NN outputs along the test rollout + pre-sigmoid logits
H = torch.zeros(te.n_paths); outs, logits, flows = [], [], []
with torch.no_grad():
    for k in range(te.n_days):
        x = build_features(k, H, te, ps, spec, cfg); net = p.nets[int(p.day_to_net[k])]
        z = net[:-1](x)[:, 0]; o = torch.sigmoid(z)
        lo, hi = flow_bounds(spec, k, H); q = lo + o * (hi - lo); H = H + q
        outs.append(o); logits.append(z); flows.append(q)
O = torch.stack(outs, 1).numpy(); Z = torch.stack(logits, 1).numpy(); Q = torch.stack(flows, 1).numpy()
print("NN: share of outputs <0.01 or >0.99:", ((O < .01) | (O > .99)).mean().round(3))
print("NN: median |logit|:", np.median(np.abs(Z)).round(1), "  sigmoid'(z) median:", np.median(O*(1-O)).round(5))
print("NN: mean across days of std of flow across paths [MWh]:", Q.std(0).mean().round(1))
pol = lsmc_fit(tr, spec); _, F = lsmc_apply(pol, te, spec)
print("LSMC: mean across days of std of flow across paths [MWh]:", F.std(0).mean().round(1))
print("LSMC: share of days where paths disagree:", (F.std(0) > 1).mean().round(3))
# how much does the NN output react to S: finite difference d out / d S at mid-states
H = torch.full((te.n_paths,), 0.5 * spec.capacity)
with torch.no_grad():
    sens = []
    for k in range(0, te.n_days, 10):
        x = build_features(k, H, te, ps, spec, cfg); x2 = x.clone(); x2[:, 2] += 0.1   # +10% price
        sens.append((p(k, x2) - p(k, x)).abs().mean().item())
print("NN: mean |change of output| for +10% price at H=c/2:", np.round(np.mean(sens), 4))
