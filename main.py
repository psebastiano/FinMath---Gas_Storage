"""Reproduce every figure and table of the report: python main.py"""
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # only save figures to files, never open windows
import matplotlib.pyplot as plt
import torch

from gas_storage.benchmarks import intrinsic_lp, lsmc_apply, lsmc_fit, plan_pnl
from gas_storage.config import DataConfig
from gas_storage.evaluate import (plot_levels, plot_market, plot_pnl_box, plot_pnl_hist,
                                  summary_stats)
from gas_storage.experiments import EXPERIMENTS
from gas_storage.market import SeasonalOUSimulator, make_data
from gas_storage.policy import PolicyNetworks, make_day_to_net
from gas_storage.rollout import rollout
from gas_storage.storage import StorageSpec
from gas_storage.train import train

RESULTS = Path("results")


def prepare_market(market_cfg):
    """Simulate the data for one market config and run the benchmarks on it (once)."""
    simulator = SeasonalOUSimulator(market_cfg)
    train_data, test_data = make_data(simulator, DataConfig())
    spec = StorageSpec.paper(K=train_data.n_days)
    expected = simulator.expected_spot().numpy()

    q_intr, _ = intrinsic_lp(expected, spec)            # fixed plan on E[S_k]
    lsmc_policy = lsmc_fit(train_data, spec)            # fitted on the training paths only
    bench = {}
    for split, data in [("train", train_data), ("test", test_data)]:
        bench[split] = {
            "intrinsic": plan_pnl(q_intr, data.spot.double().numpy(), spec),
            "LSMC": lsmc_apply(lsmc_policy, data, spec)[0],
        }
    return {"simulator": simulator, "train": train_data, "test": test_data,
            "spec": spec, "expected": expected, "bench": bench}


def run_model(name, exp, mkt):
    """Build the networks, train them, evaluate on train and test paths."""
    print(f"\n=== {name} ===")
    torch.manual_seed(exp.train.seed)                   # network initialization

    n_outputs = 2 if exp.model.trade_forwards else 1
    day_to_net = make_day_to_net(mkt["train"].month_start, exp.model.net_sharing)
    policy = PolicyNetworks(len(exp.model.features), n_outputs, day_to_net,
                            exp.model.hidden, exp.model.n_hidden_layers)

    history = train(policy, mkt["train"], mkt["spec"], exp.model, exp.train, mkt["simulator"])

    with torch.no_grad():
        res_train = rollout(policy, mkt["train"], mkt["spec"], exp.model, history["price_scale"])
        res_test = rollout(policy, mkt["test"], mkt["spec"], exp.model, history["price_scale"])
    print(f"  max |H_K| on test: {res_test.level[:, -1].abs().max():.2e}")
    return policy, history, res_train, res_test


def save_results(name, exp, mkt, policy, history, res_train, res_test):
    """Everything about one experiment goes into results/<name>/."""
    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    r = exp.model.risk_aversion

    # 1. The config that produced these results, and the trained weights
    config = {"model": asdict(exp.model), "train": asdict(exp.train), "market": asdict(exp.market)}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    torch.save(policy.state_dict(), out / "policy.pt")

    # 2. Statistics: this model next to the benchmarks, on train and test
    pnls = {split: {name: res.pnl, **mkt["bench"][split]}
            for split, res in [("train", res_train), ("test", res_test)]}
    stats = {split: {m: summary_stats(p, r) for m, p in pnls[split].items()} for split in pnls}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    for m, s in stats["test"].items():
        print(f"  test {m:12s} mean {s['mean']:6.3f}  std {s['std']:6.3f}  CE {s['CE']:6.3f}")

    # 3. Figures
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    plot_levels(res_test, mkt["spec"], ax=axes[0, 0])
    axes[0, 1].plot(history["loss"])
    axes[0, 1].set(xlabel="epoch", ylabel="loss = -CE", title="Training loss")
    plot_pnl_hist(pnls["train"], ax=axes[1, 0])
    axes[1, 0].set_title("Terminal P&L, training set")
    plot_pnl_hist(pnls["test"], ax=axes[1, 1])
    axes[1, 1].set_title("Terminal P&L, test set")
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(out / "results.png", dpi=120)
    plt.close(fig)

    fig = plot_market(mkt["train"], expected=mkt["expected"])
    fig.savefig(out / "market.png", dpi=120)
    plt.close(fig)
    return stats


def main() -> None:
    markets = {}             # one simulation + benchmarks per distinct market config
    all_stats = {}
    test_pnls = {}           # per market: all models' test P&L, for the comparison boxplot

    for name, exp in EXPERIMENTS.items():
        key = repr(exp.market)
        if key not in markets:
            print(f"\n--- new market: {exp.market}")
            markets[key] = prepare_market(exp.market)
            test_pnls[key] = dict(markets[key]["bench"]["test"])
        mkt = markets[key]

        policy, history, res_train, res_test = run_model(name, exp, mkt)
        all_stats[name] = save_results(name, exp, mkt, policy, history, res_train, res_test)
        test_pnls[key][name] = res_test.pnl

    # Summary over all experiments
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "all_stats.json").write_text(json.dumps(all_stats, indent=2))
    for i, (key, pnls) in enumerate(test_pnls.items()):
        fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(pnls)), 5))
        plot_pnl_box(pnls, ax=ax)
        ax.set_title(f"Terminal P&L, test set (market {i})")
        fig.tight_layout()
        fig.savefig(RESULTS / f"comparison_market{i}.png", dpi=120)
        plt.close(fig)
    print(f"\nAll results in {RESULTS.resolve()}")


if __name__ == "__main__":
    main()
