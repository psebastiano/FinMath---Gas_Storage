"""Reproduce every figure and table of the report: python main.py"""
import json
import sys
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
from gas_storage.rollout import FeatureScale, rollout
from gas_storage.storage import StorageSpec
from gas_storage.train import train

RESULTS = Path("results")
FRESH_PATHS = 10_000      # extra out-of-sample evaluation: 100 test paths are too few for risky strategies
FRESH_SEED = 1            # different from DataConfig.seed = 0 (training / test data)


def prepare_market(market_cfg):
    """Simulate the data for one market config and run the benchmarks on it (once).

    train / test: the paper's 1000 paths split 900 / 100. fresh: 10 000 new paths, used only for
    evaluation (models and LSMC are fitted on the training paths only).
    """
    simulator = SeasonalOUSimulator(market_cfg)
    train_data, test_data = make_data(simulator, DataConfig())
    fresh_data = simulator.simulate(FRESH_PATHS, seed=FRESH_SEED)
    spec = StorageSpec.paper(K=train_data.n_days)
    expected = simulator.expected_spot().numpy()

    q_intr, _ = intrinsic_lp(expected, spec)            # fixed plan on E[S_k]
    lsmc_policy = lsmc_fit(train_data, spec)            # fitted on the training paths only
    bench = {}
    for split, data in [("train", train_data), ("test", test_data), ("fresh", fresh_data)]:
        bench[split] = {
            "intrinsic": plan_pnl(q_intr, data.spot.double().numpy(), spec),
            "LSMC": lsmc_apply(lsmc_policy, data, spec)[0],
        }
    return {"simulator": simulator, "train": train_data, "test": test_data, "fresh": fresh_data,
            "spec": spec, "expected": expected, "bench": bench}


def experiment_config(exp) -> dict:
    """The full config of an experiment, as plain JSON types (tuples -> lists)."""
    config = {"model": asdict(exp.model), "train": asdict(exp.train), "market": asdict(exp.market)}
    return json.loads(json.dumps(config))


def run_model(name, folder, exp, mkt, retrain=False):
    """Build the networks, train them (or reload them if already trained), evaluate on train, test, fresh."""
    print(f"\n=== {name} ===")
    torch.manual_seed(exp.train.seed)                   # network initialization

    n_outputs = 2 if exp.model.trade_forwards else 1
    day_to_net = make_day_to_net(mkt["train"].month_start, exp.model.net_sharing)
    policy = PolicyNetworks(len(exp.model.features), n_outputs, day_to_net,
                            exp.model.hidden, exp.model.n_hidden_layers)

    # Reuse a trained model only if it was trained with exactly this config
    out = RESULTS / folder
    saved = [out / f for f in ("config.json", "policy.pt", "loss.json")]
    if not retrain and all(f.exists() for f in saved) \
            and json.loads(saved[0].read_text()) == experiment_config(exp):
        print(f"  reusing the trained model in {out}")
        policy.load_state_dict(torch.load(saved[1]))
        history = {"loss": json.loads(saved[2].read_text()),
                   "scale": FeatureScale.from_data(mkt["train"])}   # as computed in train()
    else:
        history = train(policy, mkt["train"], mkt["spec"], exp.model, exp.train, mkt["simulator"])

    with torch.no_grad():
        res = {split: rollout(policy, mkt[split], mkt["spec"], exp.model, history["scale"])
               for split in ("train", "test", "fresh")}
    print(f"  max |H_K| on fresh paths: {res['fresh'].level[:, -1].abs().max():.2e}")
    return policy, history, res


def save_results(name, folder, exp, mkt, policy, history, res):
    """Everything about one experiment goes into results/<folder>/, e.g. results/01_smod/."""
    out = RESULTS / folder
    out.mkdir(parents=True, exist_ok=True)
    r = exp.model.risk_aversion

    # 1. The config that produced these results, and the trained weights
    (out / "config.json").write_text(json.dumps(experiment_config(exp), indent=2))
    torch.save(policy.state_dict(), out / "policy.pt")
    (out / "loss.json").write_text(json.dumps(history["loss"]))

    # 2. Statistics: this model next to the benchmarks, on train, test and the fresh paths
    pnls = {split: {name: res[split].pnl, **mkt["bench"][split]} for split in res}
    stats = {split: {m: summary_stats(p, r) for m, p in pnls[split].items()} for split in pnls}
    fill = {split: float((res[split].level.max(1).values / mkt["spec"].capacity).mean()) for split in res}
    stats["mean_peak_fill"] = fill                       # mean over paths of max_k H_k / c
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    for split in ("test", "fresh"):
        for m, s in stats[split].items():
            print(f"  {split:5s} {m:12s} mean {s['mean']:6.3f}  std {s['std']:6.3f}  CE {s['CE']:6.3f}")

    # 3. Figures
    fig, axes = plt.subplot_mosaic([["lev", "lev", "lev", "loss", "loss", "loss"],
                                    ["tr", "tr", "te", "te", "fr", "fr"]], figsize=(18, 9))
    plot_levels(res["test"], mkt["spec"], ax=axes["lev"])
    axes["loss"].plot(history["loss"], color="C0", lw=1, label=f"{name} (minibatch)")
    for i, m in enumerate(mkt["bench"]["train"]):           # benchmarks' -CE, same r, train set
        axes["loss"].axhline(-stats["train"][m]["CE"], color=f"C{i + 1}", ls="--", label=f"{m} (-CE)")
    axes["loss"].set(xlabel="epoch", ylabel="loss = -CE [M EUR]",
                     title=f"Training loss (r = {r:g}), lower is better")
    axes["loss"].legend(loc="upper right")
    for key, split, title in [("tr", "train", "training set (900)"), ("te", "test", "test set (100)"),
                              ("fr", "fresh", f"fresh paths ({FRESH_PATHS})")]:
        plot_pnl_hist(pnls[split], ax=axes[key])
        axes[key].set_title(f"Terminal P&L, {title}")
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(out / "results.png", dpi=120)
    plt.close(fig)

    fig = plot_market(mkt["train"], expected=mkt["expected"])
    fig.savefig(out / "market.png", dpi=120)
    plt.close(fig)
    return stats


def main(retrain: bool = False, only: list[str] | None = None) -> None:
    markets = {}             # one simulation + benchmarks per distinct market config
    all_stats = {}
    fresh_pnls = {}          # per market: all models' P&L on the fresh paths, for the comparison boxplot

    for i, (name, exp) in enumerate(EXPERIMENTS.items(), start=1):
        if only and name not in only:
            continue
        folder = f"{i:02d}_{name}"       # numbered: folders sort in the order of EXPERIMENTS
        key = repr(exp.market)
        if key not in markets:
            print(f"\n--- new market: {exp.market}")
            markets[key] = prepare_market(exp.market)
            fresh_pnls[key] = dict(markets[key]["bench"]["fresh"])
        mkt = markets[key]

        policy, history, res = run_model(name, folder, exp, mkt, retrain)
        all_stats[name] = save_results(name, folder, exp, mkt, policy, history, res)
        fresh_pnls[key][name] = res["fresh"].pnl

    if only:                 # partial run (e.g. several in parallel): no summary files
        return

    # Summary over all experiments
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "all_stats.json").write_text(json.dumps(all_stats, indent=2))
    for i, (key, pnls) in enumerate(fresh_pnls.items()):
        fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(pnls)), 5))
        plot_pnl_box(pnls, ax=ax)
        ax.set_title(f"Terminal P&L, {FRESH_PATHS} fresh paths (market {i}: {key})", fontsize=9)
        fig.tight_layout()
        fig.savefig(RESULTS / f"comparison_market{i}.png", dpi=120)
        plt.close(fig)
    print(f"\nAll results in {RESULTS.resolve()}")


if __name__ == "__main__":
    # python main.py                  : run all experiments (reuses already trained models)
    # python main.py --retrain        : train everything again
    # python main.py --only smod,sfmod_a0.1 : run only these experiments (no summary files)
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
    main(retrain="--retrain" in sys.argv, only=only)
