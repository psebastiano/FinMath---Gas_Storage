"""Named experiments: each one fixes the model, the training and the market.

These are the final experiments: standardised inputs Z / ZF (see rollout.build_features),
trained on 9000 paths and tested on 1000. Earlier runs are in results_previous/ (see the README).
"""
from dataclasses import dataclass, field, replace

from .config import DataConfig, ModelConfig, TrainConfig
from .market import SeasonalOUConfig


@dataclass
class Experiment:
    model: ModelConfig
    train: TrainConfig = field(default_factory=TrainConfig)
    market: SeasonalOUConfig = field(default_factory=SeasonalOUConfig)
    # 10 000 simulated paths, 9000 for training (models and LSMC), 1000 for testing.
    # (The paper uses 1000 paths, 900 / 100: DataConfig(); 100 test paths are too few here.)
    data: DataConfig = field(default_factory=lambda: DataConfig(n_paths=10_000))


EXPERIMENTS = {
    # --- Reproduction of the paper: SMod (r = 3) and SFMod (r = 10) with alpha in {0.1, 0.5}
    "smod":       Experiment(ModelConfig.smod()),
    "sfmod_a0.1": Experiment(ModelConfig.sfmod(alpha=0.1)),
    "sfmod_a0.5": Experiment(ModelConfig.sfmod(alpha=0.5)),
    # --- SMod variants: one network per day, batch size, higher volatility
    "smod_day":   Experiment(replace(ModelConfig.smod(), net_sharing="day")),
    "smod_b128":  Experiment(ModelConfig.smod(), train=TrainConfig(batch_size=128)),
    "smod_hivol": Experiment(ModelConfig.smod(), market=SeasonalOUConfig(vol=0.05)),
    "smod_b256":  Experiment(ModelConfig.smod(), train=TrainConfig(batch_size=256)),
    # --- Forward premium: F = E[spot next month] * exp(premium * tau / 365), i.e. forwards are
    # priced above the expected spot -> forward trading can earn money on average, not only hedge.
    "sfmod_a0.1_prem": Experiment(ModelConfig.sfmod(alpha=0.1), market=SeasonalOUConfig(fwd_premium=0.1)),
    "sfmod_a0.5_prem": Experiment(ModelConfig.sfmod(alpha=0.5), market=SeasonalOUConfig(fwd_premium=0.1)),
    # --- Risk aversion: lower r -> SMod fills the storage and approaches LSMC (risk-neutral value)
    "smod_r1":    Experiment(replace(ModelConfig.smod(), risk_aversion=1.0)),
    "smod_r0.1":  Experiment(replace(ModelConfig.smod(), risk_aversion=0.1)),
    # --- Cumulative forward cap: |total position per delivery month| <= alpha * c.
    # With the per-trade cap (paper eq. 16 read literally) alpha never binds.
    "sfmod_a0.1_cum": Experiment(replace(ModelConfig.sfmod(alpha=0.1), fwd_cap="cumulative")),
    "sfmod_a0.5_cum": Experiment(replace(ModelConfig.sfmod(alpha=0.5), fwd_cap="cumulative")),
    # --- Large forward premium (pi = 1.5 per year, unrealistic): SFMod earns ~3x LSMC, the order of the
    # paper's 3.1x / 3.9x. The mean ranking of alpha depends on the training seed (findings_log.md)
    "sfmod_a0.1_prem1.5": Experiment(ModelConfig.sfmod(alpha=0.1), market=SeasonalOUConfig(fwd_premium=1.5)),
    "sfmod_a0.5_prem1.5": Experiment(ModelConfig.sfmod(alpha=0.5), market=SeasonalOUConfig(fwd_premium=1.5)),
    # --- Cumulative cap + large premium: trading forwards pays, but the total position is bounded by alpha*c
    "sfmod_a0.1_cum_prem1.5": Experiment(replace(ModelConfig.sfmod(alpha=0.1), fwd_cap="cumulative"),
                                         market=SeasonalOUConfig(fwd_premium=1.5)),
    "sfmod_a0.5_cum_prem1.5": Experiment(replace(ModelConfig.sfmod(alpha=0.5), fwd_cap="cumulative"),
                                         market=SeasonalOUConfig(fwd_premium=1.5)),
}

# Main experiments (python main.py --main): the reproduction of the paper's results.
# SMod at r = 3 and r = 0.1 (~LSMC), SFMod with alpha in {0.1, 0.5}, without and with the
# pi = 1.5 premium (~3x LSMC, the order of the paper's SFMod results). All others are investigations.
MAIN_EXPERIMENTS = ["smod", "sfmod_a0.1", "sfmod_a0.5", "smod_r0.1",
                    "sfmod_a0.1_prem1.5", "sfmod_a0.5_prem1.5"]
assert set(MAIN_EXPERIMENTS) <= set(EXPERIMENTS)
