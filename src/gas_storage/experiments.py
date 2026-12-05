"""Named experiments: each one fixes the model, the training and the market.

These are the final (v2) experiments: standardised inputs Z / ZF (see rollout.build_features).
The earlier v1 runs (without Z / ZF) are in results_v1/ and at the git tag v1-before-normalisation.
"""
from dataclasses import dataclass, field, replace

from .config import ModelConfig, TrainConfig
from .market import SeasonalOUConfig


@dataclass
class Experiment:
    model: ModelConfig
    train: TrainConfig = field(default_factory=TrainConfig)
    market: SeasonalOUConfig = field(default_factory=SeasonalOUConfig)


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
    # --- Large forward premium (pi = 1.5 per year, unrealistic): SFMod earns ~3.3x LSMC, the order of
    # the paper's 3.1x / 3.9x. The alpha ranking is not robust here (v1 inputs: 3.1x / 3.6x; v2: both ~3.3x)
    "sfmod_a0.1_prem1.5": Experiment(ModelConfig.sfmod(alpha=0.1), market=SeasonalOUConfig(fwd_premium=1.5)),
    "sfmod_a0.5_prem1.5": Experiment(ModelConfig.sfmod(alpha=0.5), market=SeasonalOUConfig(fwd_premium=1.5)),
}
