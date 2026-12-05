"""Named experiments: each one fixes the model, the training and the market."""
from dataclasses import dataclass, field, replace

from .config import ModelConfig, TrainConfig
from .market import SeasonalOUConfig


@dataclass
class Experiment:
    model: ModelConfig
    train: TrainConfig = field(default_factory=TrainConfig)
    market: SeasonalOUConfig = field(default_factory=SeasonalOUConfig)


EXPERIMENTS = {
    "smod":       Experiment(ModelConfig.smod()),
    "sfmod_a0.1": Experiment(ModelConfig.sfmod(alpha=0.1)),
    "sfmod_a0.5": Experiment(ModelConfig.sfmod(alpha=0.5)),
    "smod_day":   Experiment(replace(ModelConfig.smod(), net_sharing="day")),
    "smod_b128":  Experiment(ModelConfig.smod(), train=TrainConfig(batch_size=128)),
    "smod_hivol": Experiment(ModelConfig.smod(), market=SeasonalOUConfig(vol=0.05)),
    "smod_b256":  Experiment(ModelConfig.smod(), train=TrainConfig(batch_size=256)),
    # Forward premium: F = E[spot next month] * exp(premium * tau / 365), i.e. forwards are
    # priced above the expected spot -> forward trading can earn money on average, not only hedge.
    "sfmod_a0.1_prem": Experiment(ModelConfig.sfmod(alpha=0.1), market=SeasonalOUConfig(fwd_premium=0.1)),
    "sfmod_a0.5_prem": Experiment(ModelConfig.sfmod(alpha=0.5), market=SeasonalOUConfig(fwd_premium=0.1)),
}
