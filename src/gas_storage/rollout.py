"""Run a strategy through the whole year on a batch of paths (shared by SMod and SFMod)."""
from dataclasses import dataclass

import torch
from torch import Tensor

from .config import ModelConfig
from .market import MarketData
from .policy import PolicyNetworks
from .storage import StorageSpec, flow_bounds


@dataclass
class FeatureScale:
    """Normalisation constants for the network inputs, computed once on the TRAINING paths
    and reused unchanged on test / fresh paths (no information from the evaluation data)."""
    price_scale: float      # mean spot over all training paths and days (inputs "S", "F")
    spot_mean: Tensor       # (K,) mean of S_k over the training paths, per day (input "Z")
    spot_std: Tensor        # (K,)
    fwd_mean: Tensor        # (K,) same for the forward (input "ZF"); NaN in the last month
    fwd_std: Tensor         # (K,)

    @classmethod
    def from_data(cls, train: MarketData) -> "FeatureScale":
        return cls(price_scale=float(train.spot.mean()),
                   spot_mean=train.spot.mean(0), spot_std=train.spot.std(0),
                   fwd_mean=train.fwd.mean(0), fwd_std=train.fwd.std(0))


def standardise(x: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    """(x - mean) / std for one day. Zero when std ~ 0 (day 0: all paths start at S_0)
    and where there is no forward (last month: NaN)."""
    if not bool(std > 1e-3):
        return torch.zeros_like(x)
    return torch.nan_to_num((x - mean) / std, nan=0.0)


def build_features(k: int, level: Tensor, market: MarketData, scale: FeatureScale,
                   spec: StorageSpec, cfg: ModelConfig) -> Tensor:
    """(B, n_inputs) normalized inputs, day-k information only (no peeking)."""
    price_scale = scale.price_scale

    K = market.n_days
    columns = []

    for name in cfg.features:
        if name == "k":
            columns.append(torch.full_like(level, k / K))
            #This puts the day in [0, 1] - works better with Sigmoids
            #Makes a row per path in B, using level tensor as template.
        
        elif name == "H":
            #Storage level as a ratio of the storage capacity
            columns.append(level / spec.capacity)
        
        elif name == "S":
            #Today spot price, scaled
            columns.append(market.spot[:,k] / price_scale)

        elif name == "F":
            #Today forward month
            fwd_k = torch.nan_to_num(market.fwd[:, k], nan=0.0)
            columns.append(fwd_k / price_scale)

        elif name == "Z":
            # Spot standardised per day over the training paths: the deviation from the usual
            # price of that day (without it the network ignores price moves, see report)
            columns.append(standardise(market.spot[:, k], scale.spot_mean[k], scale.spot_std[k]))

        elif name == "ZF":
            # Forward standardised per day, 0 in the last month (no forward)
            columns.append(standardise(market.fwd[:, k], scale.fwd_mean[k], scale.fwd_std[k]))
        else:
            raise ValueError(f"Unknown feature: {name}")
        
    # This returns the list of feature rows as a tensor of shape (B,4)
    return torch.stack(columns, dim=1)



@dataclass
class RolloutResult:
    flow: Tensor        # (B, K)    physical flow q_k
    h_spot: Tensor      # (B, K)
    h_fwd: Tensor       # (B, K)    zeros for SMod
    level: Tensor       # (B, K+1)  H_0 ... H_K
    pnl: Tensor         # (B,)      W (scaled)
    pnl_spot: Tensor    # (B,)
    pnl_fwd: Tensor     # (B,)


def rollout(policy: PolicyNetworks, market: MarketData, spec: StorageSpec,
            cfg: ModelConfig, scale: FeatureScale) -> RolloutResult:
    """Simulate the strategy day by day on all B paths in paralle"""
    B, K = market.spot.shape

    # -- Calendar
    month_start = market.month_start
    J = len(month_start) - 1
    month_of_day = torch.zeros(K, dtype=torch.long)
    for j in range(J):
        month_of_day[int(month_start[j]):int(month_start[j+1])] = j
    days_in_month = month_start[1:] - month_start[:-1]

    # -- State
    H = torch.zeros(B)
    d_now = torch.zeros(B) # Daily deliver this month
    d_next = torch.zeros(B) # Daily deliver next month
        
    levels = [H]
    flows, h_spots, h_fwds = [], [], []
    fwd_cash = []

    for k in range(K):
        j = int(month_of_day[k])

        # New month : last month trades become this month delivery
        if k == int(month_start[j]) and k > 0:
            d_now = d_next
            d_next = torch.zeros(B)

        x = build_features(k, H, market, scale, spec, cfg)
        out = policy(k, x)

        # Physical Flow
        lo, hi = flow_bounds(spec, k, H)
        q = lo + out[:, 0] * (hi - lo)
        H = H + q

        h_s = q - d_now

        if cfg.trade_forwards and j <= J - 3:
            n_next = float(days_in_month[j + 1])
            cap = cfg.alpha * spec.capacity / n_next #eq. 16
            if cfg.fwd_cap == "per_trade":
                # each day's trade in [-cap, cap]; trades add up over the month (paper eq. 16)
                h_f = cap * (2.0 * out[:,1] - 1.0) #(0,1) -> [-cap, cap]
            elif cfg.fwd_cap == "cumulative":
                # the TOTAL position for next month in [-cap, cap], i.e. at most alpha*c delivered:
                # the output sets the new position, today's trade is the change
                h_f = cap * (2.0 * out[:,1] - 1.0) - d_next
            else:
                raise ValueError(f"Unknown fwd_cap: {cfg.fwd_cap}")
            d_next = d_next + h_f
            fwd_cash.append(-h_f * market.fwd[:, k] * n_next)
        else:
            h_f = torch.zeros(B)

        flows.append(q)
        levels.append(H)
        h_spots.append(h_s)
        h_fwds.append(h_f)

    flow = torch.stack(flows, dim=1) #(B,K)
    level = torch.stack(levels,dim=1) #(B,K+1) Because it includes the starting level which is zero before any trading
    h_spot = torch.stack(h_spots, dim=1) #(B,K)
    h_fwd = torch.stack(h_fwds, dim=1) #(B,K)

    pnl_spot = -(h_spot * market.spot).sum(dim=1) / cfg.pnl_scale
    
    if fwd_cash:
        pnl_fwd = torch.stack(fwd_cash, dim=1).sum(dim=1) / cfg.pnl_scale
    else:
        pnl_fwd = torch.zeros(B)
    
    pnl = pnl_spot + pnl_fwd

    return RolloutResult(flow=flow, h_spot=h_spot, h_fwd=h_fwd, level=level,
                         pnl=pnl, pnl_spot=pnl_spot, pnl_fwd=pnl_fwd)