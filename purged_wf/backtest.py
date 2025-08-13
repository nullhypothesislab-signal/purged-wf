"""Next-bar vectorized backtester with explicit transaction costs and volatility targeting."""

from __future__ import annotations

import numpy as np
import pandas as pd


def run_vectorized_backtest(
    asset_returns: pd.DataFrame,
    target_weights: pd.DataFrame,
    cost_bps: float = 5.0,
    target_ann_vol: float | None = None,
    vol_lookback: int = 20,
    max_leverage: float = 2.0,
) -> pd.DataFrame:
    """Run a strict next-bar backtest (weights at bar t earn returns at bar t+1)."""
    rets, weights = asset_returns.align(target_weights, join="inner")
    weights = weights.fillna(0.0)

    held_weights = weights.shift(1).fillna(0.0)

    if target_ann_vol is not None:
        raw_port_ret = (held_weights * rets).sum(axis=1)
        realized_vol = raw_port_ret.rolling(vol_lookback).std(ddof=1) * np.sqrt(252)
        scale = (target_ann_vol / realized_vol.replace(0.0, np.nan)).shift(1).fillna(1.0)
        scaled = held_weights.mul(scale, axis=0)
        gross_lev = scaled.abs().sum(axis=1)
        cap_factor = np.minimum(1.0, max_leverage / gross_lev.replace(0.0, np.nan)).fillna(1.0)
        held_weights = scaled.mul(cap_factor, axis=0)

    turnover = held_weights.diff().abs().sum(axis=1).fillna(held_weights.abs().sum(axis=1))
    gross_return = (held_weights * rets).sum(axis=1)
    cost = turnover * (cost_bps / 10_000.0)
    net_return = gross_return - cost
    equity = (1.0 + net_return).cumprod()

    return pd.DataFrame(
        {
            "gross_return": gross_return,
            "turnover": turnover,
            "cost": cost,
            "net_return": net_return,
            "equity": equity,
        }
    )
