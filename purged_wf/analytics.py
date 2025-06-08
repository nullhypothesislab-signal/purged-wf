"""Automated performance analytics and post-trade attribution."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
import statsmodels.api as sm


def performance_summary(
    returns: pd.Series,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> Dict[str, float]:
    """Compute core risk and return metrics for a daily return series."""
    r = returns.dropna().astype(float)
    if len(r) == 0:
        raise ValueError("Return series is empty.")

    rf_per_period = risk_free_rate / periods_per_year
    excess = r - rf_per_period

    equity = (1.0 + r).cumprod()
    total_return = float(equity.iloc[-1] - 1.0)
    years = len(r) / periods_per_year
    cagr = float(equity.iloc[-1] ** (1.0 / years) - 1.0) if years > 0 else 0.0

    ann_vol = float(r.std(ddof=1) * np.sqrt(periods_per_year))
    sharpe = (
        float(excess.mean() / r.std(ddof=1) * np.sqrt(periods_per_year))
        if r.std(ddof=1) > 0
        else 0.0
    )

    downside = excess[excess < 0.0]
    downside_std = (
        float(np.sqrt(np.mean(downside**2)) * np.sqrt(periods_per_year))
        if len(downside) > 0
        else 0.0
    )
    sortino = (
        float((excess.mean() * periods_per_year) / downside_std)
        if downside_std > 0
        else 0.0
    )

    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    max_dd = float(drawdown.min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0

    var_95 = float(np.percentile(r, 5))
    cvar_95 = float(r[r <= var_95].mean()) if (r <= var_95).any() else var_95

    return {
        "total_return": total_return,
        "cagr": cagr,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "var_95_daily": var_95,
        "cvar_95_daily": cvar_95,
    }


def beta_attribution(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    periods_per_year: int = 252,
) -> Dict[str, float]:
    """Decompose strategy returns into benchmark beta and annualized alpha via OLS."""
    df = pd.concat(
        [strategy_returns.rename("strat"), benchmark_returns.rename("bench")],
        axis=1,
    ).dropna()
    if len(df) < 10:
        raise ValueError("Need at least 10 overlapping observations for attribution.")

    X = sm.add_constant(df["bench"])
    model = sm.OLS(df["strat"], X).fit()

    alpha_daily = float(model.params["const"])
    beta = float(model.params["bench"])
    return {
        "alpha_annualized": alpha_daily * periods_per_year,
        "alpha_tstat": float(model.tvalues["const"]),
        "beta": beta,
        "r_squared": float(model.rsquared),
    }


def breakeven_cost_bps(
    gross_returns: pd.Series,
    turnover: pd.Series,
) -> float:
    """Average gross return per unit of one-way turnover, expressed in basis points."""
    total_turnover = float(turnover.dropna().abs().sum())
    if total_turnover <= 0:
        return 0.0
    total_gross = float(gross_returns.dropna().sum())
    return (total_gross / total_turnover) * 10_000.0
