import numpy as np
import pandas as pd

from purged_wf import (
    CombinatorialPurgedCV,
    PurgedKFold,
    WalkForwardSplit,
    beta_attribution,
    breakeven_cost_bps,
    performance_summary,
    run_vectorized_backtest,
)


def test_walk_forward_strict_chronology():
    wf = WalkForwardSplit(train_size=100, test_size=25, purge_gap=5, expanding=False)
    splits = list(wf.split(n_samples=200))
    assert len(splits) == 3
    for train_idx, test_idx in splits:
        assert len(train_idx) == 100
        assert len(test_idx) == 25
        assert train_idx.max() + 5 < test_idx.min()


def test_purged_kfold_removes_overlapping_labels_and_embargo():
    dates = pd.date_range("2020-01-01", periods=100, freq="B")
    t1 = pd.Series(dates + pd.offsets.BDay(5), index=dates)

    pkf = PurgedKFold(n_splits=5, embargo_pct=0.05)
    for train_idx, test_idx in pkf.split(len(dates), t1=t1):
        test_start = dates[test_idx[0]]
        test_end = t1.iloc[test_idx].max()

        for i in train_idx:
            assert not (dates[i] <= test_end and t1.iloc[i] >= test_start)

        if test_idx[-1] < len(dates) - 1:
            embargo_indices = set(range(test_idx[-1] + 1, min(len(dates), test_idx[-1] + 6)))
            assert embargo_indices.isdisjoint(set(train_idx))


def test_cpcv_split_and_path_counts():
    n = 120
    dates = pd.date_range("2021-01-01", periods=n, freq="B")
    rng = np.random.default_rng(42)
    rets = pd.Series(rng.normal(0.0005, 0.01, size=n), index=dates)

    cpcv = CombinatorialPurgedCV(n_groups=6, n_test_groups=2, embargo_pct=0.02)
    assert cpcv.n_splits == 15
    assert cpcv.n_paths == 5

    split_outputs = []
    for train_idx, test_idx, group_ids in cpcv.split(n):
        assert set(train_idx).isdisjoint(set(test_idx))
        split_outputs.append((group_ids, rets.iloc[test_idx]))

    paths = cpcv.assemble_paths(split_outputs, n_samples=n)
    assert len(paths) == 5
    for p in paths:
        assert len(p) == n
        assert p.index.is_monotonic_increasing


def test_backtest_and_analytics_end_to_end():
    rng = np.random.default_rng(7)
    dates = pd.date_range("2022-01-03", periods=260, freq="B")
    rets = pd.DataFrame(
        {
            "A": rng.normal(0.0004, 0.01, size=len(dates)),
            "B": rng.normal(0.0002, 0.01, size=len(dates)),
        },
        index=dates,
    )
    weights = pd.DataFrame({"A": 0.5, "B": -0.5}, index=dates)

    bt = run_vectorized_backtest(rets, weights, cost_bps=5.0, target_ann_vol=0.10)
    assert len(bt) == len(dates)
    assert (bt["cost"] >= 0).all()

    summary = performance_summary(bt["net_return"])
    assert "sharpe" in summary and "max_drawdown" in summary
    assert summary["max_drawdown"] <= 0.0

    attr = beta_attribution(bt["net_return"], rets["A"])
    assert "beta" in attr and "alpha_annualized" in attr

    be_bps = breakeven_cost_bps(bt["gross_return"], bt["turnover"])
    assert np.isfinite(be_bps)
