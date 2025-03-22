# purged-wf

Lightweight Python framework for leakage-free financial time-series validation and performance attribution. Built for the [NullHypothesisLab-Signal](https://nullhypothesislab-signal.github.io) research archive.

API is still settling — expect small breaking changes through early 2026.

## Features

- **`WalkForwardSplit`** — Rolling or expanding chronological train/test splits with an optional purge gap.
- **`PurgedKFold`** — Contiguous K-Fold cross-validation that removes overlapping label spans (`t1`) and applies a post-test embargo window.
- **`CombinatorialPurgedCV`** — Combinatorial Purged Cross-Validation (`C(N, k)` splits) with chronological out-of-sample path reconstruction (`assemble_paths`).
- **`run_vectorized_backtest`** — Strict next-bar execution with one-way transaction costs (bps), optional trailing volatility targeting, and gross leverage caps.
- **`performance_summary`, `beta_attribution`, `breakeven_cost_bps`** — Sharpe, Sortino, max drawdown, Calmar, 95% VaR/CVaR, OLS alpha/beta decomposition, and breakeven cost per unit of turnover.

Some of the analytics helpers are thin wrappers and will be cleaned up later.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -v
```

```python
import pandas as pd
from purged_wf import CombinatorialPurgedCV, WalkForwardSplit, performance_summary

cpcv = CombinatorialPurgedCV(n_groups=6, n_test_groups=2, embargo_pct=0.01)
for train_idx, test_idx, group_ids in cpcv.split(n_samples=1000):
    ...
```

## License

MIT
