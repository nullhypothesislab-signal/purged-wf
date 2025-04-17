"""Leakage-free time-series cross-validation splitters.

Implements:
- WalkForwardSplit (rolling or expanding chronological splits)
- PurgedKFold (contiguous K-fold with label-overlap purging and post-test embargo)
- CombinatorialPurgedCV (CPCV with purged/embargoed splits and path reconstruction)
"""

from __future__ import annotations

from itertools import combinations
from math import comb
from typing import Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd


def _resolve_times(
    n_samples: int,
    t1: Optional[pd.Series],
) -> Tuple[np.ndarray, np.ndarray]:
    """Return integer/timestamp arrays (start_times, end_times) for each observation."""
    if t1 is None:
        idx = np.arange(n_samples)
        return idx, idx
    if len(t1) != n_samples:
        raise ValueError(f"t1 length ({len(t1)}) must match n_samples ({n_samples}).")
    starts = np.asarray(t1.index)
    ends = np.asarray(t1.values)
    return starts, ends


def _purge_and_embargo(
    n_samples: int,
    test_indices: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    embargo_pct: float,
) -> np.ndarray:
    """Drop training samples overlapping test label spans or falling in post-test embargo."""
    is_train = np.ones(n_samples, dtype=bool)
    is_train[test_indices] = False

    test_sorted = np.sort(test_indices)
    breaks = np.where(np.diff(test_sorted) > 1)[0] + 1
    blocks = np.split(test_sorted, breaks)

    embargo_bars = int(np.ceil(n_samples * embargo_pct))

    for block in blocks:
        block_start_time = starts[block[0]]
        block_end_time = np.max(ends[block])

        overlap = (starts <= block_end_time) & (ends >= block_start_time)
        is_train[overlap] = False

        if embargo_bars > 0:
            embargo_start = block[-1] + 1
            embargo_end = min(n_samples, embargo_start + embargo_bars)
            is_train[embargo_start:embargo_end] = False

    return np.where(is_train)[0]


class WalkForwardSplit:
    """Chronological walk-forward splitter with optional purge gap between train and test."""

    def __init__(
        self,
        train_size: int,
        test_size: int,
        step_size: Optional[int] = None,
        expanding: bool = False,
        purge_gap: int = 0,
    ) -> None:
        if train_size <= 0 or test_size <= 0:
            raise ValueError("train_size and test_size must be positive integers.")
        if purge_gap < 0:
            raise ValueError("purge_gap must be >= 0.")
        self.train_size = train_size
        self.test_size = test_size
        self.step_size = step_size or test_size
        self.expanding = expanding
        self.purge_gap = purge_gap

    def split(self, n_samples: int) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """Yield (train_idx, test_idx) pairs strictly forward in time."""
        test_start = self.train_size + self.purge_gap
        while test_start + self.test_size <= n_samples:
            train_end = test_start - self.purge_gap
            train_start = 0 if self.expanding else train_end - self.train_size
            train_idx = np.arange(train_start, train_end)
            test_idx = np.arange(test_start, test_start + self.test_size)
            yield train_idx, test_idx
            test_start += self.step_size


class PurgedKFold:
    """Contiguous K-Fold cross-validation with label-overlap purging and embargo."""

    def __init__(self, n_splits: int = 5, embargo_pct: float = 0.01) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2.")
        if not 0.0 <= embargo_pct < 0.5:
            raise ValueError("embargo_pct must be in [0.0, 0.5).")
        self.n_splits = n_splits
        self.embargo_pct = embargo_pct

    def split(
        self,
        n_samples: int,
        t1: Optional[pd.Series] = None,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """Yield (train_idx, test_idx) with overlapping train labels purged."""
        starts, ends = _resolve_times(n_samples, t1)
        folds = np.array_split(np.arange(n_samples), self.n_splits)

        for test_idx in folds:
            train_idx = _purge_and_embargo(
                n_samples=n_samples,
                test_indices=test_idx,
                starts=starts,
                ends=ends,
                embargo_pct=self.embargo_pct,
            )
            yield train_idx, test_idx


class CombinatorialPurgedCV:
    """Combinatorial Purged Cross-Validation (CPCV)."""

    def __init__(
        self,
        n_groups: int = 6,
        n_test_groups: int = 2,
        embargo_pct: float = 0.01,
    ) -> None:
        if n_groups < 3:
            raise ValueError("n_groups must be >= 3.")
        if not 1 <= n_test_groups < n_groups:
            raise ValueError("n_test_groups must be between 1 and n_groups - 1.")
        if not 0.0 <= embargo_pct < 0.5:
            raise ValueError("embargo_pct must be in [0.0, 0.5).")
        self.n_groups = n_groups
        self.n_test_groups = n_test_groups
        self.embargo_pct = embargo_pct

    @property
    def n_splits(self) -> int:
        return comb(self.n_groups, self.n_test_groups)

    @property
    def n_paths(self) -> int:
        """Number of complete backtest paths formed across all splits."""
        return (self.n_splits * self.n_test_groups) // self.n_groups

    def split(
        self,
        n_samples: int,
        t1: Optional[pd.Series] = None,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray, Tuple[int, ...]]]:
        """Yield (train_idx, test_idx, test_group_ids) for each C(N, k) split."""
        starts, ends = _resolve_times(n_samples, t1)
        groups = np.array_split(np.arange(n_samples), self.n_groups)

        for test_group_ids in combinations(range(self.n_groups), self.n_test_groups):
            test_idx = np.concatenate([groups[g] for g in test_group_ids])
            train_idx = _purge_and_embargo(
                n_samples=n_samples,
                test_indices=test_idx,
                starts=starts,
                ends=ends,
                embargo_pct=self.embargo_pct,
            )
            yield train_idx, test_idx, test_group_ids

    def assemble_paths(
        self,
        split_returns: List[Tuple[Tuple[int, ...], pd.Series]],
        n_samples: int,
    ) -> List[pd.Series]:
        """Stitch out-of-sample test-group returns from each split into complete paths."""
        groups = np.array_split(np.arange(n_samples), self.n_groups)
        group_slots: List[List[pd.Series]] = [[] for _ in range(self.n_groups)]

        for test_group_ids, ret_series in split_returns:
            offset = 0
            for g in test_group_ids:
                g_len = len(groups[g])
                group_slots[g].append(ret_series.iloc[offset : offset + g_len])
                offset += g_len

        paths: List[pd.Series] = []
        for path_i in range(self.n_paths):
            pieces = [group_slots[g][path_i] for g in range(self.n_groups)]
            paths.append(pd.concat(pieces).sort_index())
        return paths
