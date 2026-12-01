"""Runs declustering of the daily loss series.

A hurricane deposits loss over several consecutive days and several states.
Those daily figures are neither independent nor separate catastrophes, and
feeding them to a GPD as if they were would overstate the exceedance rate and
distort the tail. Runs declustering collapses each storm to a single figure:
its largest day.

The runs method (Smith & Weissman 1994): walking the series in time, an
exceedance of the threshold opens a cluster; the cluster stays open until
`run_length` consecutive observations fall at or below the threshold. The
cluster maximum is retained and everything else is discarded.

Two wrinkles are handled here. The daily calendar has gaps where a year is
missing from the archive, and a cluster must not bridge one -- the series is
split into contiguous blocks and declustered block by block. And the choice
of `run_length` is a judgement call, so `run_length_sensitivity` refits the
whole downstream model across a grid of run lengths.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DeclusterResult:
    peaks: pd.Series          # cluster maxima, indexed by the date they occurred
    cluster_id: pd.Series     # cluster label for every exceedance day
    n_exceedances: int        # raw exceedance days before declustering
    n_clusters: int           # clusters after declustering
    run_length: int
    threshold: float

    @property
    def extremal_index(self) -> float:
        """Runs estimator of the extremal index theta.

        theta = (clusters) / (exceedances). theta = 1 means exceedances arrive
        independently; theta near 0 means they arrive in long bursts. It is
        the reciprocal of the mean cluster size.
        """
        return self.n_clusters / self.n_exceedances if self.n_exceedances else float("nan")

    @property
    def mean_cluster_size(self) -> float:
        return self.n_exceedances / self.n_clusters if self.n_clusters else float("nan")


def _contiguous_blocks(index: pd.DatetimeIndex) -> list[slice]:
    """Split a daily index into runs of consecutive calendar days."""
    if len(index) == 0:
        return []
    gaps = np.flatnonzero(np.diff(index.values.astype("datetime64[D]")).astype(int) != 1)
    starts = np.concatenate([[0], gaps + 1])
    ends = np.concatenate([gaps + 1, [len(index)]])
    return [slice(int(a), int(b)) for a, b in zip(starts, ends)]


def runs_decluster(
    series: pd.Series, threshold: float, run_length: int
) -> DeclusterResult:
    """Apply runs declustering and return one maximum per cluster."""
    if run_length < 1:
        raise ValueError("run_length must be at least 1 day")

    peak_dates: list[pd.Timestamp] = []
    peak_values: list[float] = []
    exc_dates: list[pd.Timestamp] = []
    exc_labels: list[int] = []
    next_label = 0
    n_exceed = 0

    for blk in _contiguous_blocks(pd.DatetimeIndex(series.index)):
        vals = series.to_numpy()[blk]
        dates = pd.DatetimeIndex(series.index)[blk]
        above = vals > threshold
        n_exceed += int(above.sum())

        i = 0
        n = len(vals)
        while i < n:
            if not above[i]:
                i += 1
                continue
            # Open a cluster at i; extend while a gap of >= run_length
            # non-exceedances has not yet occurred.
            start = i
            last_exc = i
            j = i + 1
            while j < n and (j - last_exc) <= run_length:
                if above[j]:
                    last_exc = j
                j += 1
            seg = slice(start, last_exc + 1)
            k = int(np.argmax(vals[seg])) + start
            peak_dates.append(dates[k])
            peak_values.append(float(vals[k]))
            for m in range(start, last_exc + 1):
                if above[m]:
                    exc_dates.append(dates[m])
                    exc_labels.append(next_label)
            next_label += 1
            i = last_exc + 1

    peaks = pd.Series(peak_values, index=pd.DatetimeIndex(peak_dates, name="date"),
                      name="loss").sort_index()
    clusters = pd.Series(exc_labels, index=pd.DatetimeIndex(exc_dates, name="date"),
                         name="cluster_id").sort_index()
    return DeclusterResult(
        peaks=peaks,
        cluster_id=clusters,
        n_exceedances=n_exceed,
        n_clusters=len(peaks),
        run_length=run_length,
        threshold=threshold,
    )


def storm_maxima(series: pd.Series, separation_days: int) -> pd.DataFrame:
    """Collapse non-zero days into storm-level maxima, ignoring any threshold.

    This is a descriptive view used for the top-events table, not for fitting:
    threshold selection below re-declusters at each candidate threshold so
    that declustering and the threshold stay mutually consistent. Two
    non-zero days separated by more than `separation_days` belong to
    different storms.
    """
    nonzero = series[series > 0]
    if nonzero.empty:
        return pd.DataFrame(columns=["peak_date", "loss", "total_loss", "n_days"])

    dates = pd.DatetimeIndex(nonzero.index)
    gaps = np.diff(dates.values.astype("datetime64[D]")).astype(int)
    labels = np.cumsum(np.concatenate([[0], (gaps > separation_days).astype(int)]))

    frame = pd.DataFrame(
        {"date": dates, "loss": nonzero.to_numpy(), "cluster": labels}
    )
    agg = frame.groupby("cluster").agg(
        peak_date=("loss", lambda s: frame.loc[s.index, "date"].iloc[int(np.argmax(s.to_numpy()))]),
        loss=("loss", "max"),
        total_loss=("loss", "sum"),
        n_days=("loss", "size"),
        start_date=("date", "min"),
        end_date=("date", "max"),
    )
    return agg.sort_values("loss", ascending=False).reset_index(drop=True)


def run_length_sensitivity(
    series: pd.Series,
    threshold: float,
    run_lengths,
    fit_fn=None,
) -> pd.DataFrame:
    """Refit across a grid of run lengths.

    `fit_fn` takes the cluster maxima and the threshold and returns a dict of
    whatever downstream quantities matter (xi, beta, return levels). Passing
    None reports the declustering diagnostics alone.
    """
    rows = []
    for r in run_lengths:
        res = runs_decluster(series, threshold, r)
        row = {
            "run_length": r,
            "n_exceedances": res.n_exceedances,
            "n_clusters": res.n_clusters,
            "extremal_index": res.extremal_index,
            "mean_cluster_size": res.mean_cluster_size,
        }
        if fit_fn is not None and res.n_clusters > 0:
            row.update(fit_fn(res.peaks, threshold))
        rows.append(row)
    return pd.DataFrame(rows)
