"""Confidence intervals for return levels: delta method, bootstrap, profile.

Three methods are implemented because they disagree, and the way they
disagree is itself the finding.

Delta method. Treats the return level as a smooth function of
(lambda, xi, beta), takes its gradient, and sandwiches the parameter
covariance. It is cheap and gives a symmetric interval. Return levels are
strongly right-skewed functions of xi -- a small increase in the shape moves
the 200-year level a long way -- so a symmetric interval understates the
upper tail and can even produce a lower bound below the threshold.

Bootstrap. Resampling whole years preserves both the uncertainty in the
GPD parameters and the uncertainty in how often storms exceed the threshold,
and it makes no normality assumption. Percentile intervals come out
asymmetric, which is the honest shape for this quantity. Its weakness is
that it cannot represent losses larger than the largest one observed in any
resample, so far-tail intervals are conservative.

Profile likelihood. Reparameterises the model in terms of the return level
itself and inverts the likelihood ratio test. This is the method with the
best coverage for extreme quantiles and it is naturally asymmetric, at the
cost of an optimisation per grid point.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize, stats

from . import config as cfg
from .declustering import runs_decluster
from .gpd import fit_gpd, gpd_nll
from .return_levels import return_level, return_level_gradient

_XI_ZERO_TOL = 1e-6


@dataclass(frozen=True)
class IntervalSet:
    method: str
    return_period: float
    estimate: float
    lower: float
    upper: float

    def as_dict(self) -> dict:
        return {
            "method": self.method,
            "return_period": self.return_period,
            "estimate": self.estimate,
            "lower": self.lower,
            "upper": self.upper,
            "width": self.upper - self.lower,
        }


# --------------------------------------------------------------------------
# Delta method
# --------------------------------------------------------------------------


def parameter_covariance(
    cov_gpd: np.ndarray, rate: float, n_years: float
) -> np.ndarray:
    """Assemble the 3x3 covariance of (lambda, xi, beta).

    Exceedance counts are modelled as Poisson, so with N clusters over
    n_years the rate estimate lambda = N/n_years has Var = lambda/n_years.
    The count is independent of the excess sizes under the Poisson-GPD
    characterisation of the point process, so the off-diagonal blocks are
    zero.
    """
    cov = np.zeros((3, 3))
    cov[0, 0] = rate / n_years
    cov[1:, 1:] = cov_gpd
    return cov


def delta_method_interval(
    m: float,
    threshold: float,
    xi: float,
    beta: float,
    rate: float,
    cov_gpd: np.ndarray,
    n_years: float,
    conf: float = cfg.CONFIDENCE_LEVEL,
) -> IntervalSet:
    est = float(return_level(m, threshold, xi, beta, rate))
    grad = return_level_gradient(m, xi, beta, rate)
    cov = parameter_covariance(cov_gpd, rate, n_years)
    var = float(grad @ cov @ grad)
    if not np.isfinite(var) or var < 0:
        return IntervalSet("delta", m, est, np.nan, np.nan)
    z = stats.norm.ppf(0.5 + conf / 2)
    se = np.sqrt(var)
    return IntervalSet("delta", m, est, est - z * se, est + z * se)


# --------------------------------------------------------------------------
# Bootstrap
# --------------------------------------------------------------------------


def year_block_bootstrap(
    series: pd.Series,
    threshold: float,
    run_length: int,
    periods,
    n_boot: int = cfg.N_BOOTSTRAP,
    seed: int = cfg.RANDOM_SEED,
    conf: float = cfg.CONFIDENCE_LEVEL,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Resample whole years, re-decluster, refit, recompute return levels.

    Resampling years rather than exceedances is what lets the interval carry
    rate uncertainty: a resample that happens to draw several active seasons
    produces both more exceedances and a higher lambda, exactly the joint
    variation that matters for a return level.
    """
    rng = np.random.default_rng(seed)
    periods = np.asarray(periods, dtype=float)

    years = np.array(sorted(pd.DatetimeIndex(series.index).year.unique()))
    n_years = len(years)
    by_year = {y: series[pd.DatetimeIndex(series.index).year == y] for y in years}

    draws = np.full((n_boot, periods.size), np.nan)
    params = np.full((n_boot, 3), np.nan)

    for b in range(n_boot):
        pick = rng.choice(years, size=n_years, replace=True)
        # Re-date each drawn year onto a distinct synthetic year so the
        # concatenated index stays monotone and declustering treats each
        # drawn season as its own block.
        chunks = []
        for k, y in enumerate(pick):
            blk = by_year[y]
            shift = pd.DatetimeIndex(blk.index) + pd.DateOffset(years=int(2000 + k - y))
            chunks.append(pd.Series(blk.to_numpy(), index=shift))
        boot = pd.concat(chunks).sort_index()
        boot = boot[~boot.index.duplicated(keep="first")]

        res = runs_decluster(boot, threshold, run_length)
        if res.n_clusters < 10:
            continue
        try:
            fit = fit_gpd(res.peaks.to_numpy(), threshold)
        except (ValueError, RuntimeError):
            continue
        rate = res.n_clusters / n_years
        params[b] = (rate, fit.xi, fit.beta)
        draws[b] = np.atleast_1d(
            return_level(periods, threshold, fit.xi, fit.beta, rate)
        )

    alpha = (1.0 - conf) / 2
    rows = []
    for j, m in enumerate(periods):
        col = draws[:, j]
        col = col[np.isfinite(col)]
        if col.size < 50:
            rows.append({"return_period": m, "lower": np.nan, "upper": np.nan,
                         "median": np.nan, "n_valid": col.size})
            continue
        rows.append({
            "return_period": m,
            "lower": float(np.quantile(col, alpha)),
            "upper": float(np.quantile(col, 1 - alpha)),
            "median": float(np.median(col)),
            "n_valid": int(col.size),
        })
    return pd.DataFrame(rows), params


def exceedance_bootstrap(
    peaks: np.ndarray,
    threshold: float,
    rate: float,
    periods,
    n_boot: int = cfg.N_BOOTSTRAP,
    seed: int = cfg.RANDOM_SEED,
    conf: float = cfg.CONFIDENCE_LEVEL,
) -> pd.DataFrame:
    """Simpler bootstrap: resample the cluster maxima, hold the rate fixed.

    Reported alongside the year-block version to isolate how much of the
    interval width comes from the GPD parameters alone and how much from the
    frequency of exceedance.
    """
    rng = np.random.default_rng(seed + 1)
    periods = np.asarray(periods, dtype=float)
    x = np.asarray(peaks, dtype=float)
    draws = np.full((n_boot, periods.size), np.nan)

    for b in range(n_boot):
        samp = rng.choice(x, size=x.size, replace=True)
        try:
            fit = fit_gpd(samp, threshold)
        except (ValueError, RuntimeError):
            continue
        draws[b] = np.atleast_1d(
            return_level(periods, threshold, fit.xi, fit.beta, rate)
        )

    alpha = (1.0 - conf) / 2
    rows = []
    for j, m in enumerate(periods):
        col = draws[:, j][np.isfinite(draws[:, j])]
        rows.append({
            "return_period": m,
            "lower": float(np.quantile(col, alpha)) if col.size >= 50 else np.nan,
            "upper": float(np.quantile(col, 1 - alpha)) if col.size >= 50 else np.nan,
            "median": float(np.median(col)) if col.size >= 50 else np.nan,
            "n_valid": int(col.size),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Profile likelihood
# --------------------------------------------------------------------------


def _nll_given_return_level(
    xi: float, x_m: float, y: np.ndarray, m: float, rate: float
) -> float:
    """NLL with beta pinned by the requested return level.

    Inverting x_m = u + (beta/xi)*((m*lambda)^xi - 1) for beta:
        beta = xi * (x_m - u) / ((m*lambda)^xi - 1)
    where (x_m - u) is the excess return level.
    """
    ml = m * rate
    if ml <= 1.0:
        return np.inf
    if abs(xi) < _XI_ZERO_TOL:
        beta = x_m / np.log(ml)
    else:
        denom = ml**xi - 1.0
        if denom == 0:
            return np.inf
        beta = xi * x_m / denom
    if beta <= 0:
        return np.inf
    return gpd_nll(np.array([np.log(beta), xi]), y)


def profile_likelihood_interval(
    peaks: np.ndarray,
    threshold: float,
    m: float,
    rate: float,
    xi_hat: float,
    beta_hat: float,
    conf: float = cfg.CONFIDENCE_LEVEL,
    n_grid: int = 240,
) -> IntervalSet:
    """Invert the likelihood ratio test for the m-year return level.

    The profile deviance 2*(l_hat - l_p(x_m)) is asymptotically chi-square
    with one degree of freedom, so the interval is the set of x_m whose
    profile deviance falls below the chi-square critical value.
    """
    x = np.asarray(peaks, dtype=float)
    y = x[x > threshold] - threshold
    if y.size < 10:
        return IntervalSet("profile", m, np.nan, np.nan, np.nan)

    est = float(return_level(m, threshold, xi_hat, beta_hat, rate))
    nll_hat = gpd_nll(np.array([np.log(beta_hat), xi_hat]), y)
    crit = stats.chi2.ppf(conf, df=1) / 2.0

    def profile(x_m_excess: float) -> float:
        res = optimize.minimize_scalar(
            _nll_given_return_level,
            bounds=(-0.45, 1.5),
            args=(x_m_excess, y, m, rate),
            method="bounded",
            options={"xatol": 1e-8},
        )
        return float(res.fun) if res.success else np.inf

    excess_hat = est - threshold
    grid = np.concatenate([
        np.linspace(excess_hat * 0.15, excess_hat, n_grid // 2, endpoint=False),
        np.linspace(excess_hat, excess_hat * 12.0, n_grid // 2),
    ])
    dev = np.array([2.0 * (profile(g) - nll_hat) for g in grid])

    inside = np.flatnonzero(np.isfinite(dev) & (dev <= 2.0 * crit))
    if inside.size == 0:
        return IntervalSet("profile", m, est, np.nan, np.nan)

    lo = threshold + grid[inside[0]]
    hi = threshold + grid[inside[-1]]
    # An interval that runs to the edge of the grid is not bounded by the
    # data; report it as unbounded above rather than as the grid edge.
    if inside[-1] == grid.size - 1:
        hi = np.inf
    return IntervalSet("profile", m, est, float(lo), float(hi))


def compare_intervals(intervals: list[IntervalSet]) -> pd.DataFrame:
    return pd.DataFrame([iv.as_dict() for iv in intervals])
