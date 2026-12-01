"""Threshold selection for the peaks-over-threshold model.

Choosing u is the central bias-variance trade-off in POT. Too low and the
GPD limit has not taken hold, so the fit is biased. Too high and few
exceedances survive, so the estimates are noisy. Neither error announces
itself in the fitted numbers, which is why the choice is made from
diagnostics rather than from an automatic rule.

Two standard diagnostics are computed here.

Mean residual life. If the GPD holds above some u0 with shape xi < 1, then
for all u > u0 the mean excess is linear in u:

    E[X - u | X > u] = (beta_u0 + xi*(u - u0)) / (1 - xi)

so the empirical mean excess plotted against u should be roughly straight
above the point where the model becomes valid.

Parameter stability. Fitting the GPD at a range of thresholds, the shape xi
and the modified scale beta* = beta - xi*u are both constant in u once the
model holds. Plotting them with confidence intervals shows the level above
which they stop drifting.

Because declustering itself depends on the threshold, every candidate u here
is re-declustered at that u rather than declustered once at some fixed level.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config as cfg
from .declustering import runs_decluster
from .gpd import fit_gpd


def mean_residual_life(
    x: np.ndarray, thresholds: np.ndarray, conf: float = cfg.CONFIDENCE_LEVEL
) -> pd.DataFrame:
    """Empirical mean excess with normal-approximation confidence bands."""
    x = np.asarray(x, dtype=float)
    z = stats.norm.ppf(0.5 + conf / 2)
    rows = []
    for u in thresholds:
        exc = x[x > u] - u
        n = exc.size
        if n < 2:
            rows.append({"threshold": u, "n": n, "mean_excess": np.nan,
                         "lower": np.nan, "upper": np.nan})
            continue
        m = exc.mean()
        se = exc.std(ddof=1) / np.sqrt(n)
        rows.append({"threshold": u, "n": n, "mean_excess": m,
                     "lower": m - z * se, "upper": m + z * se})
    return pd.DataFrame(rows)


def parameter_stability(
    series: pd.Series,
    thresholds: np.ndarray,
    run_length: int,
    n_years: float,
    conf: float = cfg.CONFIDENCE_LEVEL,
    min_exceedances: int = cfg.MIN_EXCEEDANCES,
    fit_floor: int = 15,
) -> pd.DataFrame:
    """Refit the GPD at every candidate threshold, re-declustering each time.

    Fits are attempted down to `fit_floor` clusters, below `min_exceedances`,
    so the stability plot shows what happens above the usable range as well.
    Those rows carry `eligible = False` and are excluded from selection: they
    are there to be looked at, not chosen.
    """
    z = stats.norm.ppf(0.5 + conf / 2)
    rows = []
    for u in thresholds:
        res = runs_decluster(series, u, run_length)
        n_clust = res.n_clusters
        base = {
            "threshold": u,
            "n_clusters": n_clust,
            "n_exceedance_days": res.n_exceedances,
            "extremal_index": res.extremal_index,
            "rate_per_year": n_clust / n_years,
        }
        base["eligible"] = n_clust >= min_exceedances
        if n_clust < fit_floor:
            rows.append({**base, "xi": np.nan, "beta": np.nan,
                         "modified_scale": np.nan, "xi_lower": np.nan,
                         "xi_upper": np.nan, "ms_lower": np.nan,
                         "ms_upper": np.nan, "converged": False})
            continue
        try:
            fit = fit_gpd(res.peaks.to_numpy(), u)
        except (ValueError, RuntimeError):
            rows.append({**base, "xi": np.nan, "beta": np.nan,
                         "modified_scale": np.nan, "xi_lower": np.nan,
                         "xi_upper": np.nan, "ms_lower": np.nan,
                         "ms_upper": np.nan, "converged": False})
            continue

        # Var(beta*) = Var(beta) - 2u Cov(beta,xi) + u^2 Var(xi), from
        # beta* = beta - xi*u and the delta method.
        var_ms = (
            fit.cov[1, 1] - 2.0 * u * fit.cov[0, 1] + u * u * fit.cov[0, 0]
        )
        se_ms = float(np.sqrt(var_ms)) if np.isfinite(var_ms) and var_ms > 0 else np.nan
        rows.append({
            **base,
            "xi": fit.xi,
            "beta": fit.beta,
            "modified_scale": fit.modified_scale,
            "xi_lower": fit.xi - z * fit.se_xi,
            "xi_upper": fit.xi + z * fit.se_xi,
            "ms_lower": fit.modified_scale - z * se_ms,
            "ms_upper": fit.modified_scale + z * se_ms,
            "converged": fit.converged,
        })
    return pd.DataFrame(rows)


def suggest_threshold(
    stability: pd.DataFrame,
    min_exceedances: int = cfg.MIN_EXCEEDANCES,
    t_cut: float = 2.0,
) -> dict:
    """Propose a threshold, as a starting point for a judged decision.

    The naive rule -- take the lowest u whose xi lies inside every higher
    threshold's confidence interval -- is useless here. At high thresholds
    the intervals on xi are half a unit wide, so almost any low threshold
    sits "inside" them and the rule fires immediately, at a threshold where
    xi is still drifting hard.

    This rule tests for the drift directly. For each candidate u, regress
    xi_hat on the threshold across all candidates at or above u, weighting
    by 1/se(xi)^2, and take the lowest u at which the slope is no longer
    significantly different from zero. That is the "xi stops trending"
    condition the stability plot is read for, made explicit.

    It is still only a suggestion. The threshold actually used is recorded
    in config.THRESHOLD_OVERRIDE so the final choice is a stated decision
    rather than whatever the rule happened to return.
    """
    ok = stability.loc[
        stability["converged"]
        & stability.get("eligible", stability["n_clusters"] >= min_exceedances)
        & stability["xi"].notna()
        & stability["xi_upper"].notna()
    ].reset_index(drop=True)
    if len(ok) < 4:
        return {"threshold": np.nan, "reason": "too few usable candidate thresholds",
                "n_candidates": int(len(ok))}

    se = (ok["xi_upper"] - ok["xi"]) / stats.norm.ppf(0.5 + cfg.CONFIDENCE_LEVEL / 2)
    ok = ok.assign(se_xi=se.replace(0, np.nan))

    for i in range(len(ok) - 3):
        sub = ok.loc[i:]
        x = sub["threshold"].to_numpy(dtype=float)
        y = sub["xi"].to_numpy(dtype=float)
        w = 1.0 / np.square(sub["se_xi"].to_numpy(dtype=float))
        good = np.isfinite(w) & np.isfinite(y)
        if good.sum() < 4:
            continue
        x, y, w = x[good], y[good], w[good]

        xm = np.average(x, weights=w)
        ym = np.average(y, weights=w)
        sxx = np.sum(w * (x - xm) ** 2)
        if sxx <= 0:
            continue
        slope = np.sum(w * (x - xm) * (y - ym)) / sxx
        resid = y - (ym + slope * (x - xm))
        dof = good.sum() - 2
        s2 = np.sum(w * resid**2) / dof
        se_slope = np.sqrt(s2 / sxx)
        t = slope / se_slope if se_slope > 0 else np.inf

        if abs(t) < t_cut:
            return {
                "threshold": float(ok.loc[i, "threshold"]),
                "n_clusters": int(ok.loc[i, "n_clusters"]),
                "xi": float(ok.loc[i, "xi"]),
                "slope_t": float(t),
                "reason": "lowest threshold above which xi shows no significant drift",
            }

    j = int(ok["n_clusters"].sub(min_exceedances).abs().idxmin())
    return {
        "threshold": float(ok.loc[j, "threshold"]),
        "n_clusters": int(ok.loc[j, "n_clusters"]),
        "xi": float(ok.loc[j, "xi"]),
        "reason": (
            "no drift-free region within the usable range; fell back to the "
            "lowest threshold meeting the minimum-cluster requirement, which "
            "is where the sample-size floor binds"
        ),
    }


def threshold_grid(peaks: np.ndarray, quantiles=cfg.THRESHOLD_QUANTILE_GRID) -> np.ndarray:
    """Candidate thresholds as quantiles of the positive-loss days."""
    x = np.asarray(peaks, dtype=float)
    x = x[x > 0]
    return np.unique(np.quantile(x, quantiles))
