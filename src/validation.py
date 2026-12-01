"""Estimator validation by simulation.

The return levels reported by this study rest on an MLE of xi from a few
dozen exceedances. Whether that estimator is trustworthy at that sample size
is a question about the estimator, not about hurricanes, and it is answered
by simulating from a GPD with a known shape and seeing what comes back.

Three quantities are measured:

  bias     E[xi_hat] - xi. The GPD shape MLE is known to be biased downward
           in small samples, which makes the tail look lighter and return
           levels look smaller than they should be.
  RMSE     sqrt(E[(xi_hat - xi)^2]). Combines bias and variance into the
           quantity that actually matters for accuracy.
  coverage The share of nominal 95% intervals that contain the truth. If
           coverage is materially below 95%, the intervals reported in the
           main analysis are too narrow and should be read as optimistic.

Coverage is checked both for xi and for the 100-year return level, since an
estimator can be well behaved on the parameter and badly behaved on a
strongly non-linear function of it -- which is exactly what a return level
is.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config as cfg
from .gpd import fit_gpd, gpd_rvs
from .return_levels import return_level, return_level_gradient
from .uncertainty import parameter_covariance


def simulate_once(
    n: int, xi: float, beta: float, rate: float, m: float, rng: np.random.Generator
) -> dict | None:
    """One replicate: simulate, fit, record point estimates and intervals."""
    y = gpd_rvs(n, xi, beta, rng)
    try:
        fit = fit_gpd(y, 0.0)
    except (ValueError, RuntimeError):
        return None
    if not np.isfinite(fit.xi) or not np.isfinite(fit.beta):
        return None

    z = stats.norm.ppf(0.5 + cfg.CONFIDENCE_LEVEL / 2)
    se_xi = fit.se_xi
    xi_lo, xi_hi = fit.xi - z * se_xi, fit.xi + z * se_xi

    rl_true = float(return_level(m, 0.0, xi, beta, rate))
    rl_hat = float(return_level(m, 0.0, fit.xi, fit.beta, rate))

    # Delta-method interval for the return level, with the rate treated as
    # known so the comparison isolates GPD parameter uncertainty.
    grad = return_level_gradient(m, fit.xi, fit.beta, rate)
    cov = parameter_covariance(fit.cov, rate, n_years=1e12)
    var_rl = float(grad @ cov @ grad)
    if np.isfinite(var_rl) and var_rl > 0:
        se_rl = np.sqrt(var_rl)
        rl_lo, rl_hi = rl_hat - z * se_rl, rl_hat + z * se_rl
    else:
        rl_lo = rl_hi = np.nan

    return {
        "xi_hat": fit.xi,
        "beta_hat": fit.beta,
        "se_xi": se_xi,
        "xi_covered": bool(xi_lo <= xi <= xi_hi) if np.isfinite(se_xi) else np.nan,
        "rl_true": rl_true,
        "rl_hat": rl_hat,
        "rl_covered": (
            bool(rl_lo <= rl_true <= rl_hi) if np.isfinite(rl_lo) else np.nan
        ),
    }


def run_simulation_study(
    xi_grid=cfg.SIM_XI_GRID,
    n_grid=cfg.SIM_N_GRID,
    beta: float = cfg.SIM_BETA,
    n_rep: int = cfg.SIM_REPLICATES,
    rate: float = 1.0,
    m: float = 100.0,
    seed: int = cfg.RANDOM_SEED,
) -> pd.DataFrame:
    """Full factorial over (xi, n), `n_rep` replicates per cell."""
    rng = np.random.default_rng(seed)
    rows = []

    for xi in xi_grid:
        for n in n_grid:
            recs = [simulate_once(n, xi, beta, rate, m, rng) for _ in range(n_rep)]
            recs = [r for r in recs if r is not None]
            if not recs:
                continue
            df = pd.DataFrame(recs)

            xi_hat = df["xi_hat"].to_numpy()
            bias = float(xi_hat.mean() - xi)
            rmse = float(np.sqrt(np.mean((xi_hat - xi) ** 2)))

            rl_rel_bias = float(
                np.mean((df["rl_hat"] - df["rl_true"]) / df["rl_true"])
            )
            rl_rel_rmse = float(
                np.sqrt(np.mean(((df["rl_hat"] - df["rl_true"]) / df["rl_true"]) ** 2))
            )

            rows.append({
                "xi_true": xi,
                "n": n,
                "n_valid": len(df),
                "xi_mean": float(xi_hat.mean()),
                "xi_bias": bias,
                "xi_rmse": rmse,
                "xi_sd": float(xi_hat.std(ddof=1)),
                "mean_se_xi": float(df["se_xi"].mean(skipna=True)),
                "xi_coverage": float(df["xi_covered"].mean(skipna=True)),
                "rl100_rel_bias": rl_rel_bias,
                "rl100_rel_rmse": rl_rel_rmse,
                "rl100_coverage": float(df["rl_covered"].mean(skipna=True)),
            })

    return pd.DataFrame(rows)


def bootstrap_coverage_check(
    n: int,
    xi: float,
    beta: float,
    rate: float,
    m: float,
    n_rep: int = 300,
    n_boot: int = 300,
    seed: int = cfg.RANDOM_SEED,
) -> dict:
    """Coverage of the bootstrap-percentile interval at one design point.

    Run separately from the main grid because it is an order of magnitude
    more expensive: every replicate needs its own bootstrap.
    """
    rng = np.random.default_rng(seed + 7)
    rl_true = float(return_level(m, 0.0, xi, beta, rate))
    alpha = (1.0 - cfg.CONFIDENCE_LEVEL) / 2
    covered = 0
    valid = 0

    for _ in range(n_rep):
        y = gpd_rvs(n, xi, beta, rng)
        draws = np.empty(n_boot)
        draws[:] = np.nan
        for b in range(n_boot):
            samp = rng.choice(y, size=n, replace=True)
            try:
                f = fit_gpd(samp, 0.0)
            except (ValueError, RuntimeError):
                continue
            draws[b] = return_level(m, 0.0, f.xi, f.beta, rate)
        good = draws[np.isfinite(draws)]
        if good.size < 50:
            continue
        valid += 1
        lo, hi = np.quantile(good, [alpha, 1 - alpha])
        covered += int(lo <= rl_true <= hi)

    return {
        "n": n, "xi_true": xi, "m": m, "n_rep": valid,
        "bootstrap_coverage": covered / valid if valid else float("nan"),
    }
