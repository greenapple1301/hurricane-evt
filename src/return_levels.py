"""Return levels from the fitted POT model.

With cluster exceedances of u arriving at rate lambda per year and excesses
following a GPD(xi, beta), the level exceeded on average once every m years
is obtained by setting the expected number of exceedances of x_m in m years
to one:

    x_m = u + (beta/xi) * ((m*lambda)^xi - 1)        xi != 0
    x_m = u + beta * log(m*lambda)                   xi  = 0

This is an *occurrence* return level: x_m is the size of a single
catastrophe, expected to be exceeded once per m years. It is not the
aggregate annual loss, and it is not a probable maximum loss for a portfolio.
The distinction matters for how the number is used downstream.

Note that x_m is only defined for m*lambda > 1. With lambda around one
exceedance per year a 1-in-2-year level is meaningful, but for very small
lambda the low return periods fall below the threshold and are returned as
NaN rather than extrapolated below u, where the GPD says nothing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_XI_ZERO_TOL = 1e-6


def return_level(
    m, threshold: float, xi: float, beta: float, rate: float
) -> np.ndarray:
    """Loss expected to be exceeded once every `m` years.

    `rate` is lambda, the mean number of declustered threshold exceedances
    per year.
    """
    m = np.atleast_1d(np.asarray(m, dtype=float))
    ml = m * rate
    out = np.full(m.shape, np.nan, dtype=float)
    valid = ml > 1.0
    if not np.any(valid):
        return out if out.size > 1 else out.item()

    if abs(xi) < _XI_ZERO_TOL:
        out[valid] = threshold + beta * np.log(ml[valid])
    else:
        out[valid] = threshold + (beta / xi) * (ml[valid] ** xi - 1.0)
    return out if out.size > 1 else out.item()


def return_level_gradient(
    m: float, xi: float, beta: float, rate: float
) -> np.ndarray:
    """Gradient of x_m with respect to (rate, xi, beta).

    Used by the delta method. Differentiating
    x_m = u + (beta/xi)*((m*lambda)^xi - 1):

        d/d lambda = beta * m * (m*lambda)^(xi-1)
        d/d xi     = -(beta/xi^2)*((m*lambda)^xi - 1)
                     + (beta/xi)*(m*lambda)^xi * log(m*lambda)
        d/d beta   = (1/xi)*((m*lambda)^xi - 1)
    """
    ml = m * rate
    if ml <= 1.0:
        return np.full(3, np.nan)

    if abs(xi) < _XI_ZERO_TOL:
        # Limit as xi -> 0 of the expressions above.
        d_rate = beta / rate
        d_xi = 0.5 * beta * np.log(ml) ** 2
        d_beta = np.log(ml)
        return np.array([d_rate, d_xi, d_beta])

    p = ml ** xi
    d_rate = beta * m * ml ** (xi - 1.0)
    d_xi = -(beta / xi**2) * (p - 1.0) + (beta / xi) * p * np.log(ml)
    d_beta = (p - 1.0) / xi
    return np.array([d_rate, d_xi, d_beta])


def return_period_of_loss(
    x, threshold: float, xi: float, beta: float, rate: float
) -> np.ndarray:
    """Inverse of `return_level`: the return period of a given loss."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    y = x - threshold
    out = np.full(x.shape, np.nan)
    valid = y > 0
    if abs(xi) < _XI_ZERO_TOL:
        out[valid] = np.exp(y[valid] / beta) / rate
    else:
        z = 1.0 + xi * y[valid] / beta
        good = z > 0
        idx = np.flatnonzero(valid)[good]
        out[idx] = z[good] ** (1.0 / xi) / rate
    return out if out.size > 1 else out.item()


def empirical_return_periods(peaks: np.ndarray, n_years: float) -> pd.DataFrame:
    """Plotting positions for the observed cluster maxima.

    Uses the Gringorten position (i - 0.44)/(n + 0.12), which is close to
    unbiased for the exponential-tailed distributions relevant here, rather
    than the Weibull position i/(n+1).
    """
    x = np.sort(np.asarray(peaks, dtype=float))[::-1]
    n = x.size
    i = np.arange(1, n + 1)
    exceedance_rate = (i - 0.44) / (n + 0.12) * (n / n_years)
    return pd.DataFrame(
        {"loss": x, "rank": i, "return_period": 1.0 / exceedance_rate}
    )


def return_level_curve(
    periods, threshold: float, xi: float, beta: float, rate: float
) -> pd.DataFrame:
    periods = np.asarray(periods, dtype=float)
    return pd.DataFrame(
        {
            "return_period": periods,
            "return_level": np.atleast_1d(
                return_level(periods, threshold, xi, beta, rate)
            ),
        }
    )
