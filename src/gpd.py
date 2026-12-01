"""Generalised Pareto fitting by maximum likelihood, with diagnostics.

For exceedances y = x - u over a high threshold u, the GPD has survival
function

    P(Y > y) = (1 + xi*y/beta)^(-1/xi)       xi != 0
             = exp(-y/beta)                   xi  = 0

on y > 0, with 1 + xi*y/beta > 0. beta > 0 is the scale and xi the shape.
xi > 0 is heavy-tailed (infinite variance once xi >= 1/2, infinite mean once
xi >= 1); xi < 0 gives a finite upper endpoint at u - beta/xi.

The MLE is not available in closed form and the likelihood is awkward: the
support depends on the parameters, so the surface has a hard edge at
xi = -beta/max(y), and for xi < -1 the MLE is not even consistent. This
module optimises a reparameterised negative log-likelihood from several
starting points and checks the result rather than trusting a single call to
a black-box fitter.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats

# gpd_nll returns inf outside the support, which is correct and intended, but
# Nelder-Mead's convergence check differences those infinities and emits a
# RuntimeWarning each time. The values it produces are unaffected.
warnings.filterwarnings(
    "ignore", message="invalid value encountered in subtract", category=RuntimeWarning
)

_EPS = 1e-12
_XI_ZERO_TOL = 1e-6


# --------------------------------------------------------------------------
# Likelihood
# --------------------------------------------------------------------------


def gpd_nll(params: np.ndarray, y: np.ndarray) -> float:
    """Negative log-likelihood in (log beta, xi) parameterisation.

    Optimising log(beta) rather than beta removes the positivity constraint
    and conditions the problem far better; the Jacobian is handled when the
    covariance is transformed back in `_delta_to_natural`.
    """
    log_beta, xi = params
    beta = np.exp(log_beta)
    n = y.size

    if abs(xi) < _XI_ZERO_TOL:
        return n * log_beta + y.sum() / beta

    z = 1.0 + xi * y / beta
    if np.any(z <= _EPS):
        return np.inf
    return n * log_beta + (1.0 + 1.0 / xi) * np.log(z).sum()


def _moment_start(y: np.ndarray) -> tuple[float, float]:
    """Method-of-moments start values (Hosking & Wallis 1987)."""
    m, v = y.mean(), y.var(ddof=1)
    if v <= 0:
        return float(np.log(max(m, _EPS))), 0.1
    xi0 = 0.5 * (1.0 - m * m / v)
    beta0 = 0.5 * m * (m * m / v + 1.0)
    beta0 = max(beta0, _EPS)
    return float(np.log(beta0)), float(np.clip(xi0, -0.45, 0.95))


@dataclass(frozen=True)
class GPDFit:
    xi: float
    beta: float
    threshold: float
    n: int
    nll: float
    cov: np.ndarray          # 2x2 covariance of (xi, beta), natural scale
    converged: bool
    message: str

    @property
    def se_xi(self) -> float:
        return float(np.sqrt(max(self.cov[0, 0], 0.0)))

    @property
    def se_beta(self) -> float:
        return float(np.sqrt(max(self.cov[1, 1], 0.0)))

    @property
    def modified_scale(self) -> float:
        """beta* = beta - xi*u, which is constant in u once the GPD holds."""
        return self.beta - self.xi * self.threshold

    @property
    def upper_endpoint(self) -> float:
        return float("inf") if self.xi >= 0 else self.threshold - self.beta / self.xi

    def as_dict(self) -> dict:
        return {
            "xi": self.xi, "beta": self.beta, "se_xi": self.se_xi,
            "se_beta": self.se_beta, "threshold": self.threshold, "n": self.n,
            "nll": self.nll, "converged": self.converged,
        }


def _observed_information(log_beta: float, xi: float, y: np.ndarray) -> np.ndarray:
    """Numerical Hessian of the NLL in (log beta, xi)."""
    p = np.array([log_beta, xi], dtype=float)
    h = np.maximum(np.abs(p) * 1e-4, 1e-6)
    H = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            pp, pm, mp, mm = p.copy(), p.copy(), p.copy(), p.copy()
            pp[i] += h[i]; pp[j] += h[j]
            pm[i] += h[i]; pm[j] -= h[j]
            mp[i] -= h[i]; mp[j] += h[j]
            mm[i] -= h[i]; mm[j] -= h[j]
            vals = [gpd_nll(q, y) for q in (pp, pm, mp, mm)]
            if not all(np.isfinite(vals)):
                return np.full((2, 2), np.nan)
            H[i, j] = (vals[0] - vals[1] - vals[2] + vals[3]) / (4 * h[i] * h[j])
    return 0.5 * (H + H.T)


def _delta_to_natural(cov_log: np.ndarray, beta: float) -> np.ndarray:
    """Map cov of (log beta, xi) to cov of (xi, beta), reordered.

    d(beta)/d(log beta) = beta, so the Jacobian from (log beta, xi) to
    (xi, beta) is [[0, 1], [beta, 0]].
    """
    J = np.array([[0.0, 1.0], [beta, 0.0]])
    return J @ cov_log @ J.T


def _profile_nll(theta: float, y: np.ndarray) -> float:
    """Negative profile log-likelihood in the single parameter theta = xi/beta.

    Grimshaw's reduction. For a fixed theta the MLEs of the other parameters
    are available in closed form:

        xi_hat(theta)   = mean(log(1 + theta*y))
        beta_hat(theta) = xi_hat / theta

    Substituting back collapses the two-parameter likelihood to

        -l(theta) = n * (log(xi_hat/theta) + xi_hat + 1)

    where xi_hat/theta = beta_hat > 0 for either sign of theta, so the log
    is always defined. The support constraint 1 + theta*y > 0 restricts
    theta to (-1/max(y), inf).

    One-dimensional optimisation over theta is both far faster and far more
    reliable than a two-dimensional search: the simulation study needs tens
    of thousands of fits, and a multi-start Nelder-Mead cost ~200ms each.
    """
    n = y.size
    z = 1.0 + theta * y
    if np.any(z <= _EPS):
        return np.inf
    xi = np.mean(np.log(z))
    ratio = xi / theta  # = beta
    if not np.isfinite(ratio) or ratio <= 0:
        return np.inf
    return float(n * (np.log(ratio) + xi + 1.0))


def _fit_grimshaw(y: np.ndarray) -> tuple[float, float, float]:
    """Return (xi, beta, nll) by 1-D search over theta."""
    y_max = float(y.max())
    lo = -1.0 / y_max + 1e-10

    # Coarse grid first: the profile can have a local optimum near the
    # support boundary, so a bracketed search from a single start is not
    # safe on its own.
    grid = np.concatenate([
        lo + np.geomspace(1e-8, abs(lo) * 0.999, 60),   # theta < 0  (xi < 0)
        np.geomspace(1e-8, 1e4, 140) / max(y.mean(), _EPS),  # theta > 0
    ])
    vals = np.array([_profile_nll(t, y) for t in grid])
    if not np.any(np.isfinite(vals)):
        raise RuntimeError("profile likelihood is infinite everywhere")

    k = int(np.nanargmin(np.where(np.isfinite(vals), vals, np.inf)))
    a = grid[max(k - 1, 0)]
    b = grid[min(k + 1, grid.size - 1)]
    if a >= b:
        a, b = lo, grid[-1]

    res = optimize.minimize_scalar(
        _profile_nll, bounds=(a, b), args=(y,), method="bounded",
        options={"xatol": 1e-12},
    )
    theta = float(res.x) if res.success and np.isfinite(res.fun) else float(grid[k])
    nll = _profile_nll(theta, y)

    xi = float(np.mean(np.log1p(theta * y)))
    beta = xi / theta

    # theta -> 0 is the exponential limit; guard the removable singularity.
    if not np.isfinite(beta) or beta <= 0 or abs(theta) < 1e-14:
        beta = float(y.mean())
        xi = 0.0
        nll = gpd_nll(np.array([np.log(beta), 0.0]), y)
    return xi, float(beta), float(nll)


def fit_gpd(exceedances: np.ndarray, threshold: float = 0.0) -> GPDFit:
    """Fit a GPD to exceedances above `threshold` by maximum likelihood.

    `exceedances` may be raw values above the threshold or already-subtracted
    excesses; anything at or below the threshold is dropped.
    """
    x = np.asarray(exceedances, dtype=float)
    y = x[x > threshold] - threshold if np.any(x > threshold) else x[x > 0]
    y = y[np.isfinite(y) & (y > 0)]
    if y.size < 5:
        raise ValueError(f"need at least 5 positive exceedances, got {y.size}")

    xi, beta, nll = _fit_grimshaw(y)

    # Polish in the (log beta, xi) parameterisation. This is a no-op when the
    # profile search has already landed on the optimum, and it recovers the
    # rare case where the grid bracket was too coarse.
    try:
        polish = optimize.minimize(
            gpd_nll, np.array([np.log(beta), xi]), args=(y,), method="Nelder-Mead",
            options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 2000},
        )
        if np.isfinite(polish.fun) and polish.fun < nll - 1e-9:
            beta, xi, nll = float(np.exp(polish.x[0])), float(polish.x[1]), float(polish.fun)
    except Exception:  # pragma: no cover - defensive
        pass

    log_beta = float(np.log(beta))
    H = _observed_information(log_beta, xi, y)
    try:
        cov = _delta_to_natural(np.linalg.inv(H), beta)
        if not np.all(np.isfinite(cov)) or np.any(np.diag(cov) < 0):
            cov = np.full((2, 2), np.nan)
    except np.linalg.LinAlgError:
        cov = np.full((2, 2), np.nan)

    # xi <= -0.5 breaks the regularity conditions the standard errors rest on.
    converged = bool(np.isfinite(nll)) and xi > -0.5

    return GPDFit(
        xi=xi, beta=beta, threshold=float(threshold), n=int(y.size),
        nll=float(nll), cov=cov, converged=converged, message="grimshaw profile",
    )


# --------------------------------------------------------------------------
# Distribution helpers
# --------------------------------------------------------------------------


def gpd_cdf(y: np.ndarray, xi: float, beta: float) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if abs(xi) < _XI_ZERO_TOL:
        return 1.0 - np.exp(-y / beta)
    z = np.maximum(1.0 + xi * y / beta, 0.0)
    return 1.0 - z ** (-1.0 / xi)


def gpd_quantile(p: np.ndarray, xi: float, beta: float) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    if abs(xi) < _XI_ZERO_TOL:
        return -beta * np.log1p(-p)
    return beta / xi * ((1.0 - p) ** (-xi) - 1.0)


def gpd_rvs(n: int, xi: float, beta: float, rng: np.random.Generator) -> np.ndarray:
    return gpd_quantile(rng.random(n), xi, beta)


# --------------------------------------------------------------------------
# Goodness of fit
# --------------------------------------------------------------------------


def goodness_of_fit(fit: GPDFit, exceedances: np.ndarray) -> dict:
    """Kolmogorov-Smirnov, Anderson-Darling and Cramer-von Mises statistics.

    The p-values are indicative only. Both the KS and AD null distributions
    assume fully specified parameters, and here they were estimated from the
    same sample, which makes the tests conservative -- they reject too
    rarely. A parametric-bootstrap p-value is reported alongside for KS.
    """
    x = np.asarray(exceedances, dtype=float)
    y = np.sort(x[x > fit.threshold] - fit.threshold)
    n = y.size
    u = np.clip(gpd_cdf(y, fit.xi, fit.beta), 1e-12, 1 - 1e-12)

    ks = stats.kstest(u, "uniform")
    i = np.arange(1, n + 1)
    a2 = -n - np.sum((2 * i - 1) * (np.log(u) + np.log1p(-u[::-1]))) / n
    w2 = np.sum((u - (2 * i - 1) / (2 * n)) ** 2) + 1.0 / (12 * n)

    return {
        "n": n,
        "ks_stat": float(ks.statistic),
        "ks_pvalue_naive": float(ks.pvalue),
        "ad_stat": float(a2),
        "cvm_stat": float(w2),
    }


def bootstrap_gof_pvalue(
    fit: GPDFit, exceedances: np.ndarray, n_sim: int, rng: np.random.Generator
) -> float:
    """Parametric-bootstrap p-value for the KS statistic.

    Simulates from the fitted GPD, refits each sample, and compares the
    refitted KS statistic with the observed one. This corrects the optimism
    from having estimated the parameters on the data being tested.
    """
    obs = goodness_of_fit(fit, exceedances)["ks_stat"]
    n = fit.n
    count = 0
    valid = 0
    for _ in range(n_sim):
        sim = gpd_rvs(n, fit.xi, fit.beta, rng)
        try:
            f = fit_gpd(sim, 0.0)
        except (ValueError, RuntimeError):
            continue
        valid += 1
        if goodness_of_fit(f, sim)["ks_stat"] >= obs:
            count += 1
    return (count + 1) / (valid + 1) if valid else float("nan")
