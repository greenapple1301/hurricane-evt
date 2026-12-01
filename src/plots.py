"""Figures for the hurricane EVT study."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from . import config as cfg
from .gpd import gpd_cdf, gpd_quantile
from .return_levels import empirical_return_periods, return_level

plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 140,
    "savefig.bbox": "tight",
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

BN = 1e9


def _save(fig, name: str) -> Path:
    cfg.FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = cfg.FIG_DIR / name
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_annual_losses(series: pd.Series, name="01_annual_losses.png") -> Path:
    annual = series.groupby(pd.DatetimeIndex(series.index).year).sum() / BN
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.bar(annual.index, annual.to_numpy(), color="#3b6ea5", width=0.75)
    ax.set_xlabel("Year")
    ax.set_ylabel(f"Attributed loss (${cfg.BASE_YEAR} bn)")
    ax.set_title("Annual US tropical cyclone loss, NCEI Storm Events, inflation-adjusted")
    return _save(fig, name)


def plot_daily_series(series: pd.Series, threshold: float, name="02_daily_series.png") -> Path:
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    nz = series[series > 0]
    ax.vlines(nz.index, 0, nz.to_numpy() / BN, color="#3b6ea5", lw=0.7)
    ax.axhline(threshold / BN, color="#c1442f", ls="--", lw=1.1,
               label=f"threshold u = ${threshold/BN:.2f}bn")
    ax.set_yscale("symlog", linthresh=0.01)
    ax.set_xlabel("Date")
    ax.set_ylabel(f"Daily loss (${cfg.BASE_YEAR} bn, symlog)")
    ax.set_title("Daily national attributed loss")
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, name)


def plot_mean_residual_life(mrl: pd.DataFrame, chosen: float,
                            name="03_mean_residual_life.png") -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ok = mrl.dropna(subset=["mean_excess"])
    ax.plot(ok["threshold"] / BN, ok["mean_excess"] / BN, color="#1b3b6f", lw=1.3)
    ax.fill_between(ok["threshold"] / BN, ok["lower"] / BN, ok["upper"] / BN,
                    color="#3b6ea5", alpha=0.18, lw=0)
    ax.axvline(chosen / BN, color="#c1442f", ls="--", lw=1.1,
               label=f"selected u = ${chosen/BN:.2f}bn")
    ax.set_xscale("log")
    ax.set_xlabel(f"Threshold u (${cfg.BASE_YEAR} bn, log scale)")
    ax.set_ylabel("Mean excess (bn)")
    ax.set_title("Mean residual life plot (linear above a valid threshold)")
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, name)


def plot_parameter_stability(stab: pd.DataFrame, chosen: float,
                             name="04_parameter_stability.png") -> Path:
    ok = stab.dropna(subset=["xi"])
    fig, axes = plt.subplots(3, 1, figsize=(6.5, 7.0), sharex=True)

    ax = axes[0]
    ax.plot(ok["threshold"] / BN, ok["xi"], color="#1b3b6f", lw=1.3)
    ax.fill_between(ok["threshold"] / BN, ok["xi_lower"], ok["xi_upper"],
                    color="#3b6ea5", alpha=0.18, lw=0)
    ax.axhline(0, color="grey", lw=0.7)
    ax.set_ylabel(r"shape $\xi$")
    ax.set_title("GPD parameter stability across candidate thresholds")

    ax = axes[1]
    ax.plot(ok["threshold"] / BN, ok["modified_scale"] / BN, color="#1b3b6f", lw=1.3)
    ax.fill_between(ok["threshold"] / BN, ok["ms_lower"] / BN, ok["ms_upper"] / BN,
                    color="#3b6ea5", alpha=0.18, lw=0)
    ax.set_ylabel(r"modified scale $\beta^*$ (bn)")

    ax = axes[2]
    ax.plot(stab["threshold"] / BN, stab["n_clusters"], color="#1b3b6f", lw=1.3)
    ax.axhline(cfg.MIN_EXCEEDANCES, color="#777", ls=":", lw=1.0,
               label=f"minimum {cfg.MIN_EXCEEDANCES}")
    ax.set_ylabel("clusters above u")
    ax.set_xlabel(f"Threshold u (${cfg.BASE_YEAR} bn)")
    ax.legend(frameon=False, fontsize=8)

    for ax in axes:
        ax.axvline(chosen / BN, color="#c1442f", ls="--", lw=1.1)
        # Candidate thresholds span four orders of magnitude; on a linear
        # axis the whole informative region is squashed against zero.
        ax.set_xscale("log")
    axes[2].set_xlim(ok["threshold"].min() / BN * 0.8, ok["threshold"].max() / BN * 1.2)
    return _save(fig, name)


def plot_run_length_sensitivity(sens: pd.DataFrame,
                                name="05_run_length_sensitivity.png") -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.0))

    axes[0].plot(sens["run_length"], sens["n_clusters"], "o-", color="#1b3b6f", ms=4)
    axes[0].set_ylabel("clusters")
    axes[0].set_title("Clusters retained")

    axes[1].plot(sens["run_length"], sens["xi"], "o-", color="#1b3b6f", ms=4)
    if "xi_lower" in sens:
        axes[1].fill_between(sens["run_length"], sens["xi_lower"], sens["xi_upper"],
                             color="#3b6ea5", alpha=0.18, lw=0)
    axes[1].axhline(0, color="grey", lw=0.7)
    axes[1].set_ylabel(r"$\xi$")
    axes[1].set_title("Shape estimate")

    if "rl_100" in sens:
        axes[2].plot(sens["run_length"], sens["rl_100"] / BN, "o-",
                     color="#1b3b6f", ms=4, label="100-yr")
    if "rl_200" in sens:
        axes[2].plot(sens["run_length"], sens["rl_200"] / BN, "s--",
                     color="#c1442f", ms=4, label="200-yr")
    axes[2].set_ylabel(f"return level (${cfg.BASE_YEAR} bn)")
    axes[2].set_title("Return levels")
    axes[2].legend(frameon=False, fontsize=8)

    for ax in axes:
        ax.set_xlabel("run length r (days)")
        ax.axvline(cfg.RUN_LENGTH_DAYS, color="#c1442f", ls=":", lw=1.0)
    fig.tight_layout()
    return _save(fig, name)


def plot_gof(fit, peaks: np.ndarray, name="06_goodness_of_fit.png") -> Path:
    x = np.sort(np.asarray(peaks, dtype=float))
    y = x[x > fit.threshold] - fit.threshold
    n = y.size
    i = np.arange(1, n + 1)
    emp = (i - 0.5) / n

    fig, axes = plt.subplots(2, 2, figsize=(7.5, 6.2))

    ax = axes[0, 0]
    ax.plot(emp, gpd_cdf(y, fit.xi, fit.beta), "o", ms=3.2, color="#1b3b6f", alpha=0.75)
    ax.plot([0, 1], [0, 1], color="#c1442f", lw=1.0)
    ax.set_xlabel("empirical")
    ax.set_ylabel("model")
    ax.set_title("PP plot")

    ax = axes[0, 1]
    theo = gpd_quantile(emp, fit.xi, fit.beta)
    ax.plot(theo / BN, y / BN, "o", ms=3.2, color="#1b3b6f", alpha=0.75)
    lim = [0, max(theo.max(), y.max()) / BN * 1.03]
    ax.plot(lim, lim, color="#c1442f", lw=1.0)
    ax.set_xlabel(f"model quantile (${cfg.BASE_YEAR} bn)")
    ax.set_ylabel("empirical quantile")
    ax.set_title("QQ plot")

    ax = axes[1, 0]
    ax.hist(y / BN, bins=min(18, max(6, n // 4)), density=True,
            color="#3b6ea5", alpha=0.55, edgecolor="white")
    gy = np.linspace(1e-6, y.max() * 1.05, 400)
    if abs(fit.xi) < 1e-6:
        dens = np.exp(-gy / fit.beta) / fit.beta
    else:
        z = 1 + fit.xi * gy / fit.beta
        dens = np.where(z > 0, z ** (-1 / fit.xi - 1) / fit.beta, 0.0)
    ax.plot(gy / BN, dens * BN, color="#c1442f", lw=1.3)
    ax.set_xlabel(f"excess over u (${cfg.BASE_YEAR} bn)")
    ax.set_ylabel("density")
    ax.set_title("Excess density vs fitted GPD")

    ax = axes[1, 1]
    # Exponentiality of the transformed residuals: -log(1 - F) should be
    # standard exponential if the GPD fits.
    resid = -np.log(np.clip(1 - gpd_cdf(y, fit.xi, fit.beta), 1e-12, 1))
    rs = np.sort(resid)
    ax.plot(stats.expon.ppf(emp), rs, "o", ms=3.2, color="#1b3b6f", alpha=0.75)
    lim = [0, max(rs.max(), stats.expon.ppf(emp.max())) * 1.03]
    ax.plot(lim, lim, color="#c1442f", lw=1.0)
    ax.set_xlabel("exponential quantile")
    ax.set_ylabel("residual")
    ax.set_title("Residual QQ (unit exponential)")

    fig.tight_layout()
    return _save(fig, name)


def plot_return_curve(
    fit,
    peaks: np.ndarray,
    rate: float,
    n_years: float,
    delta: pd.DataFrame,
    boot: pd.DataFrame,
    name="07_return_level_curve.png",
) -> Path:
    periods = np.logspace(np.log10(1.2), np.log10(500), 250)
    curve = np.atleast_1d(return_level(periods, fit.threshold, fit.xi, fit.beta, rate))
    emp = empirical_return_periods(np.asarray(peaks), n_years)

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    ax.plot(periods, curve / BN, color="#1b3b6f", lw=1.6, label="fitted GPD")

    if not delta.empty:
        d = delta.sort_values("return_period")
        ax.plot(d["return_period"], d["lower"] / BN, color="#6a8fbf", ls="--", lw=1.0,
                label="95% delta method")
        ax.plot(d["return_period"], d["upper"] / BN, color="#6a8fbf", ls="--", lw=1.0)
    if not boot.empty:
        b = boot.dropna(subset=["lower"]).sort_values("return_period")
        ax.fill_between(b["return_period"], b["lower"] / BN, b["upper"] / BN,
                        color="#c1442f", alpha=0.15, lw=0,
                        label="95% bootstrap (year block)")

    ax.plot(emp["return_period"], emp["loss"] / BN, "o", ms=4, color="#222",
            alpha=0.7, label="observed cluster maxima")

    ax.set_xscale("log")
    ax.set_xlabel("Return period (years)")
    ax.set_ylabel(f"Loss (${cfg.BASE_YEAR} bn)")
    ax.set_title("Return-level curve, US tropical cyclone daily loss")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    for m in cfg.HEADLINE_RETURN_PERIODS:
        ax.axvline(m, color="grey", ls=":", lw=0.8)
    return _save(fig, name)


def plot_interval_comparison(cmp: pd.DataFrame, name="08_interval_comparison.png") -> Path:
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    methods = list(dict.fromkeys(cmp["method"]))
    periods = sorted(cmp["return_period"].unique())
    colors = {"delta": "#3b6ea5", "bootstrap (year block)": "#c1442f",
              "bootstrap (exceedance)": "#e0a458", "profile": "#2e7d5b"}

    height = 0.8 / len(methods)
    for k, meth in enumerate(methods):
        sub = cmp[cmp["method"] == meth].set_index("return_period")
        ys, los, his, ests = [], [], [], []
        for j, m in enumerate(periods):
            if m not in sub.index:
                continue
            r = sub.loc[m]
            ys.append(j + (k - len(methods) / 2 + 0.5) * height)
            lo = r["lower"] if np.isfinite(r["lower"]) else np.nan
            hi = r["upper"] if np.isfinite(r["upper"]) else np.nan
            los.append(lo / BN)
            his.append(min(hi, 1e13) / BN if np.isfinite(hi) else np.nan)
            ests.append(r["estimate"] / BN)
        for y, lo, hi, est in zip(ys, los, his, ests):
            if np.isfinite(lo) and np.isfinite(hi):
                ax.plot([lo, hi], [y, y], lw=3, color=colors.get(meth, "#555"),
                        solid_capstyle="butt", alpha=0.85)
            ax.plot([est], [y], "|", ms=11, color="#111", mew=1.4)
        ax.plot([], [], lw=3, color=colors.get(meth, "#555"), label=meth)

    ax.set_yticks(range(len(periods)))
    ax.set_yticklabels([f"{int(m)}-yr" for m in periods])
    ax.set_xlabel(f"Loss (${cfg.BASE_YEAR} bn)")
    ax.set_title("95% confidence intervals by method")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    return _save(fig, name)


def plot_validation(sim: pd.DataFrame, name="09_estimator_validation.png") -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.1))
    for xi in sorted(sim["xi_true"].unique()):
        s = sim[sim["xi_true"] == xi].sort_values("n")
        lbl = rf"$\xi$={xi:+.2f}"
        axes[0].plot(s["n"], s["xi_bias"], "o-", ms=4, label=lbl)
        axes[1].plot(s["n"], s["xi_rmse"], "o-", ms=4, label=lbl)
        axes[2].plot(s["n"], s["xi_coverage"], "o-", ms=4, label=lbl)

    axes[0].axhline(0, color="grey", lw=0.8)
    axes[0].set_ylabel(r"bias of $\hat\xi$")
    axes[0].set_title("Bias")
    axes[1].set_ylabel(r"RMSE of $\hat\xi$")
    axes[1].set_title("RMSE")
    axes[2].axhline(cfg.CONFIDENCE_LEVEL, color="#c1442f", ls="--", lw=1.0)
    axes[2].set_ylabel("coverage")
    axes[2].set_ylim(0.75, 1.0)
    axes[2].set_title("95% interval coverage")

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("exceedances n")
    axes[2].legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    return _save(fig, name)


def plot_attribution_sensitivity(attr: pd.DataFrame,
                                 name="10_attribution_sensitivity.png") -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.0))
    x = np.arange(len(attr))
    axes[0].bar(x, attr["total_loss_bn"], color="#3b6ea5")
    axes[0].set_ylabel(f"total attributed (${cfg.BASE_YEAR} bn)")
    axes[0].set_title("Loss captured")
    axes[1].bar(x, attr["xi"], color="#3b6ea5")
    axes[1].axhline(0, color="grey", lw=0.7)
    axes[1].set_ylabel(r"$\xi$")
    axes[1].set_title("Shape estimate")
    axes[2].bar(x, attr["rl_100_bn"], color="#3b6ea5")
    axes[2].set_ylabel(f"100-yr level (${cfg.BASE_YEAR} bn)")
    axes[2].set_title("100-year return level")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(attr["mode"], rotation=20, ha="right")
    fig.tight_layout()
    return _save(fig, name)
