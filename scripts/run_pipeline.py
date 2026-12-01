#!/usr/bin/env python3
"""End-to-end pipeline: raw NCEI files in, figures and tables out.

    python scripts/run_pipeline.py --raw-dir /path/to/StormEvents

Every step writes its output to outputs/tables so that the report can be
regenerated, and every number quoted in REPORT.md comes from one of these
files rather than being transcribed by hand.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as cfg  # noqa: E402
from src import data_prep as dp  # noqa: E402
from src import plots  # noqa: E402
from src import threshold as thr  # noqa: E402
from src.declustering import run_length_sensitivity, runs_decluster, storm_maxima  # noqa: E402
from src.gpd import bootstrap_gof_pvalue, fit_gpd, goodness_of_fit  # noqa: E402
from src.return_levels import empirical_return_periods, return_level  # noqa: E402
from src.uncertainty import (  # noqa: E402
    compare_intervals, delta_method_interval, exceedance_bootstrap,
    profile_likelihood_interval, year_block_bootstrap,
)
from src.validation import bootstrap_coverage_check, run_simulation_study  # noqa: E402

BN = 1e9


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_table(df: pd.DataFrame, name: str) -> None:
    cfg.TAB_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.TAB_DIR / name, index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True, type=Path)
    ap.add_argument("--cache", type=Path, default=ROOT / ".cache")
    ap.add_argument("--skip-validation", action="store_true")
    ap.add_argument("--n-boot", type=int, default=cfg.N_BOOTSTRAP)
    ap.add_argument("--sim-reps", type=int, default=cfg.SIM_REPLICATES)
    args = ap.parse_args()

    cfg.FIG_DIR.mkdir(parents=True, exist_ok=True)
    cfg.TAB_DIR.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    cache_events = args.cache / "events.pkl"

    # ---------------------------------------------------------------- data
    if cache_events.exists():
        log(f"loading cached events from {cache_events}")
        events = pd.read_pickle(cache_events)
        record_start = int(events["source_year"].min())
        by_year = pd.read_csv(args.cache / "by_year.csv")
    else:
        log("reading NCEI details files")
        events = dp.load_events(args.raw_dir)
        record_start, by_year = dp.detect_record_start(events)
        log(f"usable record starts {record_start}")
        events = events.loc[events["source_year"] >= record_start].reset_index(drop=True)
        events.to_pickle(cache_events)
        by_year.to_csv(args.cache / "by_year.csv", index=False)

    save_table(by_year, "00_archive_coverage.csv")

    years = sorted(int(y) for y in events["source_year"].unique())
    n_years = float(len(years))
    gaps = [y for y in range(min(years), max(years) + 1) if y not in years]
    log(f"{len(years)} years ({min(years)}-{max(years)}), gaps: {gaps or 'none'}")

    cpi = dp.load_cpi()

    # ------------------------------------------------- attribution choice
    log("building loss table (attribution=%s)" % cfg.ATTRIBUTION)
    flagged = dp.flag_tc_events(events, cfg.ATTRIBUTION)
    loss_events, quality = dp.build_loss_table(flagged, cpi)
    series, detail = dp.daily_series(loss_events, years)

    quality["years"] = years
    quality["n_years"] = n_years
    quality["record_start"] = record_start
    quality["gaps"] = gaps
    quality["total_real_loss"] = float(series.sum())
    (cfg.TAB_DIR / "01_data_quality.json").write_text(
        json.dumps(quality, indent=2, default=str)
    )

    annual = (
        series.groupby(pd.DatetimeIndex(series.index).year).sum().rename("loss")
        .reset_index().rename(columns={"index": "year"})
    )
    annual.columns = ["year", "loss"]
    annual["loss_bn"] = annual["loss"] / BN
    save_table(annual, "02_annual_loss.csv")

    storms = storm_maxima(series, separation_days=cfg.RUN_LENGTH_DAYS)

    # Gather storm names across the whole cluster window rather than the peak
    # day alone: the narrative naming the storm is often filed on the day
    # landfall was described, not the day the largest damage was booked.
    le_dates = loss_events["begin_date"].dt.normalize()

    def _names_over(row) -> str:
        mask = (le_dates >= row["start_date"]) & (le_dates <= row["end_date"])
        return dp.rank_storm_names(loss_events.loc[mask, "narrative"].to_numpy())

    storms["storm_names"] = storms.apply(_names_over, axis=1)
    storms = storms.merge(
        detail[["n_states", "top_state"]], left_on="peak_date",
        right_index=True, how="left",
    )
    storms["loss_bn"] = storms["loss"] / BN
    save_table(storms.head(40), "03_top_storms.csv")
    log("largest events: " + ", ".join(
        f"{r.peak_date.date()} ${r.loss_bn:.1f}bn"
        + (f" ({r.storm_names})" if isinstance(r.storm_names, str) and r.storm_names else "")
        for r in storms.head(5).itertuples()
    ))

    plots.plot_annual_losses(series)

    # -------------------------------------------------------- threshold
    log("threshold diagnostics")
    positives = series[series > 0].to_numpy()
    grid = thr.threshold_grid(positives)

    mrl = thr.mean_residual_life(positives, grid)
    save_table(mrl, "04_mean_residual_life.csv")

    stab = thr.parameter_stability(series, grid, cfg.RUN_LENGTH_DAYS, n_years)
    save_table(stab, "05_parameter_stability.csv")

    suggestion = thr.suggest_threshold(stab)
    u = cfg.THRESHOLD_OVERRIDE if cfg.THRESHOLD_OVERRIDE else suggestion["threshold"]
    log(f"suggested u=${suggestion['threshold']/BN:.3f}bn ({suggestion['reason']}); using ${u/BN:.3f}bn")

    plots.plot_mean_residual_life(mrl, u)
    plots.plot_parameter_stability(stab, u)
    plots.plot_daily_series(series, u)

    # ----------------------------------------------------- declustering
    log("declustering")

    def _fit_at(peaks: pd.Series, thresh: float) -> dict:
        try:
            f = fit_gpd(peaks.to_numpy(), thresh)
        except (ValueError, RuntimeError):
            return {}
        rate = len(peaks) / n_years
        out = {"xi": f.xi, "beta": f.beta, "se_xi": f.se_xi, "rate": rate,
               "xi_lower": f.xi - 1.96 * f.se_xi, "xi_upper": f.xi + 1.96 * f.se_xi}
        for m in cfg.RETURN_PERIODS:
            out[f"rl_{m}"] = float(return_level(m, thresh, f.xi, f.beta, rate))
        return out

    sens = run_length_sensitivity(series, u, cfg.RUN_LENGTH_GRID, _fit_at)
    save_table(sens, "06_run_length_sensitivity.csv")
    plots.plot_run_length_sensitivity(sens)

    decl = runs_decluster(series, u, cfg.RUN_LENGTH_DAYS)
    peaks = decl.peaks
    rate = decl.n_clusters / n_years
    log(f"r={cfg.RUN_LENGTH_DAYS}: {decl.n_exceedances} exceedance days -> "
        f"{decl.n_clusters} clusters, theta={decl.extremal_index:.3f}, "
        f"rate={rate:.2f}/yr")

    peak_table = pd.DataFrame({"date": peaks.index, "loss": peaks.to_numpy()})
    peak_table["loss_bn"] = peak_table["loss"] / BN
    peak_table["excess_bn"] = (peak_table["loss"] - u) / BN
    save_table(peak_table, "07_cluster_maxima.csv")

    # ------------------------------------------------------------- GPD
    log("fitting GPD")
    fit = fit_gpd(peaks.to_numpy(), u)
    gof = goodness_of_fit(fit, peaks.to_numpy())
    rng = np.random.default_rng(cfg.RANDOM_SEED)
    gof["ks_pvalue_bootstrap"] = bootstrap_gof_pvalue(fit, peaks.to_numpy(), 400, rng)

    fit_row = fit.as_dict()
    fit_row.update({
        "rate_per_year": rate, "n_years": n_years,
        "extremal_index": decl.extremal_index,
        "modified_scale": fit.modified_scale,
        "upper_endpoint": fit.upper_endpoint,
        **{f"gof_{k}": v for k, v in gof.items()},
    })
    save_table(pd.DataFrame([fit_row]), "08_gpd_fit.csv")
    log(f"xi={fit.xi:+.4f} (se {fit.se_xi:.4f}), beta=${fit.beta/BN:.3f}bn "
        f"(se ${fit.se_beta/BN:.3f}bn), n={fit.n}")
    log(f"KS={gof['ks_stat']:.4f}, bootstrap p={gof['ks_pvalue_bootstrap']:.3f}, "
        f"AD={gof['ad_stat']:.3f}")

    plots.plot_gof(fit, peaks.to_numpy())

    # -------------------------------------------------- return levels
    log("return levels")
    rl = pd.DataFrame({
        "return_period": cfg.RETURN_PERIODS,
        "return_level": np.atleast_1d(
            return_level(cfg.RETURN_PERIODS, u, fit.xi, fit.beta, rate)
        ),
    })
    rl["return_level_bn"] = rl["return_level"] / BN
    save_table(rl, "09_return_levels.csv")

    emp = empirical_return_periods(peaks.to_numpy(), n_years)
    emp["loss_bn"] = emp["loss"] / BN
    save_table(emp, "10_empirical_return_periods.csv")

    # ----------------------------------------------------- uncertainty
    log(f"uncertainty ({args.n_boot} bootstrap resamples)")
    intervals = []
    for m in cfg.RETURN_PERIODS:
        intervals.append(
            delta_method_interval(m, u, fit.xi, fit.beta, rate, fit.cov, n_years)
        )
    delta_df = compare_intervals(intervals)

    boot_df, boot_params = year_block_bootstrap(
        series, u, cfg.RUN_LENGTH_DAYS, cfg.RETURN_PERIODS, n_boot=args.n_boot
    )
    exc_df = exceedance_bootstrap(
        peaks.to_numpy(), u, rate, cfg.RETURN_PERIODS, n_boot=args.n_boot
    )

    prof = []
    for m in cfg.HEADLINE_RETURN_PERIODS:
        prof.append(
            profile_likelihood_interval(
                peaks.to_numpy(), u, m, rate, fit.xi, fit.beta
            )
        )
    prof_df = compare_intervals(prof)

    est_map = dict(zip(rl["return_period"], rl["return_level"]))
    rows = [{**r, "method": "delta"} for r in delta_df.to_dict("records")]
    for df, label in ((boot_df, "bootstrap (year block)"),
                      (exc_df, "bootstrap (exceedance)")):
        for r in df.to_dict("records"):
            rows.append({
                "method": label, "return_period": r["return_period"],
                "estimate": est_map.get(r["return_period"], np.nan),
                "lower": r["lower"], "upper": r["upper"],
                "width": r["upper"] - r["lower"],
            })
    rows += [{**r, "method": "profile"} for r in prof_df.to_dict("records")]

    cmp = pd.DataFrame(rows)
    for c in ("estimate", "lower", "upper", "width"):
        cmp[c + "_bn"] = cmp[c] / BN
    save_table(cmp, "11_interval_comparison.csv")

    bp = pd.DataFrame(boot_params, columns=["rate", "xi", "beta"]).dropna()
    save_table(bp.describe().reset_index(), "12_bootstrap_parameters.csv")

    plots.plot_return_curve(fit, peaks.to_numpy(), rate, n_years, delta_df, boot_df)
    plots.plot_interval_comparison(
        cmp[cmp["return_period"].isin(cfg.HEADLINE_RETURN_PERIODS + (25, 50))]
    )

    for m in cfg.HEADLINE_RETURN_PERIODS:
        sub = cmp[cmp["return_period"] == m]
        log(f"  {m}-yr = ${est_map[m]/BN:.1f}bn")
        for r in sub.itertuples():
            hi = "inf" if not np.isfinite(r.upper) else f"{r.upper/BN:.1f}"
            log(f"    {r.method:<24s} [{r.lower/BN:6.1f}, {hi:>6s}] bn")

    # --------------------------------------------- attribution sensitivity
    log("attribution sensitivity")
    attr_rows = []
    for mode in dp.ATTRIBUTION_MODES:
        f_ev = dp.flag_tc_events(events, mode)
        l_ev, _ = dp.build_loss_table(f_ev, cpi)
        s_m, _ = dp.daily_series(l_ev, years)
        d_m = runs_decluster(s_m, u, cfg.RUN_LENGTH_DAYS)
        row = {"mode": mode, "total_loss_bn": s_m.sum() / BN,
               "n_clusters": d_m.n_clusters, "rate": d_m.n_clusters / n_years,
               "below_min_exceedances": d_m.n_clusters < cfg.MIN_EXCEEDANCES}
        # Fit below the usual floor here so every mode is comparable; the
        # flag above marks which rows rest on fewer clusters than the main
        # analysis would accept.
        if d_m.n_clusters >= 18:
            f_m = fit_gpd(d_m.peaks.to_numpy(), u)
            r_m = d_m.n_clusters / n_years
            row.update({
                "xi": f_m.xi, "beta_bn": f_m.beta / BN,
                "rl_100_bn": float(return_level(100, u, f_m.xi, f_m.beta, r_m)) / BN,
                "rl_200_bn": float(return_level(200, u, f_m.xi, f_m.beta, r_m)) / BN,
            })
        attr_rows.append(row)
    attr = pd.DataFrame(attr_rows)
    save_table(attr, "13_attribution_sensitivity.csv")
    plots.plot_attribution_sensitivity(attr)

    # ------------------------------------------- missing-data sensitivity
    log("missing-damage sensitivity")
    miss_rows = []
    for policy in ("zero", "impute"):
        l_p, q_p = dp.build_loss_table(flagged, cpi, missing_policy=policy)
        s_p, _ = dp.daily_series(l_p, years)
        d_p = runs_decluster(s_p, u, cfg.RUN_LENGTH_DAYS)
        f_p = fit_gpd(d_p.peaks.to_numpy(), u)
        r_p = d_p.n_clusters / n_years
        miss_rows.append({
            "policy": policy, "n_imputed": q_p.get("n_imputed", 0),
            "total_loss_bn": s_p.sum() / BN, "n_clusters": d_p.n_clusters,
            "xi": f_p.xi, "beta_bn": f_p.beta / BN,
            "rl_100_bn": float(return_level(100, u, f_p.xi, f_p.beta, r_p)) / BN,
            "rl_200_bn": float(return_level(200, u, f_p.xi, f_p.beta, r_p)) / BN,
        })
    save_table(pd.DataFrame(miss_rows), "14_missing_data_sensitivity.csv")

    # ------------------------------------------------- trend / stationarity
    ann = annual.set_index("year")["loss"]
    tau, p_mk = __import__("scipy.stats", fromlist=["kendalltau"]).kendalltau(
        ann.index.to_numpy(), ann.to_numpy()
    )
    cluster_years = pd.DatetimeIndex(peaks.index).year
    counts = pd.Series(cluster_years).value_counts().reindex(years, fill_value=0)
    disp = float(counts.var(ddof=1) / counts.mean()) if counts.mean() else np.nan
    trend = pd.DataFrame([{
        "kendall_tau_annual_loss": float(tau), "p_value": float(p_mk),
        "cluster_count_mean": float(counts.mean()),
        "cluster_count_var": float(counts.var(ddof=1)),
        "dispersion_index": disp,
    }])
    save_table(trend, "15_trend_and_poisson_check.csv")
    log(f"Kendall tau={tau:+.3f} (p={p_mk:.3f}); Poisson dispersion={disp:.2f}")

    # ------------------------------------------------ estimator validation
    if not args.skip_validation:
        log(f"simulation study ({args.sim_reps} replicates per cell)")
        sim = run_simulation_study(n_rep=args.sim_reps)
        save_table(sim, "16_estimator_validation.csv")
        plots.plot_validation(sim)

        log("bootstrap coverage check at the fitted design point")
        cov_rows = [
            bootstrap_coverage_check(
                n=max(fit.n, 20), xi=round(fit.xi, 2), beta=1.0,
                rate=rate, m=m, n_rep=200, n_boot=300,
            )
            for m in cfg.HEADLINE_RETURN_PERIODS
        ]
        save_table(pd.DataFrame(cov_rows), "17_bootstrap_coverage.csv")

    # ------------------------------------------------------------- config
    run_cfg = {
        "attribution": cfg.ATTRIBUTION, "window_days": cfg.WINDOW_DAYS,
        "include_crop": cfg.INCLUDE_CROP_DAMAGE, "base_year": cfg.BASE_YEAR,
        "exposure_growth": cfg.EXPOSURE_GROWTH_RATE,
        "missing_policy": cfg.MISSING_DAMAGE_POLICY,
        "run_length": cfg.RUN_LENGTH_DAYS, "threshold": float(u),
        "threshold_source": "override" if cfg.THRESHOLD_OVERRIDE else "suggested",
        "threshold_suggestion": suggestion,
        "n_bootstrap": args.n_boot, "seed": cfg.RANDOM_SEED,
        "record_start": record_start, "years": years, "n_years": n_years,
        "gaps": gaps,
        "n_clusters": decl.n_clusters, "rate_per_year": rate,
        "xi": fit.xi, "beta": fit.beta,
    }
    (cfg.TAB_DIR / "run_config.json").write_text(json.dumps(run_cfg, indent=2, default=str))
    log("done -> outputs/")


if __name__ == "__main__":
    main()
