#!/usr/bin/env python3
"""Estimator validation, run separately from the main pipeline.

The simulation study is embarrassingly parallel but long-running, so it
lives in its own entry point and writes its own tables. Component 7 of the
study specification is produced here:

    python scripts/run_validation.py --sim-reps 2000
    python scripts/run_validation.py --bootstrap-only --cov-reps 150
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as cfg  # noqa: E402
from src import plots  # noqa: E402
from src.validation import bootstrap_coverage_check, run_simulation_study  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-reps", type=int, default=cfg.SIM_REPLICATES)
    ap.add_argument("--cov-reps", type=int, default=150)
    ap.add_argument("--cov-boot", type=int, default=250)
    ap.add_argument("--bootstrap-only", action="store_true")
    ap.add_argument("--skip-bootstrap", action="store_true")
    args = ap.parse_args()

    cfg.TAB_DIR.mkdir(parents=True, exist_ok=True)

    fit_path = cfg.TAB_DIR / "08_gpd_fit.csv"
    if fit_path.exists():
        fit = pd.read_csv(fit_path).iloc[0]
        n_obs, xi_obs, rate_obs = int(fit["n"]), float(fit["xi"]), float(fit["rate_per_year"])
    else:
        n_obs, xi_obs, rate_obs = 26, 0.03, 0.87
    log(f"design point from the fitted model: n={n_obs}, xi={xi_obs:+.3f}, rate={rate_obs:.3f}")

    if not args.bootstrap_only:
        log(f"simulation study: {len(cfg.SIM_XI_GRID)}x{len(cfg.SIM_N_GRID)} cells, "
            f"{args.sim_reps} replicates each")
        sim = run_simulation_study(n_rep=args.sim_reps)
        sim.to_csv(cfg.TAB_DIR / "16_estimator_validation.csv", index=False)
        plots.plot_validation(sim)
        log("wrote 16_estimator_validation.csv")

        near = sim.loc[(sim["n"] - n_obs).abs().idxmin()]
        log(f"nearest cell to the study: n={int(near['n'])}, xi={near['xi_true']:+.2f} -> "
            f"bias {near['xi_bias']:+.3f}, RMSE {near['xi_rmse']:.3f}, "
            f"coverage {near['xi_coverage']:.3f}")

    if not args.skip_bootstrap:
        log(f"bootstrap coverage at the study design point "
            f"({args.cov_reps} reps x {args.cov_boot} resamples)")
        out = cfg.TAB_DIR / "17_bootstrap_coverage.csv"
        # Checkpoint after every return period: this loop is the slowest
        # thing in the repository and a partial table beats losing it all.
        rows = pd.read_csv(out).to_dict("records") if out.exists() else []
        done = {(r["m"], r["n_rep"]) for r in rows}
        for m in cfg.HEADLINE_RETURN_PERIODS:
            if any(d[0] == float(m) for d in done):
                log(f"  {m}-yr already present, skipping")
                continue
            r = bootstrap_coverage_check(
                n=n_obs, xi=round(xi_obs, 2), beta=1.0, rate=rate_obs, m=float(m),
                n_rep=args.cov_reps, n_boot=args.cov_boot,
            )
            log(f"  {m}-yr percentile-bootstrap coverage = {r['bootstrap_coverage']:.3f}")
            rows.append(r)
            pd.DataFrame(rows).to_csv(out, index=False)
        log(f"wrote {out.name}")


if __name__ == "__main__":
    main()
