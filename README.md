# Extreme Value Catastrophe Risk Modeling of U.S. Hurricane Losses

A peaks-over-threshold model of U.S. hurricane losses, built on 30 years of NOAA NCEI Storm Events data (1996 onwards).

## What it does

Estimates how large a single hurricane loss can get, at rare return periods, and how uncertain that estimate is.

Headline: the 1-in-100-year single-event loss is $51.0bn and the 1-in-200-year loss is $59.4bn (2025 USD, NCEI-recorded damage).

## Method

Declustering of storm events, threshold diagnostics, a Generalized Pareto fit at a $1.70bn threshold, return levels under three interval methods, and a simulation study of the estimator. The profile-likelihood interval is the one reported, not the delta method.

## How to run it

Download the StormEvents CSV files for 1996 onwards from NCEI into one folder, then:

```bash
pip install -r requirements.txt
python scripts/run_pipeline.py --raw-dir path/to/stormevents
python scripts/run_validation.py --sim-reps 1500 --skip-bootstrap
pytest tests
```

## Full write-up

[REPORT.pdf](REPORT.pdf) — methodology, diagnostics and limitations. [REPORT.md](REPORT.md) is the same write-up in Markdown.
