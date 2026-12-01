# Extreme Value Catastrophe Risk Modeling of U.S. Hurricane Losses

A peaks-over-threshold model of U.S. tropical cyclone losses, built on 30 years of NOAA NCEI Storm Events data, with declustering, threshold diagnostics, a Generalized Pareto fit, return levels under three interval methods, and a simulation study of the estimator itself.

**Headline:** the 1-in-100-year single-event loss is **$51.0bn** and the 1-in-200-year loss is **$59.4bn** (2025 USD, NCEI-recorded damage). The 95% profile-likelihood intervals are $33.5bn–$274bn and $36.9bn–$470bn. The simulation study shows that at this sample size even those intervals under-cover, so the point estimates are best read as central values of a wide and right-skewed range.

The full write-up, covering assumptions, methodology, diagnostics and limitations, is in **[REPORT.md](REPORT.md)**.

![Return level curve](outputs/figures/07_return_level_curve.png)

## What the analysis found

**The record starts in 1996, not 1985.** Before 1996 NCEI recorded only tornado, hail and thunderstorm wind. There is no hurricane data in 1985–1995 at all; Hurricane Andrew's 1992 file totals $1.4bn across all perils. Including those years would have deflated the exceedance rate by about a quarter. The pipeline detects the boundary from the data.

**Event-type filtering misses most hurricane loss.** Harvey's damage is filed mainly as Flood; Sandy's as Coastal Flood and High Wind. Damage is attributed through NCEI episode links and named-storm matching in the narratives, with four attribution rules compared as a sensitivity. The largest clusters come out as Harvey, Katrina, Maria, Ike, Sandy, Ian, Wilma, Laura, Michael and Ida.

**Threshold choice dominates the statistics.** The GPD shape estimate drifts from about 3 down to zero across three orders of magnitude of threshold before it stabilises. A mechanically chosen threshold at the 95th percentile gives a 100-year loss of $123bn. The threshold used here, $1.70bn, is the lowest point on the plateau where the shape and the 100-year level stop moving.

**The delta method is the wrong interval for this problem.** Its symmetric interval puts the lower bound of the 200-year loss at $5.0bn. The profile likelihood is asymmetric and is the interval reported.

**The estimator is weak at n = 27, and the study measures how weak.** In 37,500 simulated fits, the shape MLE is biased low by 0.08–0.21, its standard errors understate the true spread by up to half, and nominal 95% intervals for the 100-year level cover the truth 73–77% of the time.

**Attribution is the largest source of model uncertainty.** Across the four attribution rules the 100-year level ranges from $36bn to $91bn, far more than the run length (< $8bn) or the treatment of missing damage ($3.5bn) moves it.

## Repository layout

```
├── README.md
├── REPORT.md                  full methodology, diagnostics, limitations
├── requirements.txt
├── data/
│   └── cpi_u_annual.csv       CPI-U deflator (BLS CUUR0000SA0)
├── src/
│   ├── config.py              every modelling choice as a named constant
│   ├── data_prep.py           loading, record-start detection, attribution, CPI adjustment
│   ├── declustering.py        runs declustering, gap-aware, run-length sensitivity
│   ├── threshold.py           mean residual life, parameter stability, threshold rule
│   ├── gpd.py                 GPD MLE (Grimshaw reduction), covariance, goodness of fit
│   ├── return_levels.py       return levels, analytic gradient, plotting positions
│   ├── uncertainty.py         delta method, year-block bootstrap, profile likelihood
│   ├── validation.py          simulation study: bias, RMSE, coverage
│   └── plots.py
├── scripts/
│   ├── run_pipeline.py        data -> fit -> intervals -> sensitivities
│   └── run_validation.py      estimator simulation study
├── tests/
│   └── test_core.py           25 unit tests
└── outputs/
    ├── figures/               10 figures
    └── tables/                19 CSV/JSON tables, one per step
```

## Running it

The NCEI files are not included; download the `StormEvents_details-ftp_v1.0_dYYYY_*.csv.gz` files for 1996 onward from [NCEI](https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/) into one folder.

```bash
pip install -r requirements.txt
python scripts/run_pipeline.py --raw-dir path/to/stormevents        # ~2 minutes
python scripts/run_validation.py --sim-reps 1500 --skip-bootstrap   # ~3 minutes
python scripts/run_validation.py --bootstrap-only                   # slow; checkpoints per return period
pytest tests
```

The first pipeline run parses about 1.8 million event rows and caches them in `.cache/`. Each run writes `outputs/tables/run_config.json` recording every setting that produced the outputs.

## Changing the analysis

All choices live in `src/config.py`:

| Setting | Base case | What it controls |
|---|---|---|
| `ATTRIBUTION` | `"broad"` | which events count as tropical cyclone loss |
| `RUN_LENGTH_DAYS` | 3 | runs declustering separation |
| `THRESHOLD_OVERRIDE` | 1.70e9 | pinned threshold; set to `None` to use the automatic rule |
| `MISSING_DAMAGE_POLICY` | `"zero"` | blank damage as zero, or imputed |
| `INCLUDE_CROP_DAMAGE` | `False` | property only, or property plus crop |
| `EXPOSURE_GROWTH_RATE` | 0.0 | optional real exposure growth on top of CPI |
| `BASE_YEAR` | 2025 | currency year |

## Implementation notes

The GPD is fitted with Grimshaw's reduction: for a fixed θ = ξ/β both other parameters have closed forms, which collapses the likelihood to a one-dimensional search. It agrees with `scipy.stats.genpareto.fit` to five decimal places and runs in about 4 ms, which is what makes a 37,500-fit simulation study practical. The goodness-of-fit p-value is computed by parametric bootstrap, because standard KS p-values are too generous when parameters are estimated from the tested sample.

Runs declustering splits the calendar at gaps in the record so that a cluster never bridges missing years. The year-block bootstrap resamples whole seasons, re-declusters and refits, so the intervals carry rate uncertainty jointly with parameter uncertainty.

## Limitations in brief

These are NCEI-recorded losses, which are National Weather Service field estimates and understate the largest catastrophes: Katrina totals about $71bn here in 2025 dollars, against published economic loss estimates well above $100bn in nominal terms. Losses are adjusted for inflation but not for growth in coastal exposure. Thirty years of record supplies only 27 catastrophes above threshold. See [REPORT.md §10](REPORT.md#10-limitations) for the full discussion.

## Data

NOAA National Centers for Environmental Information, Storm Events Database. CPI-U from the U.S. Bureau of Labor Statistics; the 2025 annual average in `data/cpi_u_annual.csv` is provisional.
