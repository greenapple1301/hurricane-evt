# Extreme Value Catastrophe Risk Modeling of U.S. Hurricane Losses

**Author:** Nihar Padhye  
**Data:** NOAA NCEI Storm Events Database, details files 1985–2025  
**Currency:** 2025 U.S. dollars (CPI-U deflated)

---

## Summary

A peaks-over-threshold model fitted to 30 years of NCEI-recorded tropical cyclone losses (1996–2025) gives a **1-in-100-year single-event loss of $51.0bn** and a **1-in-200-year loss of $59.4bn**, in 2025 dollars. The fitted tail is close to exponential (ξ̂ = +0.04), and the Generalized Pareto model is not rejected by any goodness-of-fit test.

Those point estimates are much less certain than a single number suggests. The 95% profile-likelihood interval for the 100-year level runs from $33.5bn to $274bn. The simulation study in Section 7 shows that at this sample size (27 exceedances) even that width is optimistic: nominal 95% intervals for the 100-year level actually cover the truth 73–77% of the time for the delta method and about 74% for the bootstrap. The honest reading is that the data place the 100-year loss somewhere above roughly $35bn, most plausibly in the $45–60bn range, with a long and poorly constrained upper tail.

Three further findings shape how the numbers should be used. The usable record starts in 1996, not 1985, because NCEI did not record hurricanes before then. How losses are attributed to storms moves the 100-year level from $36bn to $91bn, which is a larger effect than any statistical choice. And the figures describe NCEI-recorded damage, which understates the largest catastrophes relative to published economic loss estimates.

| | Estimate | 95% interval (profile likelihood) |
|---|---|---|
| Threshold *u* | $1.70bn | — |
| Cluster exceedances | 27 (0.90 per year) | — |
| Shape ξ | +0.039 (se 0.255) | — |
| Scale β | $10.0bn (se $3.2bn) | — |
| **1-in-100-year loss** | **$51.0bn** | **$33.5bn – $274bn** |
| **1-in-200-year loss** | **$59.4bn** | **$36.9bn – $470bn** |

---

## 1. Data preparation

### 1.1 Source

The NCEI Storm Events Database records damage at the county or forecast-zone level, one row per event type per location per episode. Forty-one annual *details* files were supplied, covering 1985–2025. Only the details files carry `DAMAGE_PROPERTY`; fatalities and locations files are ignored.

### 1.2 The usable record begins in 1996

Before 1996 the database contains exactly three event types: Tornado, Thunderstorm Wind, and Hail. There is no tropical cyclone record at all for 1985–1995. Hurricane Andrew's 1992 landfall, one of the costliest U.S. events on record, is absent; the entire 1992 file totals $1.4bn of damage across all perils.

Including those eleven years would have been a serious error rather than a conservative one. They would enter the model as real years with no hurricane exceedances, deflating the Poisson rate λ by roughly a quarter and pulling every return level down with it. The pipeline detects the boundary from the data (`data_prep.detect_record_start`), requiring a year to carry at least ten event types and at least one tropical record, rather than hard-coding 1996. The analysis period is therefore **1996–2025, 30 complete years with no gaps.**

### 1.3 Attributing damage to tropical cyclones

This was the hardest data problem in the study. A landfalling hurricane generates hundreds of rows, and much of its damage is filed under non-tropical event types. Harvey's losses sit predominantly under Flood and Flash Flood. Sandy came ashore as a post-tropical cyclone and is filed under Coastal Flood and High Wind. Filtering on `EVENT_TYPE` alone recovers about 14% of Harvey and almost none of Sandy.

Four attribution rules are implemented, each a superset of the one before:

| Mode | Rule |
|---|---|
| `strict` | `EVENT_TYPE` is a tropical type (Hurricane, Tropical Storm, Tropical Depression, and marine equivalents) |
| `episode` | strict, plus every event sharing an NCEI episode with a tropical event |
| **`broad`** (base case) | episode, plus any event whose narrative names a tropical cyclone ("Hurricane Katrina", "remnants of Ida", "Post-Tropical Cyclone Sandy") |
| `window` | broad, plus any event in the same state within ±2 days of an attributed event |

Narrative matching deliberately requires a *named* storm. The bare word "hurricane" appears in "hurricane-force winds", which forecasters also use for extratropical systems, and matching on it sweeps unrelated convective damage into the sample. `broad` is the base case because it is the least inclusive rule that captures Sandy; `window` over-attributes coincident damage. Section 8.2 reports the effect of the choice.

Under `broad`, 39,503 event rows are attributed to tropical cyclones, carrying $445.8bn of damage in 2025 dollars.

### 1.4 Parsing damage and handling missing values

`DAMAGE_PROPERTY` is a string such as `1.20M` or `5.00K`. The parser handles the suffixes H, K, M, B and T, bare numbers, and blanks, and it tags each value with a provenance flag. Among attributed rows:

| Flag | Rows | Meaning |
|---|---|---|
| recorded | 14,313 | positive figure |
| zero | 16,403 | explicit zero ("0.00K") |
| missing | 8,786 | blank: no estimate was made |
| unparseable | 1 | treated as missing |

Blank and zero are kept distinct because they are different claims: zero is an estimate of nil, blank is the absence of an estimate. The base case treats blanks as zero. The sensitivity case imputes each blank with the median recorded damage for the same event type and decade. Blanks are concentrated in low-impact records, and the POT model only sees days above $1.70bn, so the choice matters little; Section 8.3 confirms this. No values exceeded the implausibility screen of $50bn nominal, which exists to catch NCEI's documented magnitude-suffix errors.

### 1.5 Inflation adjustment

Each event's damage is deflated to 2025 dollars using the CPI-U annual average for its year (`data/cpi_u_annual.csv`, BLS series CUUR0000SA0). The 2025 value is provisional and should be replaced with the published annual average before external use. CPI-U adjusts for price level only; it does not account for growth in the amount of property exposed, which is discussed in Section 10.

### 1.6 Aggregation

Attributed losses are summed to a single national figure per calendar day, and days with no attributed loss are filled with zero. This produces a gapless daily series, which runs declustering requires.

![Annual losses](outputs/figures/01_annual_losses.png)

The two dominant years are 2005 ($102.6bn, driven by Katrina, Rita and Wilma) and 2017 ($97.9bn, Harvey, Irma and Maria). The median year carries $4.6bn.

---

## 2. Declustering

### 2.1 Why

A hurricane deposits loss over several consecutive days. Those daily figures are neither independent nor separate catastrophes. Fitting a GPD to them directly would count Katrina's two largest days ($40.2bn and $28.4bn) as two draws from the tail, overstating both the exceedance rate and the weight of the upper tail.

### 2.2 Method

Runs declustering (Smith and Weissman, 1994): scanning forward in time, a day above the threshold opens a cluster, and the cluster closes once *r* consecutive days fall at or below the threshold. Only the cluster maximum is retained, giving one loss per catastrophe. The implementation (`declustering.runs_decluster`) splits the calendar at any gap in the record so that a cluster can never bridge missing years; a unit test covers this case.

The base-case run length is **r = 3 days**. At the chosen threshold, 34 exceedance days collapse to **27 clusters**, giving an extremal index of θ̂ = 27/34 = 0.79 (mean cluster size 1.26 days).

### 2.3 Run-length sensitivity

| r (days) | Clusters | θ̂ | ξ̂ | 1-in-100 | 1-in-200 |
|---|---|---|---|---|---|
| 1 | 28 | 0.82 | +0.11 | $54.3bn | $64.9bn |
| 2–7 | 27 | 0.79 | +0.04 | $51.0bn | $59.4bn |
| 10 | 24 | 0.71 | −0.05 | $48.6bn | $55.1bn |
| 14 | 21 | 0.62 | −0.10 | $46.7bn | $52.4bn |

![Run-length sensitivity](outputs/figures/05_run_length_sensitivity.png)

The result is insensitive to *r* across the plausible range. Results are identical for r = 2 through 7 because the exceedance days fall into two groups: pairs of adjacent days belonging to the same storm, and separate storms at least nine days apart. There is nothing in between for the run length to decide. Only r = 1 splits one storm into two, and only r ≥ 10 begins merging genuinely separate storms from the same season. The 100-year level varies by less than $8bn across the full grid.

---

## 3. Threshold selection

### 3.1 Candidate thresholds

Candidates are 64 quantiles of the positive daily losses, running from the 50th to the 99.2nd percentile ($0.4m to $15.7bn). The grid must reach high quantiles: daily attributed loss spans nine orders of magnitude, and the GPD limit does not hold anywhere in the lower half of that range. Each candidate is re-declustered at its own level, since the declustered sample depends on the threshold.

### 3.2 Mean residual life plot

If the GPD holds above some *u*₀ with ξ < 1, the mean excess E[X − u | X > u] is linear in *u* for all *u* > *u*₀.

![Mean residual life](outputs/figures/03_mean_residual_life.png)

### 3.3 Parameter stability

If the GPD holds above *u*₀, both ξ and the modified scale β* = β − ξu are constant for *u* > *u*₀. The confidence band on β* uses the delta method, Var(β*) = Var(β) − 2u·Cov(β, ξ) + u²·Var(ξ).

![Parameter stability](outputs/figures/04_parameter_stability.png)

The stability plot is the decisive diagnostic. The shape estimate falls steadily across three orders of magnitude, from about 3 at thresholds near $1m to near zero around $1.7bn, and then levels off. Nowhere below $1bn is there a region where ξ̂ is flat. A threshold on the steep part of this curve produces a very different model. At the 95th percentile of positive days ($0.82bn), ξ̂ = 0.60 and the 100-year level is $123bn. At the 90th percentile ($0.13bn), ξ̂ = 1.54, an infinite-mean tail, and the 100-year level is $1.9 trillion. Either would be reported with confidence by a pipeline that chose its threshold mechanically.

### 3.4 The chosen threshold: $1.70bn

| *u* | Clusters | ξ̂ | 1-in-100 | 1-in-200 |
|---|---|---|---|---|
| $1.2bn | 32 | +0.28 | $67.8bn | $87.5bn |
| $1.4bn | 30 | +0.18 | $59.0bn | $72.6bn |
| $1.6bn | 29 | +0.16 | $57.6bn | $70.2bn |
| **$1.7bn** | **27** | **+0.04** | **$51.0bn** | **$59.4bn** |
| $1.8bn | 27 | +0.06 | $51.8bn | $60.7bn |
| $2.0bn | 25 | −0.04 | $48.3bn | $54.9bn |
| $2.5bn | 24 | −0.03 | $48.5bn | $55.2bn |

**$1.70bn is the lowest threshold at which ξ̂ has stopped falling and the 100-year level has settled onto its plateau of $48–52bn.** Choosing the lowest point on the plateau keeps the most data consistent with the model.

The choice is a stated judgement, recorded in `config.THRESHOLD_OVERRIDE`, rather than the output of an automatic rule. An automated rule was implemented (`threshold.suggest_threshold`), which regresses ξ̂ on *u* above each candidate and picks the lowest *u* with no significant drift. It proved fragile: modest changes to event attribution during development moved its answer between $1.27bn and $1.86bn, because with 25–30 clusters the slope test has little power. It is kept as a documented starting point, not as the decision.

The cost of the choice is the sample size. The threshold sits close to the 25-cluster floor below which the study declines to fit, and Section 7 quantifies what 27 exceedances cost in estimator accuracy.

---

## 4. GPD fit

### 4.1 Estimation

For excesses *y* = *x* − *u*, the GPD has survival function (1 + ξy/β)^(−1/ξ). Parameters are estimated by maximum likelihood using Grimshaw's reduction. For a fixed θ = ξ/β, both other parameters have closed forms, ξ̂(θ) = mean(log(1 + θy)) and β̂ = ξ̂/θ, so the two-parameter problem collapses to a one-dimensional search over θ. That is faster and more reliable than a two-dimensional optimisation on a likelihood whose support depends on the parameters. The estimate is then polished in (log β, ξ), and the covariance matrix is the inverse observed information from a numerical Hessian, mapped back to (ξ, β) with the delta method.

The fitter matches `scipy.stats.genpareto.fit` to five decimal places (unit-tested) and runs in about 4 ms, fast enough for the 37,500-fit simulation study.

### 4.2 Estimates

| Parameter | Estimate | Standard error |
|---|---|---|
| Shape ξ | +0.039 | 0.255 |
| Scale β | $10.02bn | $3.20bn |
| Modified scale β* | $9.96bn | — |
| Rate λ | 0.90 per year | 0.17 (Poisson) |

The shape is statistically indistinguishable from zero, so the fitted tail is close to exponential. The standard error of 0.255 means the data cannot distinguish a bounded tail (ξ = −0.4) from a heavy one (ξ = +0.5). This is the root cause of the width of every interval that follows.

### 4.3 Goodness of fit

| Test | Statistic | p-value |
|---|---|---|
| Kolmogorov–Smirnov | 0.129 | 0.71 (naive), **0.33 (parametric bootstrap)** |
| Anderson–Darling | 0.500 | — |
| Cramér–von Mises | 0.070 | — |

Standard KS p-values assume fully specified parameters. When the parameters are estimated from the same sample the test rejects too rarely, which inflates the p-value. The parametric-bootstrap p-value corrects this by refitting each of 400 simulated samples before computing its statistic. At 0.33 the model is not rejected. By comparison, the fit at the 95th-percentile threshold ($0.82bn) has a bootstrap p-value of 0.07.

![Goodness of fit](outputs/figures/06_goodness_of_fit.png)

The PP and QQ plots follow the diagonal. The one visible departure is at the top: Katrina, the second-largest excess, sits well above the QQ line while Harvey sits slightly below it. The two largest losses are closer together ($43.4bn and $40.2bn) than an exponential tail expects its top two order statistics to be. With n = 27 that is one pair of points, not evidence of misfit, but it is the feature a heavier tail would explain and it is consistent with the downward bias in ξ̂ documented in Section 7.

---

## 5. Return levels

### 5.1 Definition

With declustered exceedances arriving at λ per year, the *m*-year return level is the loss exceeded on average once every *m* years:

  *x*ₘ = *u* + (β/ξ)·[(mλ)^ξ − 1]

This is an **occurrence** measure: the size of a single catastrophe. It is not the aggregate annual loss and not a portfolio PML.

### 5.2 Results

| Return period | 10 | 20 | 25 | 50 | **100** | **200** | 250 | 500 |
|---|---|---|---|---|---|---|---|---|
| Loss ($2025 bn) | 24.7 | 32.4 | 34.9 | 42.8 | **51.0** | **59.4** | 62.2 | 70.9 |

![Return level curve](outputs/figures/07_return_level_curve.png)

The empirical plotting positions (Gringorten) track the fitted curve closely. Harvey ($43.4bn) sits at an empirical return period of about 54 years and Katrina ($40.2bn) at about 19 years; the model assigns them 52 and 40 years respectively.

---

## 6. Uncertainty

Three interval methods were implemented and compared, because the ways in which they disagree are informative.

**Delta method.** The return level is linearised in (λ, ξ, β) and its variance is gradient′·Σ·gradient. Σ is assembled from the GPD covariance and an independent Poisson variance for λ, Var(λ̂) = λ/n_years. The analytic gradient is unit-tested against finite differences.

**Bootstrap, year-block.** Whole years are resampled with replacement, then the sample is re-declustered, the GPD refitted, and λ recomputed; 2,000 resamples. Resampling years rather than exceedances propagates rate uncertainty jointly with parameter uncertainty, since an active draw produces both more exceedances and a higher λ. A second bootstrap resamples the cluster maxima with λ held fixed, isolating GPD-parameter uncertainty.

**Profile likelihood.** The model is reparameterised in terms of *x*ₘ itself, β = ξ(*x*ₘ − *u*)/[(mλ)^ξ − 1], and the likelihood-ratio test is inverted against χ²₁.

| | 1-in-100 lower | 1-in-100 upper | 1-in-200 lower | 1-in-200 upper |
|---|---|---|---|---|
| Delta method | $12.5bn | $89.5bn | $5.0bn | $113.8bn |
| Bootstrap (year block) | $20.7bn | $111.3bn | $21.6bn | $173.6bn |
| Bootstrap (exceedance) | $23.0bn | $142.9bn | $24.0bn | $234.6bn |
| **Profile likelihood** | **$33.5bn** | **$274.4bn** | **$36.9bn** | **$470.2bn** |

![Interval comparison](outputs/figures/08_interval_comparison.png)

**The delta method fails in a specific, predictable way.** It forces a symmetric interval onto a quantity that is strongly right-skewed in ξ. A small increase in the shape moves the 200-year level far more than an equal decrease lowers it. The result is an upper bound that is too low and a lower bound that is absurd: $5.0bn for the 200-year event, below the losses of storms that happen every few years and not far above the threshold itself.

**The bootstrap is asymmetric but capped.** Percentile intervals take the right shape, but a resample cannot produce a loss larger than the largest one it contains, so the upper tail is understated. The bootstrap distribution of ξ̂ shows the instability directly: median −0.01, standard deviation 0.35, range −1.70 to +1.00 across 2,000 resamples.

**The profile likelihood is the interval to report.** It is asymmetric by construction, respects the parameter space, and is the method with the best coverage for extreme quantiles in the EVT literature. Its lower bounds ($33.5bn and $36.9bn) are the most defensible statements the data support. Its upper bounds are very wide, and that width is real.

A secondary point: the bootstrap lower bounds for the 100-year level (about $21bn) sit below both Harvey and Katrina. A lower bound below two losses already observed in 30 years is a sign the interval is poorly calibrated in that direction, and another reason to prefer the profile likelihood.

---

## 7. Estimator validation

### 7.1 Design

The analysis rests on an MLE of ξ from 27 exceedances. Whether that is trustworthy is a property of the estimator and can be tested directly by simulating from a GPD with known parameters. The design is a full factorial with ξ ∈ {−0.2, 0, 0.2, 0.4, 0.6} and n ∈ {26, 50, 100, 200, 500}, with 1,500 replicates per cell (37,500 fits). n = 26 matches the study. For each replicate the study records ξ̂ with its Wald interval, and the 100-year return level with its delta-method interval.

### 7.2 Results at the study's sample size (n = 26)

| True ξ | Bias of ξ̂ | RMSE of ξ̂ | Mean reported SE | Actual SD | ξ coverage | RL₁₀₀ coverage |
|---|---|---|---|---|---|---|
| −0.2 | −0.21 | 0.47 | 0.22 | 0.41 | 0.96 | 0.77 |
| 0.0 | −0.16 | 0.40 | 0.23 | 0.37 | 0.89 | 0.73 |
| +0.2 | −0.13 | 0.37 | 0.25 | 0.35 | 0.86 | 0.73 |
| +0.4 | −0.11 | 0.34 | 0.28 | 0.32 | 0.88 | 0.77 |
| +0.6 | −0.08 | 0.37 | 0.32 | 0.36 | 0.90 | 0.76 |

![Estimator validation](outputs/figures/09_estimator_validation.png)

**Bias.** ξ̂ is biased downward by 0.08–0.21 at n = 26. That makes the fitted tail look lighter than it is and biases return levels low. The fitted ξ̂ = +0.04 is therefore more likely an underestimate than an overestimate. The bias falls to under 0.01 by n = 500.

**RMSE.** RMSE on ξ̂ is 0.34–0.47 at n = 26, larger than the spread of plausible values for hurricane loss tails. The shape is effectively unidentified at this sample size.

**Understated standard errors.** Asymptotic standard errors understate the true sampling variability by up to half: a mean reported SE of 0.22–0.25 against an actual spread of 0.35–0.41 for ξ ≤ 0.2. The standard error reported in Section 4.2 is correspondingly optimistic.

**Coverage.** Coverage for ξ itself is tolerable (0.86–0.96), because the downward bias and the underestimated SE partly offset. **Coverage for the 100-year return level is poor: 0.73–0.77 against a nominal 0.95.** It reaches 0.92–0.94 only at n = 500.

### 7.3 Bootstrap coverage

The percentile-bootstrap interval was checked at the fitted design point (n = 27, ξ = 0.04, λ = 0.90), with 80 replicates of 150 resamples each:

| Return level | Nominal | Actual coverage |
|---|---|---|
| 1-in-100 | 0.95 | 0.74 |
| 1-in-200 | 0.95 | 0.75 |

The bootstrap does no better than the delta method. With 80 replicates the Monte Carlo standard error on each figure is about 0.05, so these are indicative rather than precise, but the shortfall is far outside that error.

### 7.4 Implication

**Every confidence interval reported in Section 6 is too narrow.** The simulation study supports reading the profile-likelihood interval as the minimum credible range, and it gives a concrete, quantified reason to treat the $51.0bn point estimate as a central value rather than a precise figure.

---

## 8. Robustness

### 8.1 Stationarity

Kendall's τ between year and annual attributed loss is +0.011 (p = 0.94): no detectable monotone trend in inflation-adjusted loss over 1996–2025. With only 30 years this test has low power, and the absence of detected trend should not be read as evidence of stationarity. The annual cluster count has a dispersion index (variance/mean) of 1.48, indicating mild over-dispersion relative to Poisson. Active and quiet seasons cluster, which a Poisson rate does not capture, so the rate uncertainty in the delta method is modestly understated.

### 8.2 Attribution

| Mode | Total loss | Clusters | ξ̂ | 1-in-100 | 1-in-200 |
|---|---|---|---|---|---|
| strict | $249.2bn | 21 | −0.03 | $36.0bn | $41.2bn |
| episode | $363.3bn | 23 | −0.03 | $48.4bn | $55.4bn |
| **broad** | **$445.8bn** | **27** | **+0.04** | **$51.0bn** | **$59.4bn** |
| window | $515.0bn | 29 | +0.38 | $90.7bn | $123.5bn |

![Attribution sensitivity](outputs/figures/10_attribution_sensitivity.png)

**Attribution is the largest source of model uncertainty in the study,** larger than threshold, run length or missing-data treatment. The 100-year level ranges from $36bn to $91bn across the four rules. `strict` and `episode` fall below the 25-cluster floor and are fitted for comparison only. `window` roughly doubles the 100-year level, because sweeping in coincident damage both adds exceedances and thickens the tail (ξ̂ = +0.38). It is judged to over-attribute, but it bounds how far the result could move under a looser rule.

### 8.3 Missing damage

| Policy | Rows imputed | Clusters | ξ̂ | 1-in-100 | 1-in-200 |
|---|---|---|---|---|---|
| blank = zero | 0 | 27 | +0.04 | $51.0bn | $59.4bn |
| blank = median by type and decade | 8,786 | 29 | +0.12 | $54.5bn | $65.2bn |

Imputation raises the 100-year level by $3.5bn (7%). Treating blanks as zero is the lower bound, and the impact is small next to the attribution effect.

---

## 9. Assumptions

1. **Independence of cluster maxima.** Declustered storm maxima are treated as independent draws. The run-length sensitivity supports this at the event level; the Poisson over-dispersion in Section 8.1 suggests seasonal dependence remains.
2. **Poisson arrivals.** Exceedances arrive as a homogeneous Poisson process at rate λ. The dispersion index of 1.48 indicates mild over-dispersion.
3. **Stationarity.** The loss-generating process, after CPI adjustment, is constant over 1996–2025. No trend is detected, but the test is weak.
4. **The GPD limit holds above $1.70bn.** Supported by parameter stability, the MRL plot and goodness-of-fit tests, but only with 27 observations.
5. **CPI-U is an adequate deflator.** Price level only; no adjustment for exposure growth (Section 10).
6. **NCEI damage estimates are unbiased at the event level.** They are not (Section 10). The model describes NCEI-recorded losses as recorded.
7. **Daily national aggregation.** Two simultaneous landfalls on the same day are treated as one catastrophe. This is rare in the record, and it is how a per-occurrence reinsurance hours clause would often treat them too.

---

## 10. Limitations

**NCEI damage understates catastrophic losses.** This is the most important limitation. NCEI damage figures are field estimates made by local National Weather Service offices, not settled loss data. Katrina appears here at $40.2bn for its peak day and roughly $70bn across the storm in 2025 dollars, well short of published economic loss estimates that exceed $100bn in nominal terms. The return levels in this report are return levels **for NCEI-recorded damage**. They are not estimates of true economic loss or insured loss, and they should not be used as a probable maximum loss without calibrating the recording ratio against an independent source such as NCEI's Billion-Dollar Disasters series or industry loss estimates.

**No exposure normalisation.** CPI adjustment corrects for prices but not for the growth in the amount and value of coastal property. A 1996 storm striking today's coastline would cost more than its inflation-adjusted 1996 loss. Standard normalisation (Pielke et al.) scales by real wealth per capita and population as well, which would raise the earlier losses and increase the return levels. `config.EXPOSURE_GROWTH_RATE` provides a hook for a flat real growth adjustment as a sensitivity; it is set to zero in the base case.

**A short record.** Thirty years supplies 27 catastrophes above threshold. Extrapolating to 100- and 200-year levels means extrapolating well beyond the data, and Section 7 shows what that costs. No statistical technique fixes this; only more data, pooling across regions or perils, or informative priors can.

**Attribution is heuristic.** Named-storm narrative matching can misfire in both directions: a non-tropical flood whose narrative says "the worst since Hurricane Agnes" is swept in, and a genuine tropical event with a sparse narrative is missed. Storm labels in the outputs are ranked by mention frequency and are occasionally wrong in the second position (for example "Maria, San" from "San Juan"). They are for readability only and play no part in the modelling.

**No climate signal.** The model assumes a stationary climate. Evidence of increasing rainfall intensity and rapid intensification in Atlantic hurricanes would, if incorporated, argue for a trend in the scale parameter or a non-stationary GPD.

**Seasonal clustering.** Over-dispersion in annual counts means very active years (2004, 2005, 2017) are more likely than a Poisson model implies. An aggregate annual loss model would need a negative binomial frequency or explicit seasonal dependence.

**Occurrence, not aggregate.** Return levels here describe a single catastrophe. They are not annual aggregate losses, so they correspond to a per-occurrence rather than an aggregate reinsurance structure.

---

## References

- Coles, S. (2001). *An Introduction to Statistical Modeling of Extreme Values*. Springer.
- Grimshaw, S. D. (1993). Computing maximum likelihood estimates for the generalized Pareto distribution. *Technometrics*, 35(2), 185–191.
- Hosking, J. R. M. and Wallis, J. R. (1987). Parameter and quantile estimation for the generalized Pareto distribution. *Technometrics*, 29(3), 339–349.
- Pielke, R. A., Jr. et al. (2008). Normalized hurricane damage in the United States: 1900–2005. *Natural Hazards Review*, 9(1), 29–42.
- Smith, R. L. and Weissman, I. (1994). Estimating the extremal index. *Journal of the Royal Statistical Society B*, 56(3), 515–528.
- NOAA National Centers for Environmental Information. Storm Events Database. https://www.ncdc.noaa.gov/stormevents/
