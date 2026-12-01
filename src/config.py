"""Central configuration for the hurricane EVT study.

Every modelling choice that a reviewer might want to challenge is a named
constant here rather than a literal buried in the analysis code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
TAB_DIR = OUTPUT_DIR / "tables"

# --------------------------------------------------------------------------
# Event attribution
# --------------------------------------------------------------------------

# "Anchor" event types. An NCEI episode is treated as tropical-cyclone-related
# if it contains at least one event of one of these types.
TC_ANCHOR_TYPES: frozenset[str] = frozenset(
    {
        "Hurricane (Typhoon)",
        "Hurricane",
        "Hurricane/Typhoon",
        "Tropical Storm",
        "Tropical Depression",
        "Marine Hurricane/Typhoon",
        "Marine Tropical Storm",
        "Marine Tropical Depression",
    }
)

# Event types that are counted as TC damage on their own, without needing an
# anchor in the same episode. Deliberately empty by default: storm surge and
# coastal flood also arise from extratropical systems, so we only pick them up
# through episode linkage.
TC_STANDALONE_TYPES: frozenset[str] = frozenset()

# ATTRIBUTION controls which event records contribute damage:
#   "episode" - every event inside a TC-anchored episode (captures the inland
#               flood, tornado and wind damage that a landfalling hurricane
#               causes but that NCEI files under non-TC event types).
#   "strict"  - only events whose own EVENT_TYPE is an anchor type.
#   "broad"   - episode linkage plus narrative mentions of a *named* storm;
#               this is what recovers post-tropical Sandy (2012), which NCEI
#               files under Coastal Flood and High Wind.
#   "window"  - broad, plus same-state events within WINDOW_DAYS.
ATTRIBUTION: str = "broad"
WINDOW_DAYS: int = 2

# Pacific-basin territories are excluded: they are typhoon-exposed, not
# Atlantic-hurricane-exposed, and mixing basins breaks the i.i.d. assumption
# underlying a single GPD fit.
EXCLUDED_STATES: frozenset[str] = frozenset(
    {
        "GUAM",
        "AMERICAN SAMOA",
        "NORTHERN MARIANA ISLANDS",
        "HAWAII",
        "E PACIFIC",
        "GULF OF ALASKA",
        "ALASKA",
    }
)

# Set to an int to override the automatically detected start of the usable
# record. None = detect it from the data (see data_prep.detect_record_start).
RECORD_START_OVERRIDE: int | None = None

# --------------------------------------------------------------------------
# Losses
# --------------------------------------------------------------------------

INCLUDE_CROP_DAMAGE: bool = False  # property only in the base case
BASE_YEAR: int = 2025  # all losses expressed in BASE_YEAR dollars

# Optional real exposure-growth adjustment on top of CPI (Pielke-style
# normalisation proxy). 0.0 disables it; the base case is inflation-only.
EXPOSURE_GROWTH_RATE: float = 0.0

# Treatment of blank DAMAGE_PROPERTY inside TC episodes.
#   "zero"   - blank means no recorded damage (base case)
#   "impute" - blank is filled with the median non-zero damage for the same
#              event type and decade (sensitivity case)
MISSING_DAMAGE_POLICY: str = "zero"

# Damage strings above this nominal value are flagged for manual review.
# NCEI has documented magnitude-suffix errors (the canonical case is a 2006
# flood keyed as $115B instead of $115M).
IMPLAUSIBLE_NOMINAL_THRESHOLD: float = 5e10

# --------------------------------------------------------------------------
# Declustering
# --------------------------------------------------------------------------

RUN_LENGTH_DAYS: int = 3  # base case r
RUN_LENGTH_GRID: tuple[int, ...] = (1, 2, 3, 4, 5, 7, 10, 14)

# --------------------------------------------------------------------------
# Threshold / GPD
# --------------------------------------------------------------------------

# The grid has to reach high quantiles. Daily attributed loss spans nine
# orders of magnitude, from $1k nuisance days to $43bn for Harvey, and the
# GPD limit does not take hold anywhere in the lower half of that range:
# xi drifts from about 3.3 down to 0 as the threshold rises. Stopping the
# grid at the 95th percentile hides the stable region entirely.
THRESHOLD_QUANTILE_GRID: tuple[float, ...] = tuple(
    round(q, 4) for q in np.concatenate([
        np.arange(0.50, 0.90, 0.01), np.arange(0.90, 0.995, 0.004)
    ])
)

# 30 years of record yield only ~35 catastrophes, so demanding 30+
# exceedances would force the threshold below the stable region. 25 is the
# floor; the simulation study quantifies what that sample size costs.
MIN_EXCEEDANCES: int = 25

# Set to a dollar amount to pin the threshold; None uses the diagnostic
# suggestion from threshold.suggest_threshold. Pin it once the diagnostics
# have been read, so the choice is recorded rather than recomputed.
#
# Pinned at $1.70bn (2025 USD) after reading the diagnostics; see REPORT.md
# section 3. Below it the shape estimate is still falling (xi = 0.28 at
# $1.2bn, 0.16 at $1.6bn); from $1.70bn up it has settled near zero and the
# 100-year level sits on a plateau of $48-52bn. It is the lowest threshold on
# that plateau, so it keeps the most data (27 clusters) of any stable choice.
# The automatic rule is not trusted on its own here: small changes to event
# attribution moved its answer between $1.27bn and $1.86bn.
THRESHOLD_OVERRIDE: float | None = 1.70e9

# --------------------------------------------------------------------------
# Return levels and uncertainty
# --------------------------------------------------------------------------

RETURN_PERIODS: tuple[int, ...] = (10, 20, 25, 50, 100, 200, 250, 500)
HEADLINE_RETURN_PERIODS: tuple[int, ...] = (100, 200)
CONFIDENCE_LEVEL: float = 0.95
N_BOOTSTRAP: int = 2000
RANDOM_SEED: int = 20260920

# --------------------------------------------------------------------------
# Estimator validation
# --------------------------------------------------------------------------

SIM_XI_GRID: tuple[float, ...] = (-0.20, 0.00, 0.20, 0.40, 0.60)
SIM_N_GRID: tuple[int, ...] = (26, 50, 100, 200, 500)  # 26 = this study
SIM_BETA: float = 1.0
SIM_REPLICATES: int = 2000


@dataclass(frozen=True)
class RunConfig:
    """Snapshot of every setting used for one pipeline run.

    Written to outputs/tables/run_config.json so that any figure or table in
    the repository can be traced back to the exact settings that produced it.
    """

    attribution: str = ATTRIBUTION
    include_crop: bool = INCLUDE_CROP_DAMAGE
    base_year: int = BASE_YEAR
    exposure_growth: float = EXPOSURE_GROWTH_RATE
    missing_policy: str = MISSING_DAMAGE_POLICY
    run_length: int = RUN_LENGTH_DAYS
    threshold_quantile: float | None = None
    threshold_value: float | None = None
    n_bootstrap: int = N_BOOTSTRAP
    seed: int = RANDOM_SEED
    years_available: tuple[int, ...] = field(default_factory=tuple)
    years_missing: tuple[int, ...] = field(default_factory=tuple)
