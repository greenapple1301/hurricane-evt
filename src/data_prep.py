"""Load NCEI Storm Events, attribute damage to tropical cyclones, deflate.

Three facts about this source drive the design of this module.

1. Damage is recorded per county/zone per event type, so one landfalling
   hurricane generates hundreds of rows over several days and states.

2. Much hurricane damage is *not* filed under a tropical event type.
   Harvey's losses sit largely under "Flood" and "Flash Flood"; Sandy came
   ashore post-tropical and is filed under "Coastal Flood" and "High Wind".
   An EVENT_TYPE filter alone recovers about 14% of Harvey and almost none
   of Sandy. Attribution therefore has to combine several signals.

3. Before 1996 the database contains only Tornado, Thunderstorm Wind and
   Hail. There is no hurricane loss in it at all for 1985-1995 -- Andrew's
   1992 record shows $1.4B of damage nationwide across all perils. The
   usable record starts in 1996, and `detect_record_start` finds that
   boundary from the data rather than hard-coding it.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg

# --------------------------------------------------------------------------
# Damage string parsing
# --------------------------------------------------------------------------

_SUFFIX = {"H": 1e2, "K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}
_DAMAGE_RE = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*([HKMBT]?)\s*$", re.IGNORECASE)

USECOLS = [
    "BEGIN_YEARMONTH", "BEGIN_DAY", "EPISODE_ID", "EVENT_ID", "STATE", "YEAR",
    "EVENT_TYPE", "CZ_NAME", "DAMAGE_PROPERTY", "DAMAGE_CROPS",
    "EPISODE_NARRATIVE", "EVENT_NARRATIVE",
]


def parse_damage(raw: object) -> tuple[float, str]:
    """Parse an NCEI damage string into dollars plus a provenance flag.

    Flags: "recorded" (positive figure), "zero" (explicit 0 / 0.00K),
    "missing" (blank -- no estimate was made, which is not a claim of nil),
    "unparseable" (non-empty but uninterpretable).

    >>> parse_damage("1.20M")[0]
    1200000.0
    >>> parse_damage("")[1]
    'missing'
    >>> parse_damage("0.00K")[1]
    'zero'
    """
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return 0.0, "missing"
    s = str(raw).strip()
    if s == "" or s.lower() in {"nan", "none"}:
        return 0.0, "missing"
    m = _DAMAGE_RE.match(s)
    if not m:
        return 0.0, "unparseable"
    value = float(m.group(1)) * _SUFFIX.get(m.group(2).upper(), 1.0)
    return (value, "zero") if value == 0.0 else (value, "recorded")


def _parse_damage_series(s: pd.Series) -> tuple[pd.Series, pd.Series]:
    parsed = [parse_damage(v) for v in s.to_numpy()]
    return (
        pd.Series([p[0] for p in parsed], index=s.index, dtype="float64"),
        pd.Series([p[1] for p in parsed], index=s.index, dtype="object"),
    )


# --------------------------------------------------------------------------
# Narrative-based detection of named tropical cyclones
# --------------------------------------------------------------------------

# Deliberately requires a *named* storm. The bare word "hurricane" appears in
# "hurricane-force winds", which NWS uses for extratropical systems too, and
# matching on it sweeps unrelated convective damage into the sample.
# The trigger phrase is matched case-insensitively ("Hurricane Katrina" and
# "hurricane Katrina" both occur) while the name itself must be capitalised.
# A scoped (?i:...) flag does both; a global IGNORECASE would let the name
# group match any lowercase word.
_NAMED_TC_RE = re.compile(
    r"(?i:hurricane|tropical storm|tropical depression|post[-\s]tropical cyclone"
    r"|remnants of(?:\s+(?:hurricane|tropical storm|tropical depression))?)"
    r"\s+([A-Z][a-z]{2,12})\b"
)

_NAME_STOPWORDS = frozenset(
    {
        "Force", "Warning", "Warnings", "Watch", "Watches", "Season", "Conditions",
        "Center", "Winds", "Wind", "Damage", "Landfall", "Made", "Strength",
        "Intensity", "Status", "Track", "System", "Hunters", "Local", "Storm",
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday",
        "Sunday", "January", "February", "March", "April", "June", "July",
        "August", "September", "October", "November", "December",
        "The", "This", "That", "Which", "While", "After", "Before", "During",
        "Across", "Along", "Near", "Over", "From", "Into", "With", "Was", "Were",
        # Tokens produced when one trigger phrase runs into another, e.g.
        # "post-tropical cyclone Hurricane Sandy" or "Tropical Storm Eastern".
        "Hurricane", "Tropical", "Cyclone", "Depression", "Post", "Eastern",
        "Western", "Northern", "Southern", "Central", "Coastal", "Inland",
        "Remnants", "Moved", "Moving", "Formed", "Developed", "Weakened",
    }
)


def extract_storm_names(texts) -> set[str]:
    """Pull plausible tropical cyclone names out of narrative text."""
    names: set[str] = set()
    for txt in texts:
        if not txt:
            continue
        for m in _NAMED_TC_RE.finditer(str(txt)):
            nm = m.group(1)
            if nm not in _NAME_STOPWORDS:
                names.add(nm)
    # Drop run-together artifacts such as "Katrinamoved" (source text with a
    # missing space) when the clean name is also present.
    return {n for n in names if not any(o != n and n.startswith(o) for o in names)}


def rank_storm_names(texts, top: int = 2) -> str:
    """Most frequently mentioned storm names across a set of narratives.

    Narratives routinely compare a storm with historical ones ("the worst
    surge since Hurricane Camille"), so taking every name that appears -- or
    sorting them alphabetically -- mislabels the event. The storm actually
    being described is mentioned far more often than any comparison.
    """
    from collections import Counter

    counts: Counter = Counter()
    for txt in texts:
        if not txt:
            continue
        for m in _NAMED_TC_RE.finditer(str(txt)):
            nm = m.group(1)
            if nm not in _NAME_STOPWORDS:
                counts[nm] += 1
    for nm in list(counts):
        if any(o != nm and nm.startswith(o) for o in counts):
            counts.pop(nm)
    return ", ".join(n for n, _ in counts.most_common(top))


def _narrative_hit(txt: str) -> bool:
    for m in _NAMED_TC_RE.finditer(txt):
        if m.group(1) not in _NAME_STOPWORDS:
            return True
    return False


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def discover_files(raw_dir: Path) -> dict[int, Path]:
    """Map year -> details file. Fatalities and locations files are ignored:
    only the details files carry DAMAGE_PROPERTY."""
    out: dict[int, Path] = {}
    for p in sorted(Path(raw_dir).glob("StormEvents_details*.csv.gz")):
        m = re.search(r"_d(\d{4})_", p.name)
        if m:
            out[int(m.group(1))] = p
    return dict(sorted(out.items()))


def _to_date(ym: pd.Series, day: pd.Series) -> pd.Series:
    ym = pd.to_numeric(ym, errors="coerce")
    day = pd.to_numeric(day, errors="coerce")
    return pd.to_datetime(
        pd.DataFrame(
            {"year": ym // 100, "month": ym % 100, "day": day.clip(lower=1, upper=31)}
        ),
        errors="coerce",
    )


def load_events(raw_dir: Path) -> pd.DataFrame:
    """Read every details file into one event-level frame."""
    files = discover_files(raw_dir)
    if not files:
        raise FileNotFoundError(f"No StormEvents_details files found in {raw_dir}")

    frames = []
    for year, path in files.items():
        df = pd.read_csv(
            path,
            usecols=lambda c: c in USECOLS,
            dtype={"DAMAGE_PROPERTY": "object", "DAMAGE_CROPS": "object"},
            low_memory=False,
        )
        df["source_year"] = year
        frames.append(df)

    ev = pd.concat(frames, ignore_index=True)
    ev["STATE"] = ev["STATE"].astype("string").str.strip().str.upper()
    ev["EVENT_TYPE"] = ev["EVENT_TYPE"].astype("string").str.strip()
    ev["begin_date"] = _to_date(ev["BEGIN_YEARMONTH"], ev["BEGIN_DAY"])
    ev["year"] = ev["begin_date"].dt.year.fillna(ev["source_year"]).astype("int64")
    ev["narrative"] = (
        ev["EPISODE_NARRATIVE"].fillna("").astype(str)
        + " "
        + ev["EVENT_NARRATIVE"].fillna("").astype(str)
    )
    return ev


def detect_record_start(
    events: pd.DataFrame, min_event_types: int = 10
) -> tuple[int, pd.DataFrame]:
    """Find the first year the archive records perils beyond tornado,
    thunderstorm wind and hail.

    NCEI expanded Storm Events from three perils to the full set in 1996.
    Earlier years contain no tropical cyclone records at all, so including
    them would count real years of zero hurricane exposure and deflate the
    Poisson rate of threshold exceedance.
    """
    by_year = (
        events.groupby("source_year")
        .agg(
            n_event_types=("EVENT_TYPE", "nunique"),
            n_anchor_rows=("EVENT_TYPE", lambda s: int(s.isin(cfg.TC_ANCHOR_TYPES).sum())),
            n_rows=("EVENT_TYPE", "size"),
        )
        .reset_index()
        .rename(columns={"source_year": "year"})
    )
    usable = by_year.loc[
        (by_year["n_event_types"] >= min_event_types) & (by_year["n_anchor_rows"] > 0),
        "year",
    ]
    if usable.empty:
        raise ValueError("No year in the archive records tropical cyclone events.")
    return int(usable.min()), by_year


# --------------------------------------------------------------------------
# Tropical cyclone attribution
# --------------------------------------------------------------------------

ATTRIBUTION_MODES = ("strict", "episode", "broad", "window")


def tc_flag(
    events: pd.DataFrame,
    attribution: str = cfg.ATTRIBUTION,
    window_days: int = cfg.WINDOW_DAYS,
) -> np.ndarray:
    """Boolean array marking rows whose damage counts as TC loss.

    strict  - EVENT_TYPE is a tropical anchor type.
    episode - strict, plus every event sharing an episode with an anchor.
    broad   - episode, plus events whose narrative names a tropical cyclone.
              This is what recovers post-tropical Sandy.
    window  - broad, plus any event in the same state within `window_days`
              of an already-attributed event. Most inclusive, and it
              over-attributes unrelated damage that merely coincides.

    Returns an array rather than a copied frame: the event table has ~1.8M
    rows and the sensitivity analysis evaluates every mode, so copying the
    whole frame per mode exhausts memory.
    """
    if attribution not in ATTRIBUTION_MODES:
        raise ValueError(f"unknown attribution mode: {attribution!r}")

    flag = events["EVENT_TYPE"].isin(cfg.TC_ANCHOR_TYPES).to_numpy(dtype=bool).copy()
    if attribution == "strict":
        return flag

    # Episode ids repeat across years, so key on (source year, episode id).
    ep_key = (
        events["source_year"].to_numpy().astype("int64") * 100_000_000
        + pd.to_numeric(events["EPISODE_ID"], errors="coerce").fillna(-1).to_numpy().astype("int64")
    )
    flag |= np.isin(ep_key, np.unique(ep_key[flag]))
    if attribution == "episode":
        return flag

    flag |= np.fromiter(
        (_narrative_hit(t) for t in events["narrative"].to_numpy()),
        dtype=bool,
        count=len(events),
    )
    if attribution == "broad":
        return flag

    # Dilate the attributed set by +/- window_days within each state. Done
    # per state with searchsorted rather than by building a set of
    # (state, date) tuples, which is what ran the container out of memory.
    day = events["begin_date"].to_numpy().astype("datetime64[D]").astype("int64")
    valid_day = ~pd.isna(events["begin_date"]).to_numpy()
    states = events["STATE"].fillna("?").to_numpy()
    codes, uniq = pd.factorize(states)

    out = flag.copy()
    order = np.argsort(codes, kind="stable")
    codes_sorted = codes[order]
    bounds = np.searchsorted(codes_sorted, np.arange(len(uniq)), side="left")
    bounds = np.append(bounds, len(codes_sorted))

    for s in range(len(uniq)):
        idx = order[bounds[s] : bounds[s + 1]]
        idx = idx[valid_day[idx]]
        if idx.size == 0:
            continue
        anchor_days = np.unique(day[idx][flag[idx]])
        if anchor_days.size == 0:
            continue
        d = day[idx]
        pos = np.searchsorted(anchor_days, d)
        near = np.zeros(d.size, dtype=bool)
        left = np.clip(pos - 1, 0, anchor_days.size - 1)
        right = np.clip(pos, 0, anchor_days.size - 1)
        near |= np.abs(d - anchor_days[left]) <= window_days
        near |= np.abs(d - anchor_days[right]) <= window_days
        out[idx] |= near

    return out


def flag_tc_events(
    events: pd.DataFrame,
    attribution: str = cfg.ATTRIBUTION,
    window_days: int = cfg.WINDOW_DAYS,
) -> pd.DataFrame:
    """Convenience wrapper returning the subset of TC-attributed rows."""
    flag = tc_flag(events, attribution, window_days)
    out = events.loc[flag].copy()
    out["is_tc"] = True
    return out


# --------------------------------------------------------------------------
# Damage assembly
# --------------------------------------------------------------------------


def build_loss_table(
    events: pd.DataFrame,
    cpi: pd.DataFrame,
    include_crop: bool = cfg.INCLUDE_CROP_DAMAGE,
    base_year: int = cfg.BASE_YEAR,
    missing_policy: str = cfg.MISSING_DAMAGE_POLICY,
    exposure_growth: float = cfg.EXPOSURE_GROWTH_RATE,
) -> tuple[pd.DataFrame, dict]:
    """Attach parsed, deflated losses to TC-attributed events."""
    ev = events.loc[events["is_tc"]].copy()
    ev = ev.loc[~ev["STATE"].isin(cfg.EXCLUDED_STATES)]

    prop, prop_flag = _parse_damage_series(ev["DAMAGE_PROPERTY"])
    ev["property_nominal"] = prop
    ev["property_flag"] = prop_flag

    if include_crop:
        crop, crop_flag = _parse_damage_series(ev["DAMAGE_CROPS"])
        ev["crop_nominal"], ev["crop_flag"] = crop, crop_flag
    else:
        ev["crop_nominal"], ev["crop_flag"] = 0.0, "excluded"

    implausible = ev.loc[prop > cfg.IMPLAUSIBLE_NOMINAL_THRESHOLD]
    quality = {
        "tc_event_rows": int(len(ev)),
        "property_flag_counts": {k: int(v) for k, v in prop_flag.value_counts().items()},
        "n_implausible": int(len(implausible)),
        "implausible_rows": implausible[
            ["year", "STATE", "EVENT_TYPE", "DAMAGE_PROPERTY"]
        ].to_dict("records"),
    }

    if missing_policy == "impute":
        ev["decade"] = (ev["year"] // 10) * 10
        med = (
            ev.loc[ev["property_flag"] == "recorded"]
            .groupby(["decade", "EVENT_TYPE"])["property_nominal"]
            .median()
        )
        mask = (ev["property_flag"] == "missing").to_numpy()
        fill = pd.Series(
            np.asarray(
                ev.set_index(["decade", "EVENT_TYPE"]).index.map(med), dtype="float64"
            ),
            index=ev.index,
        ).fillna(0.0)
        ev.loc[mask, "property_nominal"] = fill.to_numpy()[mask]
        quality["n_imputed"] = int(mask.sum())
    elif missing_policy != "zero":
        raise ValueError(f"unknown missing_damage_policy: {missing_policy!r}")

    ev["nominal_loss"] = ev["property_nominal"] + ev["crop_nominal"]

    cpi_map = cpi.set_index("year")["cpi_u"]
    base_cpi = float(cpi_map.loc[base_year])
    ev["cpi"] = ev["year"].map(cpi_map)
    if ev["cpi"].isna().any():
        raise ValueError(
            f"CPI missing for years: {sorted(ev.loc[ev['cpi'].isna(), 'year'].unique())}"
        )

    ev["deflator"] = base_cpi / ev["cpi"]
    if exposure_growth:
        ev["deflator"] *= (1.0 + exposure_growth) ** (base_year - ev["year"])
    ev["real_loss"] = ev["nominal_loss"] * ev["deflator"]
    return ev, quality


# --------------------------------------------------------------------------
# Aggregation to a daily national series
# --------------------------------------------------------------------------


def daily_series(
    loss_events: pd.DataFrame, years: list[int]
) -> tuple[pd.Series, pd.DataFrame]:
    """Collapse events to one national loss figure per calendar day.

    Days inside `years` with no attributed loss are filled with zero: runs
    declustering has to be able to count consecutive non-exceedance days.
    Years absent from the archive are simply not in the index, and the
    declustering code treats each contiguous block separately so a cluster
    never bridges a gap in the record.
    """
    ev = loss_events.dropna(subset=["begin_date"]).copy()
    ev["date"] = ev["begin_date"].dt.normalize()
    ev = ev.loc[ev["date"].dt.year.isin(set(years))]

    idx = pd.DatetimeIndex(
        np.concatenate(
            [
                pd.date_range(f"{y}-01-01", f"{y}-12-31", freq="D").to_numpy()
                for y in sorted(years)
            ]
        )
    )
    series = (
        ev.groupby("date")["real_loss"].sum().reindex(idx, fill_value=0.0).sort_index()
    )
    series.index.name, series.name = "date", "loss"

    detail = (
        ev.groupby("date")
        .agg(
            n_events=("EVENT_ID", "size"),
            n_states=("STATE", "nunique"),
            top_state=("STATE", lambda s: s.mode().iat[0] if len(s.mode()) else ""),
        )
        .reindex(idx)
    )
    detail["storm_names"] = (
        ev.groupby("date")["narrative"]
        .apply(lambda s: ", ".join(sorted(extract_storm_names(s.to_numpy()))[:3]))
        .reindex(idx)
        .fillna("")
    )
    detail.index.name = "date"
    return series, detail


def load_cpi(path: Path | None = None) -> pd.DataFrame:
    return pd.read_csv(path or (cfg.DATA_DIR / "cpi_u_annual.csv"), comment="#")
