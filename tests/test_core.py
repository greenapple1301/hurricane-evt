"""Unit tests for the parts of the pipeline a reviewer is most likely to doubt."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_prep import extract_storm_names, parse_damage  # noqa: E402
from src.declustering import runs_decluster  # noqa: E402
from src.gpd import fit_gpd, gpd_rvs  # noqa: E402
from src.return_levels import (  # noqa: E402
    return_level, return_level_gradient, return_period_of_loss,
)


# ------------------------------------------------------------ damage parsing
@pytest.mark.parametrize(
    "raw, value, flag",
    [
        ("1.20M", 1.2e6, "recorded"),
        ("5.00K", 5e3, "recorded"),
        ("3.5B", 3.5e9, "recorded"),
        ("2h", 200.0, "recorded"),
        ("250", 250.0, "recorded"),
        ("0.00K", 0.0, "zero"),
        ("0", 0.0, "zero"),
        ("", 0.0, "missing"),
        (np.nan, 0.0, "missing"),
        (None, 0.0, "missing"),
        ("abc", 0.0, "unparseable"),
    ],
)
def test_parse_damage(raw, value, flag):
    v, f = parse_damage(raw)
    assert f == flag
    assert v == pytest.approx(value)


def test_storm_names_filter_artifacts():
    names = extract_storm_names([
        "Hurricane Katrina made landfall. Hurricane Katrinamoved inland.",
        "Tropical Storm Warning issued. Hurricane Force winds.",
    ])
    assert names == {"Katrina"}


# ---------------------------------------------------------------- declustering
def _series(values):
    idx = pd.date_range("2000-01-01", periods=len(values), freq="D")
    return pd.Series(values, index=idx, dtype=float)


def test_runs_rule_separation():
    # Exceedances on days 1, 3, 7: one non-exceedance day between the first
    # pair, three between the second pair.
    s = _series([0, 5, 0, 6, 0, 0, 0, 7, 0, 0])
    assert runs_decluster(s, 1.0, 1).n_clusters == 3
    assert runs_decluster(s, 1.0, 2).n_clusters == 2
    assert runs_decluster(s, 1.0, 4).n_clusters == 1


def test_cluster_keeps_maximum():
    s = _series([0, 5, 9, 4, 0, 0, 0])
    res = runs_decluster(s, 1.0, 2)
    assert res.n_clusters == 1
    assert res.peaks.iloc[0] == 9
    assert res.extremal_index == pytest.approx(1 / 3)


def test_clusters_do_not_bridge_record_gaps():
    a = pd.Series([0, 5, 0], index=pd.date_range("2000-12-29", periods=3))
    b = pd.Series([6, 0, 0], index=pd.date_range("2002-01-01", periods=3))
    s = pd.concat([a, b]).astype(float)
    # Without gap handling a huge run length would merge these.
    assert runs_decluster(s, 1.0, 1000).n_clusters == 2


# --------------------------------------------------------------------- GPD fit
@pytest.mark.parametrize("xi", [-0.3, 0.0, 0.25, 0.6])
def test_fit_matches_scipy(xi):
    rng = np.random.default_rng(42)
    y = gpd_rvs(800, xi, 2.0, rng)
    ours = fit_gpd(y, 0.0)
    c, _, scale = stats.genpareto.fit(y, floc=0)
    assert ours.xi == pytest.approx(c, abs=2e-3)
    assert ours.beta == pytest.approx(scale, rel=2e-3)


def test_fit_recovers_parameters_large_n():
    rng = np.random.default_rng(1)
    est = np.array([fit_gpd(gpd_rvs(2000, 0.2, 1.0, rng), 0.0).xi for _ in range(40)])
    assert abs(est.mean() - 0.2) < 0.02


def test_threshold_is_subtracted():
    rng = np.random.default_rng(3)
    y = gpd_rvs(500, 0.1, 1.0, rng)
    a = fit_gpd(y, 0.0)
    b = fit_gpd(y + 100.0, 100.0)
    assert a.xi == pytest.approx(b.xi, abs=1e-6)
    assert a.beta == pytest.approx(b.beta, rel=1e-6)


# --------------------------------------------------------------- return levels
def test_return_level_inverts():
    u, xi, beta, rate = 10.0, 0.2, 3.0, 0.8
    x100 = return_level(100, u, xi, beta, rate)
    assert return_period_of_loss(x100, u, xi, beta, rate) == pytest.approx(100.0)


def test_return_level_exponential_limit():
    beta, rate = 2.0, 1.0
    near = return_level(100, 0.0, 1e-9, beta, rate)
    assert near == pytest.approx(beta * np.log(100 * rate), rel=1e-6)


def test_return_level_below_threshold_is_nan():
    assert np.isnan(return_level(0.5, 1.0, 0.1, 1.0, rate=1.0))


def test_gradient_matches_finite_difference():
    m, xi, beta, rate = 100.0, 0.15, 5.0, 0.9
    g = return_level_gradient(m, xi, beta, rate)
    h = 1e-6
    p = np.array([rate, xi, beta])

    def f(v):
        return return_level(m, 0.0, v[1], v[2], v[0])

    fd = np.array([(f(p + h * e) - f(p - h * e)) / (2 * h) for e in np.eye(3)])
    assert g == pytest.approx(fd, rel=1e-4)
