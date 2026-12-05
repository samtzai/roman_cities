"""Sanity checks of the empire pipeline outputs (stage ``empire_test``; skipped before a run)."""

from pathlib import Path

import pandas as pd
import pytest

from src.utils.io import read_json

OUT = Path("outputs/empire")
pytestmark = pytest.mark.skipif(
    not (OUT / "reports" / "best.json").exists(), reason="run `dvc repro empire_aggregate` first"
)


def test_every_region_and_model_is_scored():
    s = pd.read_csv(OUT / "reports" / "summary.csv")
    places = pd.read_csv(OUT / "data" / "places.csv")
    assert set(s.model) == {"global", "region", "province_pooled"}
    assert set(s.post) == {"none", "prior"}
    assert (s.n == len(places)).all()
    assert s.mae_km.between(20, 400).all() and (s.r2_km <= 1).all()
    by_region = pd.read_csv(OUT / "reports" / "by_region.csv")
    assert set(by_region.region_id) == set(places.region_id)


def test_best_beats_baseline_significantly():
    best = read_json(OUT / "reports" / "best.json")
    e = pd.read_csv(OUT / "reports" / "summary.csv")

    def mae(k):
        return float(e[(e.model == k["model"]) & (e.post == k["post"])].mae_km.iloc[0])

    assert mae(best["best"]) <= mae(best["baseline"])
    assert mae(best["best"]) == e.mae_km.min()
    t = pd.read_csv(OUT / "reports" / "paired_tests.csv")
    t = t[
        (t.scope == "empire")
        & (t.model == best["best"]["model"])
        & (t.post == best["best"]["post"])
    ]
    assert t.iloc[0].significant and t.iloc[0].delta_mean_km < 0


def test_viable_regions_only():
    places = pd.read_csv(OUT / "data" / "places.csv")
    assert set(places.empire_status) <= {"inside", "partial"}
    assert places.groupby("region_id").size().min() >= 40
    assert (OUT / "data" / "excluded.csv").exists()


def test_figures_exist():
    names = [
        "0_the_data",
        "1_coverage",
        "2_the_correction",
        "2b_the_grid",
        "3_how_good",
        "4_confidence",
    ]
    for n in names:
        assert (OUT / "figures" / f"{n}.png").stat().st_size > 10_000
