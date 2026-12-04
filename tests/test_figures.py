"""Smoke test of the figure module on synthetic data (no cache, no network)."""

import os

import numpy as np
import pandas as pd
import pytest

from src.figures import (
    Basemap,
    FiguresDataMissing,
    affine_fit,
    benchmark_table,
    make_figures,
    province_params_from_fits,
)
from src.site_prior import from_km, to_km


@pytest.fixture
def synthetic():
    rng = np.random.default_rng(0)
    n = 40
    lat, lon = rng.uniform(36.8, 43.0, n), rng.uniform(-8.5, 2.5, n)
    prov = np.where(lon < -6.5, "Lusitania", np.where(lat < 38.3, "Baetica", "Tarraconensis"))
    places = pd.DataFrame(
        {
            "City": [f"P{i}" for i in range(n)],
            "Ptolemy_Lon": lon + 14 + rng.normal(0, 0.4, n),
            "Ptolemy_Lat": lat + 0.6 + rng.normal(0, 0.4, n),
            "Modern_Lat": lat,
            "Modern_Lon": lon,
            "province": prov,
            "place_type": rng.choice(["city", "river_mouth", "cape"], n),
            "confidence": np.where(np.arange(n) < 25, "curated", "certain"),
            "is_original98": np.arange(n) < 25,
        }
    )
    params = province_params_from_fits(affine_fit(places, by_province=True))
    copy = pd.DataFrame(
        {
            "place_id": np.repeat(np.arange(n), 2),
            "city": np.repeat(places.City, 2).to_numpy(),
            "province": np.repeat(prov, 2),
            "source": np.tile(["omega", "xi"], n),
            "ptolemy_lon": np.repeat(places.Ptolemy_Lon, 2).to_numpy() + np.tile([0, 0.5], n),
            "ptolemy_lat": np.repeat(places.Ptolemy_Lat, 2).to_numpy(),
            "p_copy_error": rng.uniform(0, 1, 2 * n),
        }
    )
    rows = []
    true = to_km(lat, lon)
    for split in ("random", "spatial"):
        for ds, model, post in (
            ("muller98", "1st Degree Polynomial", "none"),
            ("muller98", "1st Degree Polynomial", "prior"),
            ("hispania_expanded", "Hierarchical Bayes", "none"),
            ("hispania_expanded", "Hierarchical Bayes", "prior"),
            ("muller98", "Original", "none"),
            ("hispania_expanded", "1st Degree Polynomial", "prior"),
            ("hispania_expanded", "Per-province linear", "none"),
        ):
            for rep in (1, 2):
                pred = true + rng.normal(0, 50, true.shape)
                plat, plon = from_km(pred)
                d = pd.DataFrame(
                    {
                        "split": split,
                        "dataset": ds,
                        "model": model,
                        "post": post,
                        "repeat": rep,
                        "fold": np.arange(n) % 5 + 1,
                        "city": places.City,
                        "true_lat": lat,
                        "true_lon": lon,
                        "pred_lat": plat,
                        "pred_lon": plon,
                        "err_km": np.linalg.norm(pred - true, axis=1),
                    }
                )
                if model.startswith("Hier") and post == "none":
                    d["cr80_km"], d["cr90_km"] = 90.0, 110.0
                    d["sxx"], d["syy"], d["sxy"] = 2500.0, 2500.0, 0.0
                rows.append(d)
    return places, params, copy, pd.concat(rows, ignore_index=True)


def test_all_figures_render(tmp_path, synthetic):
    places, params, copy, preds = synthetic
    out = make_figures(Basemap.synthetic(), places, str(tmp_path), params, copy, preds)
    assert set(out) == {
        "study_area",
        "displacement",
        "distortion",
        "uncertainty",
        "copy_errors",
        "model_comparison",
        "error_maps",
    }
    for paths in out.values():
        for p in paths:
            assert os.path.getsize(p) > 1000
    table = benchmark_table(preds, places.City[places.is_original98])
    assert {"mae_km", "p90_km", "conformal_cov90", "cred_cov90"} <= set(table.columns)


def test_clear_figures_render(tmp_path, synthetic):
    from src.figures_clear import FIGURES, make_clear_figures, method_scores

    places, _, _, preds = synthetic
    places = places.copy()
    places.loc[0, "City"] = "CORDUBA"  # one highlighted city
    preds = preds.replace({"city": {"P0": "CORDUBA"}})
    out = make_clear_figures(Basemap.synthetic(), places, preds, str(tmp_path))
    assert set(out) == set(FIGURES)
    for paths in out.values():
        for p in paths:
            assert os.path.getsize(p) > 1000
    scores = method_scores(preds, places.City[places.is_original98])
    assert set(scores.method) == {"raw", "baseline", "province", "best"}
    assert set(scores.split) == {"random", "spatial"}


def test_missing_cache_gives_clear_error(tmp_path):
    with pytest.raises(FiguresDataMissing, match="site_prior download"):
        Basemap.from_cache(str(tmp_path))
