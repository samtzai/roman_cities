"""Tests for the expanded Hispania dataset (src/places.py) and the eval-on-originals mode."""

import numpy as np
import pandas as pd
import pytest

from src.config import DATASETS, EXPANDED_HISPANIA, EXPANDED_VARIANTS, DataConfig
from src.data_loader import DataLoader
from src.experiments import run_experiment
from src.places import load_expanded, read_expanded


@pytest.fixture
def expanded_file(tmp_path):
    """Synthetic expanded file: 30 originals + 30 new rows of mixed confidence."""
    rng = np.random.default_rng(1)
    n = 60
    lat, lon = rng.uniform(36, 43.5, n), rng.uniform(-9, 3, n)
    orig = np.arange(n) < 30
    df = pd.DataFrame(
        {
            "City": [f"p{i}" for i in range(n)],
            "Ptolemy_Lon": lon + 11.5 + rng.normal(0, 0.05, n),
            "Ptolemy_Lat": lat + 0.5 + rng.normal(0, 0.05, n),
            "Modern_Lon": lon,
            "Modern_Lat": lat,
            "is_original98": orig,
            "confidence": np.where(
                orig, "curated", np.resize(["certain", "probable", "uncertain"], n)
            ),
            "is_island": np.arange(n) == 59,
            "duplicate_of": np.where(np.arange(n) == 58, "p0", ""),
            "Ptolemy_Lon_Xi": lon + 12.0,
            "Ptolemy_Lat_Xi": np.where(np.arange(n) == 31, np.nan, lat + 0.5),
            "Ptolemy_Lon_Omega": lon + 11.0,
            "Ptolemy_Lat_Omega": lat + 0.4,
        }
    )
    path = tmp_path / "expanded.xlsx"
    df.to_excel(path, index=False)
    return str(path)


def test_variants_filter_islands_duplicates_and_confidence(expanded_file):
    full = load_expanded("hispania_expanded", expanded_file)
    assert len(full) == 58 and full.is_original98.sum() == 30
    certain = load_expanded("hispania_expanded_certain", expanded_file)
    assert set(certain.confidence) == {"curated", "certain"}
    assert certain.is_original98.sum() == 30
    with pytest.raises(ValueError):
        load_expanded("nope", expanded_file)


def test_xi_variant_uses_xi_with_omega_fallback(expanded_file):
    xi = load_expanded("hispania_expanded_xi", expanded_file).set_index("City")
    rest = xi.drop(index="p31")
    assert np.allclose(rest.Ptolemy_Lon, rest.Ptolemy_Lon_Xi)
    assert xi.loc["p31", "Ptolemy_Lon"] == pytest.approx(xi.loc["p31", "Ptolemy_Lon_Omega"])
    assert xi.loc["p31", "Ptolemy_Lat"] == pytest.approx(xi.loc["p31", "Ptolemy_Lat_Omega"])


def test_eval_original98_scores_only_originals(expanded_file, monkeypatch):
    import src.places as places

    monkeypatch.setattr(places, "EXPANDED_HISPANIA", expanded_file)
    monkeypatch.setattr(
        places, "load_expanded", lambda v, path=expanded_file: load_expanded(v, path)
    )
    out = run_experiment(
        datasets={"exp": "virtual:hispania_expanded"},
        models=["polynomial1"],
        n_folds=5,
        output_dir=None,
        verbose=False,
        eval_original98=True,
    )
    preds = out["predictions"]
    cities = preds[preds.model == "1st Degree Polynomial"].city
    assert len(cities) == 30 and set(cities) == {f"p{i}" for i in range(30)}


def test_registered_variants_and_shipped_file():
    for v in EXPANDED_VARIANTS:
        assert DATASETS[v] == f"virtual:{v}"
    full = read_expanded(EXPANDED_HISPANIA)
    assert full.catalogue_id.is_unique
    assert set(full.confidence) <= {"curated", "certain", "probable", "uncertain"}
    # the 98 originals are kept unchanged (same values as the Müller file)
    loader = DataLoader(DataConfig())
    muller = loader.load_data(DATASETS["muller98"]).set_index("City").sort_index()
    orig = full[full.is_original98].set_index("City").sort_index()
    assert list(orig.index) == list(muller.index)
    cols = ["Ptolemy_Lon", "Ptolemy_Lat", "Modern_Lon", "Modern_Lat"]
    assert np.allclose(orig[cols].values, muller[cols].values)
    data = loader.load_data(DATASETS["hispania_expanded"])
    assert data[cols].notna().all().all()
