"""Tests for the expanded Hispania dataset (src/places.py) and the eval-on-originals mode."""

import numpy as np
import pandas as pd
import pytest

from src.places import EXPANDED_HISPANIA, load_expanded, read_expanded
from src.prepare_data import build_places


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


def test_shipped_file_and_prepared_table():
    full = read_expanded(EXPANDED_HISPANIA)
    assert full.catalogue_id.is_unique
    assert set(full.confidence) <= {"curated", "certain", "probable", "uncertain"}
    places = build_places(EXPANDED_HISPANIA)
    assert len(places) == 241 and places.is_original98.sum() == 98
    assert places.City.is_unique
    cols = ["Ptolemy_Lon", "Ptolemy_Lat", "Modern_Lon", "Modern_Lat"]
    assert places[cols].notna().all().all()
