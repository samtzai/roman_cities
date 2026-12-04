import numpy as np
import pandas as pd
import pytest

from src.config import DATASETS, EXPERIMENT_DATASETS
from src.data_loader import DataLoader
from src.editions import align_editions, disagreement_report, fused_dataset, normalize_city_names


def _table(cities, lat, lon, modern_lat=None):
    n = len(cities)
    return pd.DataFrame(
        {
            "City": cities,
            "Ptolemy_Lat": lat,
            "Ptolemy_Lon": lon,
            "Modern_Lat": modern_lat if modern_lat is not None else np.arange(n) + 37.0,
            "Modern_Lon": np.arange(n) - 5.0,
        }
    )


@pytest.fixture
def tables():
    return {
        "a": _table(["X", "Y", "ACINIPPO"], [40.0, 41.0, 38.0], [10.0, 11.0, 6.5]),
        # same cities, other order, a trailing space, an alias and a rounding difference
        "b": _table(
            ["Y ", "ACCINIPO", "X"],
            [41.0, 38.0, 42.0],
            [11.0, 6.5, 10.0],
            modern_lat=[38.001, 39.0, 37.0],
        ),
        "c": _table(["ACINIPPO", "X", "Y"], [38.0, 40.0, 41.0], [6.5, 10.0, 11.5]),
    }


def test_normalize_city_names():
    df = normalize_city_names(pd.DataFrame({"City": ["REGINA ", " ACCINIPO", "LEGIO"]}))
    assert list(df.City) == ["REGINA", "ACINIPPO", "LEGIO"]


def test_align_editions_orders_cities_and_shares_modern_coords(tables):
    al = align_editions(("a", "b", "c"), tables=tables)
    for t in al.values():
        assert list(t.City) == ["X", "Y", "ACINIPPO"]
        np.testing.assert_allclose(t.Modern_Lat, tables["a"].Modern_Lat)
    assert al["b"].Ptolemy_Lat.tolist() == [42.0, 41.0, 38.0]


def test_align_editions_rejects_different_cities(tables):
    tables["c"].loc[0, "City"] = "OTHER"
    with pytest.raises(ValueError, match="Cities differ"):
        align_editions(("a", "b", "c"), tables=tables)


def test_fused_mean_and_disagreement_report(tables):
    fused = fused_dataset(("a", "b", "c"), tables=tables)
    assert fused.Ptolemy_Lat.tolist() == pytest.approx([40.6667, 41.0, 38.0], abs=1e-3)
    rep = disagreement_report(("a", "b", "c"), tables=tables).set_index("City")
    assert rep.loc["X", "suspect_edition"] == "b"  # 42 vs 40 / 40: copying error in b
    assert rep.loc["Y", "suspect_edition"] == "c"  # lon 11.5 vs 11 / 11
    assert "ACINIPPO" not in rep.index  # identical in all editions


def test_fused_mean98_is_registered_and_loadable():
    assert set(EXPERIMENT_DATASETS) == {"muller98", "fused_mean98"}
    df = DataLoader().load_data(DATASETS["fused_mean98"])
    assert len(df) == 98 and df.City.is_unique and not df.isna().any().any()
    assert "REGINA" in set(df.City) and "ACINIPPO" in set(df.City)
