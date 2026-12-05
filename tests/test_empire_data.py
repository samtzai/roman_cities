import pandas as pd
import pytest

from src.empire.prepare import REQUIRED, region_table, select_places
from src.empire.splits import build_splits
from src.splits import load_folds
from src.utils.io import write_json
from tests.helpers_empire import synthetic_empire

VIABILITY = {"empire_status": ["inside", "partial"], "min_region_places": 40}


def test_select_places_filters_status_and_small_regions():
    df = synthetic_empire(n=150)
    df.loc[df.province == "C", "empire_status"] = "outside"
    df = pd.concat(
        [
            df,
            df.iloc[:5].assign(
                region_id="R3", region="Region R3", province="D", empire_status="inside"
            ),
        ]
    )
    places, excluded = select_places(df, VIABILITY)
    assert set(places.region_id) == {"R1"}
    reasons = dict(zip(excluded.province, excluded.reason, strict=True))
    assert "outside" in reasons["C"] and "fewer than 40" in reasons["D"]
    assert excluded.n_identified.sum() == len(df) - len(places)


def test_select_places_requires_columns():
    with pytest.raises(ValueError, match="lacks columns"):
        select_places(synthetic_empire().drop(columns=["site_id"]), VIABILITY)
    assert "site_id" in REQUIRED


def test_region_table_columns():
    t = region_table(synthetic_empire()).set_index("region_id")
    assert {"lat0", "lon0", "lon_min", "lat_max", "n_places", "pct_confident"} <= set(t.columns)
    assert t.loc["R1", "lon_min"] < -4 and t.loc["R2", "n_places"] == 60


def test_splits_hold_out_whole_sites(tmp_path):
    df = synthetic_empire(n=30)
    df.loc[[3, 4, 5], "site_id"] = 99  # one site listed three times
    splits = build_splits(df)
    assert len(splits["loo"]) == 28 and splits["n"] == 30
    write_json(splits, tmp_path / "s.json")
    folds = load_folds(tmp_path / "s.json")
    sizes = sorted(len(te) for *_, te in folds)
    assert sizes[-1] == 3 and sum(sizes) == 30
    for _, _, tr, te in folds:
        assert not set(tr) & set(te)
