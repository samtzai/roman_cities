"""One experiment cell end to end on synthetic places (no prior, no files)."""

import numpy as np

from src.run_cv import Cell, run_cell, select_inputs, summarise
from src.splits import make_splits
from tests.helpers import synthetic_places

UNC = {"levels": [0.8, 0.9]}


def _cell(df, subset="all", cleaning=None):
    return Cell(
        places=df,
        subset=subset,
        model_spec={"kind": "province_linear", "alpha": 20.0},
        cleaning_spec=cleaning or {"method": "robust_z", "tau": 3.0},
        uncertainty=UNC,
        inner_folds=5,
        seed=42,
        posts=("none",),
    )


def _folds(df):
    return list(make_splits(df, 5, 2, "random", 42))


def test_held_out_labels_never_influence_their_prediction():
    df = synthetic_places(150, noise_deg=0.2)
    folds = _folds(df)
    base, _ = run_cell(_cell(df), folds)
    # corrupt the labels of the places held out in the first fold only
    _, _, _, test = folds[0]
    bad = df.copy()
    bad.loc[test, "Modern_Lat"] += 5.0
    moved, _ = run_cell(_cell(bad), folds[:1])
    a = base[(base.repeat == 1) & (base.fold == 1)].reset_index(drop=True)
    b = moved.reset_index(drop=True)
    np.testing.assert_allclose(a.pred_lat, b.pred_lat)
    np.testing.assert_allclose(a.radius_90, b.radius_90)


def test_original_subset_trains_on_the_98_only_and_scores_everybody():
    df = synthetic_places(150, noise_deg=0.2)
    preds, _ = run_cell(_cell(df, "original", {"method": "none"}), _folds(df))
    assert preds.n_train.max() <= df.is_original98.sum()
    assert preds.groupby("repeat").City.nunique().eq(len(df)).all()


def test_metrics_include_r2_and_coverage():
    df = synthetic_places(150, noise_deg=0.3)
    preds, log = run_cell(_cell(df), _folds(df))
    m = summarise(preds)["none"]
    assert set(m) == {"E98", "Enew", "Eall"}
    for key in ("r2_lat", "r2_lon", "r2_km", "coverage_80", "coverage_90", "mae_km_sd"):
        assert key in m["E98"]
    assert 0.6 < m["Eall"]["coverage_90"] <= 1.0
    assert set(preds.confidence_level) <= {"alta", "media", "baja"}


def test_xi_inputs_and_raw_cell():
    df = synthetic_places(60)
    df["Ptolemy_Lat_Xi"] = df.Ptolemy_Lat + 1
    assert (select_inputs(df, "xi").Ptolemy_Lat == df.Ptolemy_Lat_Xi).all()
    raw = Cell(df, "all", None, {}, {}, 0, 42, ("none",))
    preds, _ = run_cell(raw, _folds(df))
    assert (preds.pred_lat == preds.City.map(df.set_index("City").Ptolemy_Lat)).all()
