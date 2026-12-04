"""One experiment cell end to end on synthetic places (no prior, no files)."""

import numpy as np

from src.run_cv import run_cell, summarise
from src.splits import make_splits
from tests.helpers import cell, synthetic_places


def _folds(df, split="loo"):
    return list(make_splits(df, 5, 2, split, 42, 10))


def test_held_out_labels_never_influence_their_prediction():
    df = synthetic_places(60, noise_deg=0.2)
    folds = _folds(df)
    base, _ = run_cell(cell(df), folds)
    # corrupt the label of the place held out in the first fold only
    _, _, _, test = folds[0]
    bad = df.copy()
    bad.loc[test, "Modern_Lat"] += 5.0
    moved, _ = run_cell(cell(bad), folds[:1])
    a = base[base.fold == 1].reset_index(drop=True)
    b = moved.reset_index(drop=True)
    np.testing.assert_allclose(a.pred_lat, b.pred_lat)
    np.testing.assert_allclose(a.radius_90, b.radius_90)


def test_original_subset_trains_on_the_98_only_and_scores_everybody():
    df = synthetic_places(60, noise_deg=0.2)
    preds, maps = run_cell(cell(df, "original"), _folds(df))
    assert preds.n_train.max() <= df.is_original98.sum()
    assert preds.groupby("repeat").City.nunique().eq(len(df)).all()
    # only folds that hold out one of the originals are jackknife replicates
    assert sum(m["in_pool"] for m in maps) == df.is_original98.sum()


def test_loo_returns_one_fitted_map_per_fold():
    df = synthetic_places(45, noise_deg=0.2)
    _, maps = run_cell(cell(df, model="linear"), _folds(df))
    assert len(maps) == len(df) and all(m["model"]["kind"] == "linear" for m in maps)


def test_metrics_include_r2_and_coverage():
    df = synthetic_places(90, noise_deg=0.3)
    preds, _ = run_cell(cell(df), _folds(df, "spatial"))
    m = summarise(preds)["none"]
    assert set(m) == {"E98", "Enew", "Eall"}
    for key in ("r2_lat", "r2_lon", "r2_km", "coverage_80", "coverage_90", "mae_km_sd"):
        assert key in m["E98"]
    assert 0.6 < m["Eall"]["coverage_90"] <= 1.0
    assert set(preds.confidence_level) <= {"alta", "media", "baja"}


def test_raw_cell_returns_ptolemys_coordinates():
    df = synthetic_places(30)
    raw = cell(df)
    raw.model_spec = None
    preds, maps = run_cell(raw, _folds(df))
    assert maps == []
    assert (preds.pred_lat == preds.City.map(df.set_index("City").Ptolemy_Lat)).all()
