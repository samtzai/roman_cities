"""Fast tests for the experiment runner and the fold utilities (no plotting, no network)."""

import numpy as np
import pandas as pd
import pytest

from src.config import DataConfig
from src.data_loader import DataLoader
from src.experiments import ORIGINAL, haversine_km, make_splits, run_experiment
from src.model_factory import ModelFactory

MODERN = ["Modern_Lat", "Modern_Lon"]


@pytest.fixture
def cities() -> pd.DataFrame:
    """Synthetic cities: Ptolemy = modern + constant offset + small noise."""
    rng = np.random.default_rng(0)
    n = 40
    lat, lon = rng.uniform(36, 43.5, n), rng.uniform(-9, 3, n)
    return pd.DataFrame(
        {
            "City": [f"city_{i}" for i in range(n)],
            "Ptolemy_Lat": lat + 0.5 + rng.normal(0, 0.05, n),
            "Ptolemy_Lon": lon + 11.5 + rng.normal(0, 0.05, n),
            "Modern_Lat": lat,
            "Modern_Lon": lon,
        }
    )


def test_haversine_one_degree_of_latitude():
    assert haversine_km(40.0, 0.0, 41.0, 0.0) == pytest.approx(111.2, abs=0.1)
    assert haversine_km(40.0, -3.0, 40.0, -3.0) == 0.0


@pytest.mark.parametrize("split", ["random", "spatial"])
def test_every_city_is_tested_once_per_repeat(cities, split):
    seen = {}
    for repeat, _, train_idx, test_idx in make_splits(cities, MODERN, 5, 2, split):
        assert not set(train_idx) & set(test_idx)
        seen.setdefault(repeat, []).extend(test_idx)
    assert set(seen) == {1, 2}
    for tested in seen.values():
        assert sorted(tested) == list(range(len(cities)))


def test_unknown_split_strategy_raises(cities):
    with pytest.raises(ValueError):
        list(make_splits(cities, MODERN, split="nope"))


def test_dataloader_folds_partition_the_data(cities):
    loader = DataLoader(DataConfig(), n_folds=5, random_state=1)
    df = loader.add_fold_column(cities)
    assert sorted(df["Fold"].unique()) == [1, 2, 3, 4, 5]
    for fold in range(1, 6):
        train, test = loader.get_fold_split(df, fold)
        assert len(train) + len(test) == len(df)
        assert set(test["Fold"]) == {fold}


def test_unpack_result_handles_all_return_shapes():
    from src.config import ConfidentLearningConfig

    plain = ModelFactory(confident_learning_config=ConfidentLearningConfig(enabled=False))
    assert plain.unpack_result(("lat", "lon")) == (("lat", "lon"), None)
    cl = ModelFactory(confident_learning_config=ConfidentLearningConfig(enabled=True))
    assert cl.unpack_result(("lat", "lon", {"k": 1})) == (("lat", "lon"), {"k": 1})
    assert cl.unpack_result(("wrapper", {"k": 1})) == ("wrapper", {"k": 1})


def test_run_experiment_smoke(cities, tmp_path):
    path = tmp_path / "toy.xlsx"
    cities.to_excel(path, index=False)
    out = tmp_path / "out"

    res = run_experiment(
        {"toy": str(path)},
        models=["polynomial1", "polynomial2"],
        n_folds=4,
        n_repeats=2,
        output_dir=str(out),
        verbose=False,
    )

    for name in ("results_folds.csv", "summary.csv", "predictions.csv"):
        assert (out / name).exists()
    summary = res["summary"].set_index("model")
    assert set(summary.index) == {ORIGINAL, "1st Degree Polynomial", "2nd Degree Polynomial"}
    assert summary.loc["1st Degree Polynomial", "mae_km"] < 0.1 * summary.loc[ORIGINAL, "mae_km"]
    # 3 models x 2 repeats x 4 folds, and every city predicted once per model and repeat
    assert len(res["folds"]) == 3 * 2 * 4
    assert len(res["predictions"]) == 3 * 2 * len(cities)


def test_run_experiment_with_post_processing(geo, tmp_path):
    rng = np.random.default_rng(3)
    n = 40
    lat, lon = rng.uniform(38.3, 41.7, n), rng.uniform(-5.7, -2.3, n)
    df = pd.DataFrame(
        {
            "City": [f"c{i}" for i in range(n)],
            "Ptolemy_Lat": lat + 0.5 + rng.normal(0, 0.2, n),
            "Ptolemy_Lon": lon + 11.5 + rng.normal(0, 0.2, n),
            "Modern_Lat": lat,
            "Modern_Lon": lon,
        }
    )
    path = tmp_path / "toy.xlsx"
    df.to_excel(path, index=False)
    res = run_experiment(
        {"toy": str(path)},
        models=["polynomial1"],
        n_folds=4,
        n_repeats=1,
        post=["coast", "prior"],
        geo=geo,
        output_dir=None,
        verbose=False,
    )
    s = res["summary"].set_index(["model", "post"])
    assert {("1st Degree Polynomial", p) for p in ("none", "coast", "prior")} <= set(s.index)
    assert (ORIGINAL, "prior") not in s.index  # raw coordinates are never post-processed
    for col in ("p90_km", "r80_km", "cov80", "r90_km", "cov90", "wilcoxon_p"):
        assert col in s.columns
    assert np.isnan(s.loc[("1st Degree Polynomial", "none"), "wilcoxon_p"])
    assert 0 <= s.loc[("1st Degree Polynomial", "prior"), "wilcoxon_p"] <= 1
