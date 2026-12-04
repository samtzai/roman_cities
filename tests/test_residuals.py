"""Residual analysis: spatially structured residuals are detected, white noise is not."""

import numpy as np
import pandas as pd

from src.figures.basemap import STYLE, Basemap
from src.figures.residuals import fig_residuals
from src.residuals import analyse, variogram
from src.utils.io import write_json
from tests.helpers import run_all, synthetic_places
from tests.test_aggregate import PARAMS

RES = {
    "eval_set": "E98",
    "bins_km": [0, 100, 200, 400],
    "n_perm": 199,
    "idw": {"radius_km": [150], "k": 8, "power": 2},
}


def test_moran_detects_smooth_field_and_not_noise():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 800, (200, 2))
    smooth = np.column_stack([np.sin(xy[:, 0] / 150), np.cos(xy[:, 1] / 150)]) * 50
    noise = rng.normal(0, 50, (200, 2))
    v_s = variogram(xy, smooth, RES["bins_km"], 199, 0)
    v_n = variogram(xy, noise, RES["bins_km"], 199, 0)
    assert v_s.moran_i.iloc[0] > 0.3 and v_s.p_value.iloc[0] < 0.01
    assert v_n.p_value.iloc[0] > 0.01
    assert v_s.gamma_km2.iloc[0] < v_s.sill_km2.iloc[0]


def test_analyse_and_figure(tmp_path):
    import matplotlib.pyplot as plt

    df = synthetic_places(90, noise_deg=0.2)
    preds, _ = run_all(df, splits=("loo",))
    for (split, data, model), g in preds.groupby(["split", "data", "model"]):
        (tmp_path / "cv" / split / data / model).mkdir(parents=True, exist_ok=True)
        g.to_csv(tmp_path / "cv" / split / data / model / "predictions.csv", index=False)
    params = {
        **PARAMS,
        "residuals": RES,
        "models": {"linear": {"kind": "linear"}},
        "data_variants": {"d0_98": {"subset": "original"}, "d1_241": {"subset": "all"}},
    }
    best = {"baseline": PARAMS["stats"]["baseline"], "recommended": PARAMS["recommended"]}
    metrics, vario, per_place, idw = analyse(df, tmp_path / "cv", best, params)
    for m in metrics.values():
        assert m["shift_only_mae_km"] > m["map_mae_km"] > 0
        assert 0 <= m["moran_first_bin_p"] <= 1
    assert set(idw["query"]) == {"predicted", "true_site"}
    assert len(per_place) == 2 * len(df)
    write_json(metrics, tmp_path / "m.json")
    plt.rcParams.update(STYLE)
    rec = pd.read_csv(tmp_path / "cv" / "loo" / "d1_241" / "linear" / "predictions.csv")
    p = fig_residuals(Basemap.synthetic(), vario, metrics, rec[rec.post == "none"], 150, tmp_path)
    assert p
