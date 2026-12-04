"""fit_final + InferenceModel round trip on synthetic data."""

import json

import numpy as np

from src.fit_final import fit_final
from src.inference import InferenceModel
from src.model import LinearMap
from tests.helpers import synthetic_places

PARAMS = {
    "random_seed": 42,
    "cv": {"inner_folds": 5},
    "data_variants": {"d1_241": {"subset": "all"}},
    "models": {"linear": {"kind": "linear"}},
    "uncertainty": {"levels": [0.8, 0.9]},
}
BEST = {"data": "d1_241", "model": "linear", "post": "none"}


def test_fit_final_and_inference(tmp_path):
    df = synthetic_places(80, noise_deg=0.1)
    loo = [LinearMap().fit(df.drop(index=i)).to_dict() for i in df.index]
    card = fit_final(df, BEST, PARAMS, loo)
    assert card["jackknife_maps"] == len(df)
    np.testing.assert_allclose(
        card["model"]["coef"], np.mean([m["coef"] for m in loo], axis=0), atol=1e-12
    )
    (tmp_path / "model.json").write_text(json.dumps(card))
    model = InferenceModel.from_folder(tmp_path)
    out = model.predict(df[["Ptolemy_Lat", "Ptolemy_Lon", "province"]])
    assert list(out.columns[:2]) == ["pred_lat", "pred_lon"]
    assert {"radius_80", "radius_90", "confidence_level"} <= set(out.columns)
    assert (out.radius_90 >= out.radius_80).all()
    raw = np.abs(df.Ptolemy_Lat - df.Modern_Lat).mean()
    assert np.abs(out.pred_lat - df.Modern_Lat).mean() < raw
    assert model.get_model_card()["cell"] == BEST
    assert model.get_metrics() is None


def test_fit_final_without_replicates_fits_all_places():
    df = synthetic_places(60, noise_deg=0.1)
    card = fit_final(df, BEST, PARAMS)
    np.testing.assert_allclose(card["model"]["coef"], LinearMap().fit(df).coef_)
