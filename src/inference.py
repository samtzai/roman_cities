"""
Minimal inference class for the final model (``outputs/final``), in the spirit of the COMVIS
``InferenceModel`` contract (no wheel, no release).

    from src.inference import InferenceModel
    model = InferenceModel.from_folder("outputs/final")
    out = model.predict(df)          # df with Ptolemy_Lat, Ptolemy_Lon (+ province, metadata)
    model.get_model_card(), model.get_metrics()

``predict`` returns the corrected modern latitude/longitude, the 80 / 90 % radii (km) and the
confidence level of every row; with ``apply_prior=True`` (and the geodata cache) the land /
terrain prior is applied too.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.model import model_from_dict
from src.uncertainty import CityUncertainty
from src.utils.io import read_json

REQUIRED = ["Ptolemy_Lat", "Ptolemy_Lon"]


def load_geo_cached(card: dict[str, Any], geo_cache: str | None = None):
    """Land mask and terrain from the cache folder of the card (or ``geo_cache``)."""
    from src.site_prior import load_geo

    return load_geo(geo_cache or card["prior"]["cache_dir"])


def build_prior(card: dict[str, Any], geo):
    """The fitted ``SitePrior`` described by a model card (``card["prior"]``)."""
    from scipy.stats import gaussian_kde

    from src.site_prior import SitePrior

    p = card["prior"]
    prior = SitePrior(geo, lam=p["lam"], radius_km=p["radius_km"], step_km=p["step_km"])
    prior.sigma_km = p["sigma_km"]
    prior.kde_city = gaussian_kde(np.asarray(p["city_features"], float))
    return prior


class InferenceModel:
    def __init__(self, card: dict[str, Any], metrics: dict[str, Any] | None = None) -> None:
        self.card = card
        self.model = model_from_dict(card["model"])
        self.uncertainty = CityUncertainty.from_dict(card["uncertainty"])
        self.metrics = metrics

    @classmethod
    def from_folder(cls, folder: str | Path) -> InferenceModel:
        folder = Path(folder)
        metrics = folder / "metrics.json"
        return cls(
            read_json(folder / "model.json"), read_json(metrics) if metrics.exists() else None
        )

    def predict(self, df: pd.DataFrame, apply_prior: bool = False, geo_cache: str | None = None):
        missing = [c for c in REQUIRED if c not in df]
        if missing:
            raise ValueError(f"missing columns: {missing}")
        x = df.copy()
        if "province" not in x:
            x["province"] = "Unknown"
        pred = self.model.predict(x)
        out = pd.DataFrame({"pred_lat": pred[:, 0], "pred_lon": pred[:, 1]}, index=df.index)
        if apply_prior and self.card.get("prior"):
            prior = build_prior(self.card, load_geo_cached(self.card, geo_cache))
            lat, lon = prior.apply(out.pred_lat.to_numpy(), out.pred_lon.to_numpy())
            out["pred_lat"], out["pred_lon"] = lat, lon
        unc = self.uncertainty.predict(x)
        cols = [c for c in unc.columns if c.startswith("radius_") or c == "confidence_level"]
        return pd.concat([out, unc[cols]], axis=1)

    def get_model_card(self) -> dict[str, Any]:
        return {k: self.card[k] for k in ("name", "version", "cell", "trained_on", "rule")}

    def get_model_tasks(self) -> list[str]:
        return ["ptolemy_to_modern_coordinates"]

    def get_metrics(self) -> dict[str, Any] | None:
        return self.metrics
