"""
Ensemble models for coordinate prediction.
Stacking multiple base models for improved accuracy and robustness.
"""

import numpy as np
from sklearn.linear_model import Ridge


def _predict_wrapper(model, X):
    """
    Predict using any type of model wrapper.

    Args:
        model: Model wrapper (tuple, NN wrapper, GPR wrapper, etc.).
        X: Input features.

    Returns:
        Tuple of (lat_pred, lon_pred).
    """
    if isinstance(model, tuple) and len(model) >= 2:
        lat_model, lon_model = model[0], model[1]
        lat_pred = lat_model.predict(X) if hasattr(lat_model, "predict") else X[:, 0]
        lon_pred = lon_model.predict(X) if hasattr(lon_model, "predict") else X[:, 1]
        return lat_pred, lon_pred
    elif hasattr(model, "predict"):
        return model.predict(X)
    else:
        return X[:, 0], X[:, 1]


class StackedEnsemble:
    """
    Stacked ensemble that combines predictions from multiple base models.
    """

    def __init__(self, base_models, meta_model="ridge", random_state=42):
        self.base_models = base_models
        self.random_state = random_state
        self.meta_lat = Ridge(alpha=1.0)
        self.meta_lon = Ridge(alpha=1.0)
        self._is_fitted = False

    def fit_meta(self, X, y_lat, y_lon):
        """Fit meta-model using base predictions."""
        base_pred_lat = []
        base_pred_lon = []

        for name, model in self.base_models.items():
            lat_p, lon_p = _predict_wrapper(model, X)
            base_pred_lat.append(lat_p)
            base_pred_lon.append(lon_p)

        meta_X = np.column_stack(base_pred_lat + base_pred_lon)

        self.meta_lat.fit(meta_X, y_lat)
        self.meta_lon.fit(meta_X, y_lon)
        self._is_fitted = True

        return self

    def predict(self, X):
        """Predict using ensemble."""
        if not self._is_fitted:
            raise ValueError("Meta-model not fitted. Call fit_meta() first.")

        base_pred_lat = []
        base_pred_lon = []

        for name, model in self.base_models.items():
            lat_p, lon_p = _predict_wrapper(model, X)
            base_pred_lat.append(lat_p)
            base_pred_lon.append(lon_p)

        meta_X = np.column_stack(base_pred_lat + base_pred_lon)

        return self.meta_lat.predict(meta_X), self.meta_lon.predict(meta_X)

    def get_weights(self):
        """Return meta-model weights for interpretation."""
        if not self._is_fitted:
            return None

        names = list(self.base_models.keys())
        n_models = len(names)

        lat_weights = dict(zip(names, self.meta_lat.coef_[:n_models]))
        lon_weights = dict(zip(names, self.meta_lon.coef_[n_models:]))

        return {
            "lat_weights": lat_weights,
            "lon_weights": lon_weights,
            "lat_intercept": float(self.meta_lat.intercept_),
            "lon_intercept": float(self.meta_lon.intercept_),
        }
