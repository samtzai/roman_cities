"""
Gaussian Process Regression models for coordinate prediction with uncertainty quantification.
"""

import json
import warnings

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF, WhiteKernel
from sklearn.preprocessing import StandardScaler


def build_kernel(kernel_type="rbf_matern", length_scale_bounds=(1e-2, 1e3), noise_level_bounds=(1e-5, 1e2)):
    """
    Build a composite kernel for Gaussian Process Regression.

    Args:
        kernel_type: Type of kernel ('rbf', 'matern', 'rbf_matern', 'rbf_matern_periodic').
        length_scale_bounds: Bounds for length scale hyperparameter.
        noise_level_bounds: Bounds for noise level hyperparameter.

    Returns:
        Composite kernel object.
    """
    if kernel_type == "rbf":
        kernel = ConstantKernel(1.0) * RBF(length_scale=1.0, length_scale_bounds=length_scale_bounds)

    elif kernel_type == "matern":
        kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, length_scale_bounds=length_scale_bounds, nu=1.5)

    elif kernel_type == "rbf_matern":
        rbf = ConstantKernel(0.5) * RBF(length_scale=1.0, length_scale_bounds=length_scale_bounds)
        matern = ConstantKernel(0.5) * Matern(length_scale=1.0, length_scale_bounds=length_scale_bounds, nu=2.5)
        kernel = rbf + matern

    elif kernel_type == "rbf_matern_periodic":
        rbf = ConstantKernel(0.5) * RBF(length_scale=1.0, length_scale_bounds=length_scale_bounds)
        matern = ConstantKernel(0.5) * Matern(length_scale=1.0, length_scale_bounds=length_scale_bounds, nu=2.5)
        kernel = rbf + matern

    else:
        kernel = ConstantKernel(1.0) * RBF(length_scale=1.0, length_scale_bounds=length_scale_bounds)

    kernel += WhiteKernel(noise_level=0.1, noise_level_bounds=noise_level_bounds)

    return kernel


def fit_gpr_model(df, ptolemy_lat_col, ptolemy_lon_col, modern_lat_col, modern_lon_col,
                  kernel_type="rbf_matern", n_restarts_optimizer=10, random_state=42,
                  feature_cols=None, output_path=None):
    """
    Fit Gaussian Process Regression models for latitude and longitude.

    Args:
        df: DataFrame with data.
        ptolemy_lat_col: Ptolemaic latitude column.
        ptolemy_lon_col: Ptolemy longitude column.
        modern_lat_col: Modern latitude column.
        modern_lon_col: Modern longitude column.
        kernel_type: Kernel type for GPR.
        n_restarts_optimizer: Number of optimizer restarts.
        random_state: Random seed.
        feature_cols: List of feature columns to use. If None, uses only Ptolemaic coords.
        output_path: Path to save model info.

    Returns:
        Tuple of (gpr_lat_wrapper, gpr_lon_wrapper, scalers).
    """
    if feature_cols is not None:
        X = df[feature_cols].values
    else:
        X = df[[ptolemy_lat_col, ptolemy_lon_col]].values

    y_lat = df[modern_lat_col].values
    y_lon = df[modern_lon_col].values

    scaler_X = StandardScaler()
    scaler_lat = StandardScaler()
    scaler_lon = StandardScaler()

    X_scaled = scaler_X.fit_transform(X)
    y_lat_scaled = scaler_lat.fit_transform(y_lat.reshape(-1, 1)).ravel()
    y_lon_scaled = scaler_lon.fit_transform(y_lon.reshape(-1, 1)).ravel()

    kernel = build_kernel(kernel_type=kernel_type)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        gpr_lat = GaussianProcessRegressor(
            kernel=kernel,
            n_restarts_optimizer=n_restarts_optimizer,
            random_state=random_state,
            normalize_y=True,
        )
        gpr_lon = GaussianProcessRegressor(
            kernel=kernel,
            n_restarts_optimizer=n_restarts_optimizer,
            random_state=random_state,
            normalize_y=True,
        )

        gpr_lat.fit(X_scaled, y_lat_scaled)
        gpr_lon.fit(X_scaled, y_lon_scaled)

    return GPRWrapper(gpr_lat, gpr_lon, scaler_X, scaler_lat, scaler_lon, feature_cols)


class GPRWrapper:
    """
    Wrapper for dual GPR models providing sklearn-compatible interface and uncertainty.
    """

    def __init__(self, gpr_lat, gpr_lon, scaler_X, scaler_lat, scaler_lon, feature_cols=None):
        self.gpr_lat = gpr_lat
        self.gpr_lon = gpr_lon
        self.scaler_X = scaler_X
        self.scaler_lat = scaler_lat
        self.scaler_lon = scaler_lon
        self.feature_cols = feature_cols

    def predict(self, X):
        """
        Predict coordinates with uncertainty.

        Args:
            X: Input features (n, d).

        Returns:
            Tuple of (pred_lat, pred_lon).
        """
        if self.feature_cols is not None:
            X = X[:, :len(self.feature_cols)]

        X_scaled = self.scaler_X.transform(X)

        lat_scaled, lat_std_scaled = self.gpr_lat.predict(X_scaled, return_std=True)
        lon_scaled, lon_std_scaled = self.gpr_lon.predict(X_scaled, return_std=True)

        lat_pred = self.scaler_lat.inverse_transform(lat_scaled.reshape(-1, 1)).ravel()
        lon_pred = self.scaler_lon.inverse_transform(lon_scaled.reshape(-1, 1)).ravel()

        lat_std = lat_std_scaled * self.scaler_lat.scale_[0]
        lon_std = lon_std_scaled * self.scaler_lon.scale_[0]

        self._last_std = (lat_std, lon_std)

        return lat_pred, lon_pred

    def predict_with_uncertainty(self, X):
        """
        Predict coordinates with full uncertainty estimates.

        Args:
            X: Input features (n, d).

        Returns:
            Dict with pred_lat, pred_lon, std_lat, std_lon.
        """
        lat_pred, lon_pred = self.predict(X)
        lat_std, lon_std = self._last_std

        lat_lower = lat_pred - 1.96 * lat_std
        lat_upper = lat_pred + 1.96 * lat_std
        lon_lower = lon_pred - 1.96 * lon_std
        lon_upper = lon_pred + 1.96 * lon_std

        return {
            "pred_lat": lat_pred,
            "pred_lon": lon_pred,
            "std_lat": lat_std,
            "std_lon": lon_std,
            "lat_95ci_lower": lat_lower,
            "lat_95ci_upper": lat_upper,
            "lon_95ci_lower": lon_lower,
            "lon_95ci_upper": lon_upper,
        }

    def get_kernel_info(self):
        """
        Return kernel hyperparameter information.

        Returns:
            Dict with kernel parameters for lat and lon models.
        """
        return {
            "lat_kernel": str(self.gpr_lat.kernel_),
            "lon_kernel": str(self.gpr_lon.kernel_),
            "lat_log_marginal_likelihood": float(self.gpr_lat.log_marginal_likelihood()),
            "lon_log_marginal_likelihood": float(self.gpr_lon.log_marginal_likelihood()),
        }
