"""
Ptolemaic cartographic correction models.
Explicitly models known systematic errors in Ptolemy's Geographia.
"""

import numpy as np
from sklearn.base import BaseEstimator


class PtolemaicAffineCorrection(BaseEstimator):
    """
    Affine correction model for Ptolemaic coordinates.

    Models the transformation as:
        modern_lat = a * ptolemy_lat + b * ptolemy_lon + c
        modern_lon = d * ptolemy_lat + e * ptolemy_lon + f

    This captures:
    - Prime meridian offset (intercept terms)
    - Longitude stretch/compression (slope on ptolemy_lon)
    - Latitude scale error (slope on ptolemy_lat)
    - Rotation/shear between coordinate systems (cross terms)
    """

    def __init__(self):
        self.lat_coeffs = None
        self.lon_coeffs = None

    def fit(self, X, y_lat, y_lon):
        """
        Fit affine transformation using least squares.

        Args:
            X: Array of shape (n, 2) with [ptolemy_lat, ptolemy_lon].
            y_lat: Modern latitude values.
            y_lon: Modern longitude values.
        """
        n = X.shape[0]
        X_aug = np.column_stack([X, np.ones(n)])

        self.lat_coeffs = np.linalg.lstsq(X_aug, y_lat, rcond=None)[0]
        self.lon_coeffs = np.linalg.lstsq(X_aug, y_lon, rcond=None)[0]

        return self

    def predict(self, X):
        """
        Predict modern coordinates.

        Args:
            X: Array of shape (n, 2) with [ptolemy_lat, ptolemy_lon].

        Returns:
            Tuple of (predicted_lat, predicted_lon).
        """
        n = X.shape[0]
        X_aug = np.column_stack([X, np.ones(n)])

        pred_lat = X_aug @ self.lat_coeffs
        pred_lon = X_aug @ self.lon_coeffs

        return pred_lat, pred_lon

    def get_correction_parameters(self):
        """
        Return the fitted transformation parameters for interpretation.

        Returns:
            Dictionary with lat_params and lon_params.
        """
        if self.lat_coeffs is None:
            return None

        return {
            "lat_params": {
                "scale_lat": float(self.lat_coeffs[0]),
                "cross_lon": float(self.lat_coeffs[1]),
                "offset": float(self.lat_coeffs[2]),
            },
            "lon_params": {
                "cross_lat": float(self.lon_coeffs[0]),
                "scale_lon": float(self.lon_coeffs[1]),
                "offset": float(self.lon_coeffs[2]),
            },
            "estimated_meridian_offset_deg": float(-self.lon_coeffs[2]),
            "estimated_longitude_stretch": float(1.0 / self.lon_coeffs[1]) if abs(self.lon_coeffs[1]) > 1e-10 else None,
        }


class PtolemaicSimilarityCorrection(BaseEstimator):
    """
    Similarity transformation (rotation + uniform scale + translation).
    More constrained than affine; preserves angles and shapes.

    Models:
        modern = s * R(theta) * ptolemy + t
    """

    def __init__(self):
        self.scale = None
        self.rotation = None
        self.translation = None

    def fit(self, X, y_lat, y_lon):
        """
        Fit using Procrustes analysis.
        """
        y = np.column_stack([y_lat, y_lon])

        X_mean = X.mean(axis=0)
        y_mean = y.mean(axis=0)

        X_centered = X - X_mean
        y_centered = y - y_mean

        H = X_centered.T @ y_centered
        U, _, Vt = np.linalg.svd(H)

        R = U @ Vt
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = U @ Vt

        self.rotation = R
        self.scale = np.trace(R.T @ H) / np.sum(X_centered ** 2)
        self.translation = y_mean - self.scale * (R @ X_mean)

        return self

    def predict(self, X):
        """
        Predict modern coordinates.
        """
        transformed = (self.scale * (X @ self.rotation.T)) + self.translation
        return transformed[:, 0], transformed[:, 1]

    def get_correction_parameters(self):
        """
        Return transformation parameters.
        """
        if self.scale is None:
            return None

        angle_deg = np.degrees(np.arctan2(self.rotation[1, 0], self.rotation[0, 0]))

        return {
            "scale": float(self.scale),
            "rotation_degrees": float(angle_deg),
            "translation_lat": float(self.translation[0]),
            "translation_lon": float(self.translation[1]),
        }
