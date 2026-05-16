"""
Model factory for creating and managing regression models.
"""

import os
from typing import Any, Dict, Tuple

import numpy as np

from .config import ConfidentLearningConfig, DataConfig, FeatureConfig, ModelConfig
from .models import (
    fit_ensemble_stack,
    fit_gaussian_process,
    fit_neural_network_model,
    fit_polynomial_model,
    fit_ptolemaic_affine,
    fit_random_forest_model,
    fit_spline_model,
    fit_xgboost_model,
)


class ModelFactory:
    """Factory class for creating and managing regression models."""

    def __init__(self, data_config=None, confident_learning_config=None, feature_config=None):
        self.data_config = data_config or DataConfig()
        self.confident_learning_config = confident_learning_config or ConfidentLearningConfig()
        self.feature_config = feature_config or FeatureConfig()

    def _cl_params(self):
        """Prepare confident learning parameters."""
        return {
            "use_confident_learning": self.confident_learning_config.enabled,
            "outlier_method": self.confident_learning_config.outlier_method,
            "city_col": self.data_config.city_col,
            "iqr_factor": self.confident_learning_config.iqr_factor,
            "zscore_threshold": self.confident_learning_config.zscore_threshold,
            "percentile_threshold": self.confident_learning_config.percentile_threshold,
            "cv_folds": self.confident_learning_config.cv_folds,
        }

    def create_model(self, model_config, df, output_path=None, feature_cols=None):
        """
        Create and fit a model based on configuration.

        Args:
            model_config: ModelConfig instance.
            df: DataFrame with training data.
            output_path: Path to save fitted models.
            feature_cols: List of feature columns to use.

        Returns:
            Fitted model (or tuple with filtering info if confident learning enabled).
        """
        name = model_config.name
        params = model_config.params
        cl = self._cl_params()

        if feature_cols is not None:
            cl["feature_cols"] = feature_cols

        if "Polynomial" in name:
            return fit_polynomial_model(
                df=df, ptolemy_lat_col=self.data_config.ptolemy_lat_col,
                ptolemy_lon_col=self.data_config.ptolemy_lon_col,
                modern_lat_col=self.data_config.modern_lat_col,
                modern_lon_col=self.data_config.modern_lon_col,
                degree=params["degree"], output_path=output_path,
                regularization=params.get("regularization"),
                alpha=params.get("alpha", 1.0),
                **cl,
            )

        elif name == "Random Forest":
            rf_params = {k: v for k, v in cl.items() if k != "random_state"}
            return fit_random_forest_model(
                df=df, ptolemy_lat_col=self.data_config.ptolemy_lat_col,
                ptolemy_lon_col=self.data_config.ptolemy_lon_col,
                modern_lat_col=self.data_config.modern_lat_col,
                modern_lon_col=self.data_config.modern_lon_col,
                n_estimators=params["n_estimators"],
                random_state=params["random_state"],
                output_path=output_path,
                **rf_params,
            )

        elif name == "XGBoost":
            xgb_params = {k: v for k, v in cl.items() if k != "random_state"}
            return fit_xgboost_model(
                df=df, ptolemy_lat_col=self.data_config.ptolemy_lat_col,
                ptolemy_lon_col=self.data_config.ptolemy_lon_col,
                modern_lat_col=self.data_config.modern_lat_col,
                modern_lon_col=self.data_config.modern_lon_col,
                n_estimators=params["n_estimators"],
                learning_rate=params["learning_rate"],
                max_depth=params["max_depth"],
                random_state=params["random_state"],
                output_path=output_path,
                **xgb_params,
            )

        elif name == "Spline":
            return fit_spline_model(
                df=df, ptolemy_lat_col=self.data_config.ptolemy_lat_col,
                ptolemy_lon_col=self.data_config.ptolemy_lon_col,
                modern_lat_col=self.data_config.modern_lat_col,
                modern_lon_col=self.data_config.modern_lon_col,
                n_knots=params["n_knots"], degree=params["degree"],
                output_path=output_path,
                regularization=params.get("regularization"),
                alpha=params.get("alpha", 1.0),
                **cl,
            )

        elif name == "Neural Network":
            nn_params = {k: v for k, v in cl.items() if k != "random_state"}
            return fit_neural_network_model(
                df=df, ptolemy_lat_col=self.data_config.ptolemy_lat_col,
                ptolemy_lon_col=self.data_config.ptolemy_lon_col,
                modern_lat_col=self.data_config.modern_lat_col,
                modern_lon_col=self.data_config.modern_lon_col,
                hidden_sizes=params["hidden_sizes"],
                dropout_rate=params["dropout_rate"],
                learning_rate=params["learning_rate"],
                epochs=params["epochs"],
                batch_size=params["batch_size"],
                early_stopping_patience=params["early_stopping_patience"],
                random_state=params["random_state"],
                weight_decay=params["weight_decay"],
                output_path=output_path,
                **nn_params,
            )

        elif name == "Gaussian Process":
            return fit_gaussian_process(
                df=df, ptolemy_lat_col=self.data_config.ptolemy_lat_col,
                ptolemy_lon_col=self.data_config.ptolemy_lon_col,
                modern_lat_col=self.data_config.modern_lat_col,
                modern_lon_col=self.data_config.modern_lon_col,
                kernel_type=params.get("kernel_type", "rbf_matern"),
                n_restarts_optimizer=params.get("n_restarts_optimizer", 10),
                random_state=params.get("random_state", 42),
                output_path=output_path,
                feature_cols=feature_cols,
            )

        elif name == "Ptolemaic Affine":
            return fit_ptolemaic_affine(
                df=df, ptolemy_lat_col=self.data_config.ptolemy_lat_col,
                ptolemy_lon_col=self.data_config.ptolemy_lon_col,
                modern_lat_col=self.data_config.modern_lat_col,
                modern_lon_col=self.data_config.modern_lon_col,
                output_path=output_path,
                feature_cols=feature_cols,
            )

        elif name == "Ensemble Stack":
            return fit_ensemble_stack(
                df=df, ptolemy_lat_col=self.data_config.ptolemy_lat_col,
                ptolemy_lon_col=self.data_config.ptolemy_lon_col,
                modern_lat_col=self.data_config.modern_lat_col,
                modern_lon_col=self.data_config.modern_lon_col,
                base_models=params.get("base_models", {}),
                meta_model=params.get("meta_model", "ridge"),
                random_state=params.get("random_state", 42),
                output_path=output_path,
                feature_cols=feature_cols,
            )

        else:
            raise ValueError(f"Unknown model type: {name}")

    def create_all_models(self, model_configs, df, output_dir, feature_cols=None):
        """
        Create all models from configuration.
        Handles ensemble models by building them after base models are trained.
        """
        models = {}

        non_ensemble_configs = {}
        ensemble_configs = {}

        for model_name, config in model_configs.items():
            if "Ensemble" in model_name:
                ensemble_configs[model_name] = config
            else:
                non_ensemble_configs[model_name] = config

        for model_name, config in non_ensemble_configs.items():
            model_suffix = model_name.replace(" ", "_").lower()
            model_output_dir = f"{output_dir}/{model_suffix}"
            os.makedirs(model_output_dir, exist_ok=True)
            output_path = f"{model_output_dir}/{config.output_suffix}"

            print(f"  Training {model_name}...")
            result = self.create_model(config, df, output_path, feature_cols)
            models[model_name] = result

        for model_name, config in ensemble_configs.items():
            model_suffix = model_name.replace(" ", "_").lower()
            model_output_dir = f"{output_dir}/{model_suffix}"
            os.makedirs(model_output_dir, exist_ok=True)
            output_path = f"{model_output_dir}/{config.output_suffix}"

            print(f"  Training {model_name}...")

            base_model_names = config.params.get("base_models", [])
            fitted_base = {}
            for bm_name in base_model_names:
                if bm_name in models:
                    fitted_base[bm_name] = models[bm_name]

            result = fit_ensemble_stack(
                df=df, ptolemy_lat_col=self.data_config.ptolemy_lat_col,
                ptolemy_lon_col=self.data_config.ptolemy_lon_col,
                modern_lat_col=self.data_config.modern_lat_col,
                modern_lon_col=self.data_config.modern_lon_col,
                base_models=fitted_base,
                meta_model=config.params.get("meta_model", "ridge"),
                random_state=config.params.get("random_state", 42),
                output_path=output_path,
                feature_cols=feature_cols,
            )
            models[model_name] = result

        return models

    def predict_coordinates(self, model_wrapper, coordinates):
        """
        Predict coordinates using a model wrapper.

        Args:
            model_wrapper: Model wrapper (NN, GPR, tuple, etc.).
            coordinates: Input features as [[lat, lon], ...].

        Returns:
            Tuple of (corrected_lat, corrected_lon).
        """
        if hasattr(model_wrapper, "predict") and hasattr(model_wrapper, "model"):
            return model_wrapper.predict(coordinates)
        elif isinstance(model_wrapper, tuple) and len(model_wrapper) == 2:
            lat_model, lon_model = model_wrapper
            lat_pred = lat_model.predict(coordinates) if lat_model is not None else coordinates[:, 0]
            lon_pred = lon_model.predict(coordinates) if lon_model is not None else coordinates[:, 1]
            return lat_pred, lon_pred
        elif hasattr(model_wrapper, "predict"):
            return model_wrapper.predict(coordinates)
        else:
            return coordinates[:, 0], coordinates[:, 1]

    def test_models_on_coordinates(self, models, test_coordinates):
        """Test all models on a set of coordinates."""
        for model_name, model_tuple in models.items():
            for lat, lon in test_coordinates:
                coordinates = np.array([[lat, lon]])
                corrected_lat, corrected_lon = self.predict_coordinates(model_tuple, coordinates)
                print(
                    f"Model: {model_name}, "
                    f"Input: ({lat}, {lon}), "
                    f"Corrected: ({corrected_lat[0]:.2f}, {corrected_lon[0]:.2f})"
                )
