"""
Model factory for creating and managing regression models.
"""
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .config import ConfidentLearningConfig, DataConfig, ModelConfig
from .models import (fit_neural_network_model, fit_polynomial_model,
                     fit_random_forest_model, fit_spline_model,
                     fit_xgboost_model)


class ModelFactory:
    """Factory class for creating and managing regression models."""
    
    def __init__(self, data_config: DataConfig = None, confident_learning_config: ConfidentLearningConfig = None):
        """
        Initialize ModelFactory.
        
        Args:
            data_config: Configuration for data column names
            confident_learning_config: Configuration for confident learning
        """
        self.data_config = data_config or DataConfig()
        self.confident_learning_config = confident_learning_config or ConfidentLearningConfig()
    
    def create_model(
        self, 
        model_config: ModelConfig, 
        df, 
        output_path: str = None
    ) -> Tuple[Any, Any]:
        """
        Create and fit a model based on configuration.
        
        Args:
            model_config: Configuration for the model to create
            df: DataFrame containing training data
            output_path: Path to save fitted models
            
        Returns:
            tuple: (lat_model, lon_model) fitted model tuple
                   If confident learning is enabled, returns (lat_model, lon_model, filtering_info)
        """
        model_name = model_config.name
        params = model_config.params
        
        # Prepare confident learning parameters
        cl_params = {
            'use_confident_learning': self.confident_learning_config.enabled,
            'outlier_method': self.confident_learning_config.outlier_method,
            'city_col': self.data_config.city_col,
            'iqr_factor': self.confident_learning_config.iqr_factor,
            'zscore_threshold': self.confident_learning_config.zscore_threshold,
            'percentile_threshold': self.confident_learning_config.percentile_threshold,
            'cv_folds': self.confident_learning_config.cv_folds,
            'random_state': self.confident_learning_config.random_state
        }
        
        if "Polynomial" in model_name:
            return fit_polynomial_model(
                df=df,
                ptolemy_lat_col=self.data_config.ptolemy_lat_col,
                ptolemy_lon_col=self.data_config.ptolemy_lon_col,
                modern_lat_col=self.data_config.modern_lat_col,
                modern_lon_col=self.data_config.modern_lon_col,
                degree=params["degree"],
                output_path=output_path,
                **cl_params
            )
        
        elif model_name == "Random Forest":
            # Remove random_state from cl_params to avoid duplicate keyword argument
            rf_cl_params = {k: v for k, v in cl_params.items() if k != 'random_state'}
            return fit_random_forest_model(
                df=df,
                ptolemy_lat_col=self.data_config.ptolemy_lat_col,
                ptolemy_lon_col=self.data_config.ptolemy_lon_col,
                modern_lat_col=self.data_config.modern_lat_col,
                modern_lon_col=self.data_config.modern_lon_col,
                n_estimators=params["n_estimators"],
                random_state=params["random_state"],
                output_path=output_path,
                **rf_cl_params
            )
        
        elif model_name == "XGBoost":
            # Remove random_state from cl_params to avoid duplicate keyword argument
            xgb_cl_params = {k: v for k, v in cl_params.items() if k != 'random_state'}
            return fit_xgboost_model(
                df=df,
                ptolemy_lat_col=self.data_config.ptolemy_lat_col,
                ptolemy_lon_col=self.data_config.ptolemy_lon_col,
                modern_lat_col=self.data_config.modern_lat_col,
                modern_lon_col=self.data_config.modern_lon_col,
                n_estimators=params["n_estimators"],
                learning_rate=params["learning_rate"],
                max_depth=params["max_depth"],
                random_state=params["random_state"],
                output_path=output_path,
                **xgb_cl_params
            )
        
        elif model_name == "Spline":
            return fit_spline_model(
                df=df,
                ptolemy_lat_col=self.data_config.ptolemy_lat_col,
                ptolemy_lon_col=self.data_config.ptolemy_lon_col,
                modern_lat_col=self.data_config.modern_lat_col,
                modern_lon_col=self.data_config.modern_lon_col,
                n_knots=params["n_knots"],
                degree=params["degree"],
                output_path=output_path,
                **cl_params
            )
        
        elif model_name == "Neural Network":
            # Remove random_state from cl_params to avoid duplicate keyword argument
            nn_cl_params = {k: v for k, v in cl_params.items() if k != 'random_state'}
            return fit_neural_network_model(
                df=df,
                ptolemy_lat_col=self.data_config.ptolemy_lat_col,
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
                **nn_cl_params
            )
        
        else:
            raise ValueError(f"Unknown model type: {model_name}")
    
    def create_all_models(
        self, 
        model_configs: Dict[str, ModelConfig], 
        df, 
        output_dir: str
    ) -> Dict[str, Tuple[Any, Any]]:
        """
        Create all models from configuration.
        
        Args:
            model_configs: Dictionary of model configurations
            df: DataFrame containing training data
            output_dir: Directory to save fitted models
            
        Returns:
            Dict[str, Tuple]: Dictionary mapping model names to model tuples
                             If confident learning is enabled, tuples contain 
                             (lat_model, lon_model, filtering_info)
        """
        import os
        models = {}
        
        for model_name, config in model_configs.items():
            # Create model-specific subdirectory
            model_suffix = model_name.replace(' ', '_').lower()
            model_output_dir = f"{output_dir}/{model_suffix}"
            os.makedirs(model_output_dir, exist_ok=True)
            
            # Save model files in subdirectory
            output_path = f"{model_output_dir}/{config.output_suffix}"
            models[model_name] = self.create_model(config, df, output_path)
        
        return models

    def unpack_result(self, result) -> Tuple[Any, Optional[dict]]:
        """
        Split the output of ``create_model`` into ``(predictor, confident_learning_info)``.

        ``predictor`` is either a neural-network wrapper or a ``(lat_model, lon_model)``
        tuple, i.e. what ``predict_coordinates`` and the plotting code expect.
        ``confident_learning_info`` is ``None`` when confident learning is disabled.
        """
        if self.confident_learning_config.enabled and isinstance(result, tuple):
            if len(result) == 2:  # neural network: (wrapper, cl_info)
                return result[0], result[1]
            if len(result) == 3:  # other models: (lat_model, lon_model, cl_info)
                return (result[0], result[1]), result[2]
        return result, None
    
    def predict_coordinates(
        self, 
        model_wrapper, 
        coordinates: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict corrected coordinates using a model wrapper.
        
        Args:
            model_wrapper: Single neural network wrapper or tuple of models for other types
            coordinates: Input coordinates as [[lat, lon], ...]
            
        Returns:
            tuple: (corrected_lat, corrected_lon) arrays
        """
        # Check if it's a neural network wrapper (has predict method that returns both coordinates)
        if hasattr(model_wrapper, 'predict') and hasattr(model_wrapper, 'model'):
            # This is a neural network wrapper
            corrected_lat, corrected_lon = model_wrapper.predict(coordinates)
            return corrected_lat, corrected_lon
        elif isinstance(model_wrapper, tuple) and len(model_wrapper) == 2:
            # This is a tuple of separate models (for non-neural network models)
            lat_model, lon_model = model_wrapper
            
            if lat_model is not None:
                corrected_lat = lat_model.predict(coordinates)
            else:
                corrected_lat = coordinates[:, 0]  # Use original latitude
            
            if lon_model is not None:
                corrected_lon = lon_model.predict(coordinates)
            else:
                corrected_lon = coordinates[:, 1]  # Use original longitude
            
            return corrected_lat, corrected_lon
        else:
            # Fallback: use original coordinates
            return coordinates[:, 0], coordinates[:, 1]
    
    def test_models_on_coordinates(
        self, 
        models: Dict[str, Tuple[Any, Any]], 
        test_coordinates: list
    ) -> None:
        """
        Test all models on a set of coordinates and print results.
        
        Args:
            models: Dictionary of fitted models
            test_coordinates: List of (lat, lon) tuples to test
        """
        for model_name, model_tuple in models.items():
            for lat, lon in test_coordinates:
                coordinates = np.array([[lat, lon]])
                corrected_lat, corrected_lon = self.predict_coordinates(model_tuple, coordinates)
                
                print(
                    f"Model: {model_name}, "
                    f"Input Coordinates: ({lat}, {lon}), "
                    f"Corrected Coordinates: ({corrected_lat[0]:.2f}, {corrected_lon[0]:.2f})"
                )