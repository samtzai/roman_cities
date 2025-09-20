"""
Model factory for creating and managing regression models.
"""
from typing import Any, Dict, Tuple

import numpy as np

from .config import DataConfig, ModelConfig
from .models import (fit_neural_network_model, fit_polynomial_model,
                     fit_random_forest_model, fit_spline_model,
                     fit_xgboost_model)


class ModelFactory:
    """Factory class for creating and managing regression models."""
    
    def __init__(self, data_config: DataConfig = None):
        """
        Initialize ModelFactory.
        
        Args:
            data_config: Configuration for data column names
        """
        self.data_config = data_config or DataConfig()
    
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
        """
        model_name = model_config.name
        params = model_config.params
        
        if "Polynomial" in model_name:
            return fit_polynomial_model(
                df=df,
                ptolemy_lat_col=self.data_config.ptolemy_lat_col,
                ptolemy_lon_col=self.data_config.ptolemy_lon_col,
                modern_lat_col=self.data_config.modern_lat_col,
                modern_lon_col=self.data_config.modern_lon_col,
                degree=params["degree"],
                output_path=output_path
            )
        
        elif model_name == "Random Forest":
            return fit_random_forest_model(
                df=df,
                ptolemy_lat_col=self.data_config.ptolemy_lat_col,
                ptolemy_lon_col=self.data_config.ptolemy_lon_col,
                modern_lat_col=self.data_config.modern_lat_col,
                modern_lon_col=self.data_config.modern_lon_col,
                n_estimators=params["n_estimators"],
                random_state=params["random_state"],
                output_path=output_path
            )
        
        elif model_name == "XGBoost":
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
                output_path=output_path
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
                output_path=output_path
            )
        
        elif model_name == "Neural Network":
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
                output_path=output_path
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
            Dict[str, Tuple]: Dictionary mapping model names to (lat_model, lon_model) tuples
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
    
    def predict_coordinates(
        self, 
        model_tuple: Tuple[Any, Any], 
        coordinates: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict corrected coordinates using a model tuple.
        
        Args:
            model_tuple: (lat_model, lon_model) tuple
            coordinates: Input coordinates as [[lat, lon], ...]
            
        Returns:
            tuple: (corrected_lat, corrected_lon) arrays
        """
        lat_model, lon_model = model_tuple
        
        if lat_model is not None:
            corrected_lat = lat_model.predict(coordinates)
        else:
            corrected_lat = coordinates[:, 0]  # Use original latitude
        
        if lon_model is not None:
            corrected_lon = lon_model.predict(coordinates)
        else:
            corrected_lon = coordinates[:, 1]  # Use original longitude
        
        return corrected_lat, corrected_lon
    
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