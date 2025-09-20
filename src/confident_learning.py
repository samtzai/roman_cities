"""
Confident learning utilities for filtering outliers based on prediction residuals.

This module provides functionality to identify and remove data points with high
residuals during model training, which can improve model performance by
removing noisy or mislabeled data points.
"""

import warnings
from typing import Dict, List, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import cross_val_predict


class ConfidentLearning:
    """
    Confident learning implementation for identifying and filtering outliers
    based on model prediction residuals.
    """
    
    def __init__(
        self,
        outlier_method: str = "iqr",
        iqr_factor: float = 1.5,
        zscore_threshold: float = 2.0,
        percentile_threshold: float = 95.0,
        cv_folds: int = 5,
        random_state: int = 42
    ):
        """
        Initialize confident learning parameters.
        
        Args:
            outlier_method: Method to detect outliers ('iqr', 'zscore', 'percentile')
            iqr_factor: Factor for IQR outlier detection (default: 1.5)
            zscore_threshold: Z-score threshold for outlier detection (default: 2.0)
            percentile_threshold: Percentile threshold for outlier detection (default: 95.0)
            cv_folds: Number of cross-validation folds for residual calculation
            random_state: Random seed for reproducibility
        """
        self.outlier_method = outlier_method.lower()
        self.iqr_factor = iqr_factor
        self.zscore_threshold = zscore_threshold
        self.percentile_threshold = percentile_threshold
        self.cv_folds = cv_folds
        self.random_state = random_state
        
        # Validate outlier method
        valid_methods = ['iqr', 'zscore', 'percentile']
        if self.outlier_method not in valid_methods:
            raise ValueError(f"outlier_method must be one of {valid_methods}")
    
    def calculate_residuals(
        self,
        X: np.ndarray,
        y: np.ndarray,
        model: BaseEstimator
    ) -> np.ndarray:
        """
        Calculate cross-validation residuals for the given model and data.
        
        Args:
            X: Input features
            y: Target values
            model: Sklearn-compatible model
            
        Returns:
            np.ndarray: Cross-validation residuals
        """
        try:
            # Use cross-validation to get unbiased predictions
            cv_predictions = cross_val_predict(
                model, X, y, cv=self.cv_folds, n_jobs=-1
            )
            
            # Calculate residuals (absolute errors)
            residuals = np.abs(y - cv_predictions)
            
            return residuals
            
        except Exception as e:
            warnings.warn(f"Error in cross-validation: {e}. Using simple fit-predict.")
            # Fallback: fit model and predict on same data (biased but works)
            model.fit(X, y)
            predictions = model.predict(X)
            residuals = np.abs(y - predictions)
            return residuals
    
    def detect_outliers_iqr(self, residuals: np.ndarray) -> np.ndarray:
        """
        Detect outliers using Interquartile Range (IQR) method.
        
        Args:
            residuals: Array of residuals
            
        Returns:
            np.ndarray: Boolean array indicating outliers (True = outlier)
        """
        Q1 = np.percentile(residuals, 25)
        Q3 = np.percentile(residuals, 75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - self.iqr_factor * IQR
        upper_bound = Q3 + self.iqr_factor * IQR
        
        # Outliers are values outside the bounds
        outliers = (residuals < lower_bound) | (residuals > upper_bound)
        
        return outliers
    
    def detect_outliers_zscore(self, residuals: np.ndarray) -> np.ndarray:
        """
        Detect outliers using Z-score method.
        
        Args:
            residuals: Array of residuals
            
        Returns:
            np.ndarray: Boolean array indicating outliers (True = outlier)
        """
        mean_residual = np.mean(residuals)
        std_residual = np.std(residuals)
        
        if std_residual == 0:
            # All residuals are the same, no outliers
            return np.zeros(len(residuals), dtype=bool)
        
        z_scores = np.abs((residuals - mean_residual) / std_residual)
        outliers = z_scores > self.zscore_threshold
        
        return outliers
    
    def detect_outliers_percentile(self, residuals: np.ndarray) -> np.ndarray:
        """
        Detect outliers using percentile threshold method.
        
        Args:
            residuals: Array of residuals
            
        Returns:
            np.ndarray: Boolean array indicating outliers (True = outlier)
        """
        threshold = np.percentile(residuals, self.percentile_threshold)
        outliers = residuals > threshold
        
        return outliers
    
    def detect_outliers(self, residuals: np.ndarray) -> np.ndarray:
        """
        Detect outliers using the configured method.
        
        Args:
            residuals: Array of residuals
            
        Returns:
            np.ndarray: Boolean array indicating outliers (True = outlier)
        """
        if self.outlier_method == 'iqr':
            return self.detect_outliers_iqr(residuals)
        elif self.outlier_method == 'zscore':
            return self.detect_outliers_zscore(residuals)
        elif self.outlier_method == 'percentile':
            return self.detect_outliers_percentile(residuals)
        else:
            raise ValueError(f"Unknown outlier method: {self.outlier_method}")
    
    def filter_dataset(
        self,
        df: pd.DataFrame,
        X_cols: List[str],
        y_col: str,
        model: BaseEstimator,
        city_col: str = None
    ) -> Tuple[pd.DataFrame, Dict[str, Union[int, List]]]:
        """
        Filter dataset by removing outliers based on model residuals.
        
        Args:
            df: Input DataFrame
            X_cols: List of feature column names
            y_col: Target column name
            model: Sklearn-compatible model for residual calculation
            city_col: Column name for city identifiers (for reporting)
            
        Returns:
            Tuple of (filtered_df, filtering_info)
            - filtered_df: DataFrame with outliers removed
            - filtering_info: Dictionary with filtering statistics
        """
        original_size = len(df)
        
        # Extract features and target
        X = df[X_cols].values
        y = df[y_col].values
        
        # Calculate residuals using cross-validation
        residuals = self.calculate_residuals(X, y, model)
        
        # Detect outliers
        outlier_mask = self.detect_outliers(residuals)
        
        # Create filtered dataset (keep non-outliers)
        clean_mask = ~outlier_mask
        filtered_df = df[clean_mask].copy()
        
        # Prepare filtering information
        filtering_info = {
            'original_size': int(original_size),
            'filtered_size': int(len(filtered_df)),
            'removed_count': int(np.sum(outlier_mask)),
            'removal_percentage': float((np.sum(outlier_mask) / original_size) * 100),
            'outlier_method': self.outlier_method,
            'residual_stats': {
                'mean': float(np.mean(residuals)),
                'std': float(np.std(residuals)),
                'min': float(np.min(residuals)),
                'max': float(np.max(residuals)),
                'outlier_threshold': None  # Will be set below
            }
        }
        
        # Add threshold information based on method
        if self.outlier_method == 'iqr':
            Q1 = np.percentile(residuals, 25)
            Q3 = np.percentile(residuals, 75)
            IQR = Q3 - Q1
            threshold = Q3 + self.iqr_factor * IQR
            filtering_info['residual_stats']['outlier_threshold'] = float(threshold)
        elif self.outlier_method == 'zscore':
            mean_res = np.mean(residuals)
            std_res = np.std(residuals)
            threshold = mean_res + self.zscore_threshold * std_res
            filtering_info['residual_stats']['outlier_threshold'] = float(threshold)
        elif self.outlier_method == 'percentile':
            threshold = np.percentile(residuals, self.percentile_threshold)
            filtering_info['residual_stats']['outlier_threshold'] = float(threshold)
        
        # Add removed cities information if city column is provided
        if city_col and city_col in df.columns:
            removed_cities = df[outlier_mask][city_col].tolist()
            filtering_info['removed_cities'] = removed_cities
        
        return filtered_df, filtering_info
    
    def filter_coordinate_dataset(
        self,
        df: pd.DataFrame,
        ptolemy_lat_col: str,
        ptolemy_lon_col: str,
        modern_lat_col: str,
        modern_lon_col: str,
        lat_model: BaseEstimator,
        lon_model: BaseEstimator,
        city_col: str = None
    ) -> Tuple[pd.DataFrame, Dict[str, Dict]]:
        """
        Filter coordinate dataset by removing outliers for both latitude and longitude.
        
        Args:
            df: Input DataFrame
            ptolemy_lat_col: Ptolemaic latitude column name
            ptolemy_lon_col: Ptolemaic longitude column name
            modern_lat_col: Modern latitude column name
            modern_lon_col: Modern longitude column name
            lat_model: Model for latitude prediction
            lon_model: Model for longitude prediction
            city_col: Column name for city identifiers
            
        Returns:
            Tuple of (filtered_df, filtering_info)
            - filtered_df: DataFrame with outliers removed
            - filtering_info: Dictionary with filtering statistics for lat and lon
        """
        X_cols = [ptolemy_lat_col, ptolemy_lon_col]
        
        # Filter based on latitude residuals
        df_lat_filtered, lat_info = self.filter_dataset(
            df, X_cols, modern_lat_col, lat_model, city_col
        )
        
        # Filter based on longitude residuals (using already lat-filtered data)
        df_final, lon_info = self.filter_dataset(
            df_lat_filtered, X_cols, modern_lon_col, lon_model, city_col
        )
        
        # Combine filtering information
        filtering_info = {
            'latitude_filtering': lat_info,
            'longitude_filtering': lon_info,
            'total_original_size': int(len(df)),
            'total_filtered_size': int(len(df_final)),
            'total_removed_count': int(len(df) - len(df_final)),
            'total_removal_percentage': float(((len(df) - len(df_final)) / len(df)) * 100)
        }
        
        return df_final, filtering_info


def apply_confident_learning(
    df: pd.DataFrame,
    ptolemy_lat_col: str,
    ptolemy_lon_col: str,
    modern_lat_col: str,
    modern_lon_col: str,
    lat_model: BaseEstimator,
    lon_model: BaseEstimator,
    city_col: str = None,
    outlier_method: str = "iqr",
    **kwargs
) -> Tuple[pd.DataFrame, Dict]:
    """
    Convenience function to apply confident learning to a coordinate dataset.
    
    Args:
        df: Input DataFrame
        ptolemy_lat_col: Ptolemaic latitude column name
        ptolemy_lon_col: Ptolemaic longitude column name
        modern_lat_col: Modern latitude column name
        modern_lon_col: Modern longitude column name
        lat_model: Model for latitude prediction
        lon_model: Model for longitude prediction
        city_col: Column name for city identifiers
        outlier_method: Method to detect outliers ('iqr', 'zscore', 'percentile')
        **kwargs: Additional parameters for ConfidentLearning initialization
        
    Returns:
        Tuple of (filtered_df, filtering_info)
    """
    cl = ConfidentLearning(outlier_method=outlier_method, **kwargs)
    
    return cl.filter_coordinate_dataset(
        df=df,
        ptolemy_lat_col=ptolemy_lat_col,
        ptolemy_lon_col=ptolemy_lon_col,
        modern_lat_col=modern_lat_col,
        modern_lon_col=modern_lon_col,
        lat_model=lat_model,
        lon_model=lon_model,
        city_col=city_col
    )