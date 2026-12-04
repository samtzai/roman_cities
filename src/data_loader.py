"""
Data loading and validation utilities for Roman Cities analysis.
"""
import os
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .config import DataConfig


class DataLoader:
    """Handles data loading and validation for Roman Cities analysis."""
    
    def __init__(self, config: DataConfig = None, n_folds: int = 5, random_state: int = 42):
        """
        Initialize DataLoader with configuration.
        
        Args:
            config: DataConfig instance with column names and other settings
            n_folds: Number of folds for cross-validation
            random_state: Random state for reproducibility
        """
        self.config = config or DataConfig()
        self.n_folds = n_folds
        self.random_state = random_state
    
    def load_data(self, file_path: str) -> pd.DataFrame:
        """
        Load data from Excel file and validate required columns.
        
        Args:
            file_path: Path to the Excel file
            
        Returns:
            pd.DataFrame: Loaded and validated dataframe
            
        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If required columns are missing
        """
        if file_path.startswith("virtual:"):
            from .editions import load_virtual

            df = load_virtual(file_path, self.config)
            self._validate_columns(df, file_path)
            return df

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Data file not found: {file_path}")
        
        try:
            df = pd.read_excel(file_path)
        except Exception as e:
            raise ValueError(f"Error reading Excel file {file_path}: {e}")
        
        self._validate_columns(df, file_path)
        from .editions import normalize_city_names

        return normalize_city_names(df, self.config.city_col)
    
    def add_fold_column(self, df: pd.DataFrame, fold_column: str = "Fold") -> pd.DataFrame:
        """
        Add a fold column to the dataframe for cross-validation.
        
        Args:
            df: DataFrame to add fold column to
            fold_column: Name of the fold column to add
            
        Returns:
            pd.DataFrame: DataFrame with fold column added
        """
        df = df.copy()
        
        # Initialize KFold
        kfold = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        
        # Create fold indices array
        fold_indices = np.zeros(len(df), dtype=int)
        
        # Assign fold numbers (1-indexed for easier interpretation)
        for fold_num, (_, test_idx) in enumerate(kfold.split(df), start=1):
            fold_indices[test_idx] = fold_num
        
        # Add fold column to dataframe
        df[fold_column] = fold_indices
        
        return df
    
    def get_fold_split(self, df: pd.DataFrame, fold_num: int, fold_column: str = "Fold") -> tuple:
        """
        Split data into train and test based on fold number.
        
        Args:
            df: DataFrame with fold column
            fold_num: Current fold number for testing
            fold_column: Name of the fold column
            
        Returns:
            tuple: (train_df, test_df)
        """
        if fold_column not in df.columns:
            raise ValueError(f"Fold column '{fold_column}' not found in dataframe")
        
        test_df = df[df[fold_column] == fold_num].copy()
        train_df = df[df[fold_column] != fold_num].copy()
        
        return train_df, test_df
    
    def _validate_columns(self, df: pd.DataFrame, file_path: str) -> None:
        """
        Validate that all required columns exist in the dataframe.
        
        Args:
            df: DataFrame to validate
            file_path: File path for error messages
            
        Raises:
            ValueError: If required columns are missing
        """
        required_columns = [
            self.config.ptolemy_lat_col,
            self.config.ptolemy_lon_col, 
            self.config.modern_lat_col,
            self.config.modern_lon_col,
            self.config.city_col
        ]
        
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            available_columns = list(df.columns)
            raise ValueError(
                f"Missing required columns in {file_path}: {missing_columns}. "
                f"Available columns: {available_columns}"
            )
    
    def get_coordinates(self, df: pd.DataFrame) -> tuple:
        """
        Extract coordinate arrays from dataframe.
        
        Args:
            df: DataFrame containing the data
            
        Returns:
            tuple: (ptolemy_coords, modern_lat, modern_lon) where ptolemy_coords 
                   is a 2D array with [lat, lon] columns
        """
        ptolemy_coords = df[[self.config.ptolemy_lat_col, self.config.ptolemy_lon_col]].values
        modern_lat = df[self.config.modern_lat_col].values
        modern_lon = df[self.config.modern_lon_col].values
        
        return ptolemy_coords, modern_lat, modern_lon
    
    def add_corrected_coordinates(
        self, 
        df: pd.DataFrame, 
        corrected_lat: pd.Series, 
        corrected_lon: pd.Series,
        model_name: str
    ) -> pd.DataFrame:
        """
        Add corrected coordinates and residuals to dataframe.
        
        Args:
            df: Original dataframe
            corrected_lat: Corrected latitude values
            corrected_lon: Corrected longitude values
            model_name: Name of the model used for correction
            
        Returns:
            pd.DataFrame: Updated dataframe with corrected coordinates and residuals
        """
        df = df.copy()
        
        # Generate column names based on model
        corrected_lat_col = f"Corrected_Lat_{model_name.replace(' ', '_')}"
        corrected_lon_col = f"Corrected_Lon_{model_name.replace(' ', '_')}"
        residual_lat_col = f"Residual_Lat_{model_name.replace(' ', '_')}"
        residual_lon_col = f"Residual_Lon_{model_name.replace(' ', '_')}"
        
        # Add corrected coordinates
        df[corrected_lat_col] = corrected_lat
        df[corrected_lon_col] = corrected_lon
        
        # Calculate residuals
        df[residual_lat_col] = df[self.config.modern_lat_col] - corrected_lat
        df[residual_lon_col] = df[self.config.modern_lon_col] - corrected_lon
        
        return df
    
    def save_results(self, df: pd.DataFrame, output_path: str) -> None:
        """
        Save dataframe to Excel file.
        
        Args:
            df: DataFrame to save
            output_path: Path where to save the file
        """
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_excel(output_path, index=False)