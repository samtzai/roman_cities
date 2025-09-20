"""
Data loading and validation utilities for Roman Cities analysis.
"""
import os
from typing import Optional

import pandas as pd

from .config import DataConfig


class DataLoader:
    """Handles data loading and validation for Roman Cities analysis."""
    
    def __init__(self, config: DataConfig = None):
        """
        Initialize DataLoader with configuration.
        
        Args:
            config: DataConfig instance with column names and other settings
        """
        self.config = config or DataConfig()
    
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
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Data file not found: {file_path}")
        
        try:
            df = pd.read_excel(file_path)
        except Exception as e:
            raise ValueError(f"Error reading Excel file {file_path}: {e}")
        
        self._validate_columns(df, file_path)
        return df
    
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