"""
Data loading and validation utilities for Roman Cities analysis.
Supports multi-dataset merging and spatial cross-validation splits.
"""

import os

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .config import DataConfig
from .features import engineer_features, get_feature_columns
from .spatial_cv import SpatialKMeansSplit


class DataLoader:
    """Handles data loading, validation, and feature engineering."""

    def __init__(self, config=None, n_folds=5, random_state=42, use_spatial_cv=False):
        self.config = config or DataConfig()
        self.n_folds = n_folds
        self.random_state = random_state
        self.use_spatial_cv = use_spatial_cv
        self.feature_config = None
        self._feature_cols = None

    def load_data(self, file_path):
        """Load data from Excel file and validate required columns."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Data file not found: {file_path}")

        try:
            df = pd.read_excel(file_path)
        except Exception as e:
            raise ValueError(f"Error reading Excel file {file_path}: {e}")

        self._validate_columns(df, file_path)
        return df

    def load_and_merge_datasets(self, file_paths, source_col="Source"):
        """
        Load and merge multiple datasets, tagging each row with its source.

        Args:
            file_paths: List of file paths to load.
            source_col: Column name for source identifier.

        Returns:
            Merged DataFrame with source column.
        """
        dfs = []
        for fp in file_paths:
            df = self.load_data(fp)
            df[source_col] = os.path.basename(fp).split(".")[0]
            dfs.append(df)

        merged = pd.concat(dfs, ignore_index=True)
        return merged

    def apply_feature_engineering(self, df, feature_config, ptolemy_lon_col, ptolemy_lat_col):
        """
        Apply feature engineering to dataset and store feature columns.

        Args:
            df: Input DataFrame.
            feature_config: FeatureConfig instance.
            ptolemy_lon_col: Ptolemaic longitude column name.
            ptolemy_lat_col: Ptolemaic latitude column name.

        Returns:
            DataFrame with engineered features.
        """
        self.feature_config = feature_config

        if feature_config.use_coast_distance or feature_config.use_elevation or feature_config.use_intercity_distances:
            df = engineer_features(df, feature_config, ptolemy_lon_col, ptolemy_lat_col)

        self._feature_cols = get_feature_columns(df, feature_config, ptolemy_lon_col, ptolemy_lat_col)

        print(f"Feature engineering: using {len(self._feature_cols)} features")
        print(f"  Features: {self._feature_cols}")

        return df

    def get_feature_columns(self):
        """Return the list of feature columns."""
        if self._feature_cols is None:
            return [self.config.ptolemy_lat_col, self.config.ptolemy_lon_col]
        return self._feature_cols

    def add_fold_column(self, df, fold_column="Fold"):
        """Add a fold column to the dataframe for cross-validation."""
        df = df.copy()
        kfold = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        fold_indices = np.zeros(len(df), dtype=int)

        for fold_num, (_, test_idx) in enumerate(kfold.split(df), start=1):
            fold_indices[test_idx] = fold_num

        df[fold_column] = fold_indices
        return df

    def add_spatial_regions(self, df, ptolemy_lon_col, ptolemy_lat_col, n_regions=4):
        """
        Assign spatial regions using K-Means clustering on Ptolemaic coordinates.

        Args:
            df: DataFrame.
            ptolemy_lon_col: Longitude column.
            ptolemy_lat_col: Latitude column.
            n_regions: Number of regions.

        Returns:
            DataFrame with 'SpatialRegion' column.
        """
        from .spatial_cv import add_roman_region_column

        df = df.copy()
        df = add_roman_region_column(df, ptolemy_lat_col, ptolemy_lon_col)
        return df

    def get_spatial_cv_split(self, df, fold_num, fold_column="Fold"):
        """Split data into train and test based on spatial fold number."""
        if fold_column not in df.columns:
            raise ValueError(f"Fold column '{fold_column}' not found in dataframe")

        test_df = df[df[fold_column] == fold_num].copy()
        train_df = df[df[fold_column] != fold_num].copy()

        return train_df, test_df

    def get_fold_split(self, df, fold_num, fold_column="Fold"):
        """Standard fold split (alias for get_spatial_cv_split)."""
        return self.get_spatial_cv_split(df, fold_num, fold_column)

    def perform_spatial_split(self, df, n_regions=4):
        """
        Perform spatial cross-validation split using K-Means clustering.

        Args:
            df: DataFrame.
            n_regions: Number of spatial regions.

        Returns:
            DataFrame with 'SpatialFold' column added.
        """
        coord_cols = [self.config.ptolemy_lat_col, self.config.ptolemy_lon_col]

        if self._feature_cols:
            coord_cols = self._feature_cols

        splitter = SpatialKMeansSplit(
            n_regions=n_regions, coord_cols=coord_cols, random_state=self.random_state
        )

        df = df.copy()
        fold_labels = np.zeros(len(df), dtype=int)

        current_fold = 1
        for train_idx, test_idx in splitter.split(df):
            fold_labels[test_idx] = current_fold
            current_fold += 1

        df["SpatialFold"] = fold_labels

        region_sizes = df["SpatialFold"].value_counts().sort_index()
        print(f"Spatial regions: {dict(region_sizes)}")

        return df

    def _validate_columns(self, df, file_path):
        """Validate that all required columns exist."""
        required_columns = [
            self.config.ptolemy_lat_col,
            self.config.ptolemy_lon_col,
            self.config.modern_lat_col,
            self.config.modern_lon_col,
            self.config.city_col,
        ]

        missing = [col for col in required_columns if col not in df.columns]
        if missing:
            raise ValueError(
                f"Missing required columns in {file_path}: {missing}. "
                f"Available: {list(df.columns)}"
            )

    def get_coordinates(self, df):
        """Extract coordinate arrays from dataframe."""
        ptolemy = df[[self.config.ptolemy_lat_col, self.config.ptolemy_lon_col]].values
        modern_lat = df[self.config.modern_lat_col].values
        modern_lon = df[self.config.modern_lon_col].values
        return ptolemy, modern_lat, modern_lon

    def save_results(self, df, output_path):
        """Save dataframe to Excel file."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_excel(output_path, index=False)
