"""
Spatial cross-validation for Roman Cities analysis.
Region-aware splitting to test geographic generalization.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import BaseCrossValidator


class SpatialKMeansSplit(BaseCrossValidator):
    """
    Cross-validator that splits data into geographic regions using K-Means clustering.
    Each fold tests on one geographic region, training on all others.

    This tests whether the model generalizes across geographic regions, not just
    within the same region (as standard K-Fold does).
    """

    def __init__(self, n_regions=4, coord_cols=None, random_state=42):
        """
        Initialize spatial cross-validator.

        Args:
            n_regions: Number of geographic regions to split into.
            coord_cols: Column names for spatial clustering. If None, uses all numeric columns.
            random_state: Random seed for reproducibility.
        """
        self.n_regions = n_regions
        self.coord_cols = coord_cols
        self.random_state = random_state
        self._labels = None

    def split(self, X, y=None, groups=None):
        """
        Generate indices to split data into training and test sets.

        Args:
            X: DataFrame or array-like with spatial coordinates.
            y: Target variable (ignored).
            groups: Group labels (ignored).

        Yields:
            Tuple of (train_indices, test_indices).
        """
        if isinstance(X, pd.DataFrame):
            if self.coord_cols is not None:
                coords = X[self.coord_cols].values
            else:
                coords = X.select_dtypes(include=[np.number]).values
        else:
            coords = np.asarray(X)

        kmeans = KMeans(n_clusters=self.n_regions, random_state=self.random_state, n_init=10)
        self._labels = kmeans.fit_predict(coords)

        n_samples = len(coords)
        for region_id in range(self.n_regions):
            test_idx = np.where(self._labels == region_id)[0]
            train_idx = np.where(self._labels != region_id)[0]
            yield train_idx, test_idx

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_regions

    def get_region_labels(self):
        """Return the region assignment for each sample."""
        if self._labels is None:
            raise ValueError("Must call split() first to assign regions.")
        return self._labels


class LeaveOneRegionOut(BaseCrossValidator):
    """
    Leave-one-region-out cross-validation.
    Similar to LOO but groups by geographic region.
    """

    def __init__(self, region_col="Region"):
        """
        Initialize.

        Args:
            region_col: Column name containing region labels.
        """
        self.region_col = region_col
        self._regions = None

    def split(self, X, y=None, groups=None):
        """
        Generate indices for leave-one-region-out splits.

        Args:
            X: DataFrame with region column.
            y: Target (ignored).
            groups: Groups (ignored).

        Yields:
            Tuple of (train_indices, test_indices).
        """
        if isinstance(X, pd.DataFrame) and self.region_col in X.columns:
            self._regions = X[self.region_col].values
        else:
            raise ValueError(f"DataFrame must contain '{self.region_col}' column.")

        unique_regions = np.unique(self._regions)
        n = len(self._regions)
        indices = np.arange(n)

        for region in unique_regions:
            test_idx = indices[self._regions == region]
            train_idx = indices[self._regions != region]
            yield train_idx, test_idx

    def get_n_splits(self, X, y=None, groups=None):
        if isinstance(X, pd.DataFrame) and self.region_col in X.columns:
            return X[self.region_col].nunique()
        return 0


def add_roman_region_column(df, ptolemy_lat_col, ptolemy_lon_col):
    """
    Assign approximate Roman province regions based on coordinates.
    Uses simplified geographic boundaries for the Iberian Peninsula.

    Args:
        df: DataFrame with coordinate columns.
        ptolemy_lat_col: Ptolemaic latitude column.
        ptolemy_lon_col: Ptolemaic longitude column.

    Returns:
        DataFrame with 'Region' column added.
    """
    df = df.copy()
    lat = df[ptolemy_lat_col].values
    lon = df[ptolemy_lon_col].values

    regions = []
    for i in range(len(df)):
        l, lo = lat[i], lon[i]

        if l < 38.0:
            regions.append("Baetica")
        elif l < 40.5 and lo < 4.0:
            regions.append("Lusitania")
        elif l < 40.5 and lo >= 4.0:
            regions.append("Carthaginiensis")
        elif l >= 40.5:
            regions.append("Tarraconensis")
        else:
            regions.append("Unknown")

    df["Region"] = regions
    return df
