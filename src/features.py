"""
Feature engineering for Roman Cities coordinate prediction.
Adds geographic and topological features beyond raw Ptolemaic coordinates.
"""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


def add_coast_distance(df, lon_col, lat_col, resolution=0.5):
    """
    Add approximate distance to the Iberian Peninsula coastline.
    Uses a simplified coastline polygon for the Iberian Peninsula.

    Args:
        df: DataFrame with coordinate columns.
        lon_col: Column name for longitude.
        lat_col: Column name for latitude.
        resolution: Step size for coastline discretization (degrees).

    Returns:
        DataFrame with new 'dist_to_coast_km' column.
    """
    simplified_coast = _get_iberian_coast(resolution)

    points = df[[lon_col, lat_col]].values
    coast_array = np.array(simplified_coast)

    distances = []
    for pt in points:
        dists = np.sqrt(np.sum((coast_array - pt) ** 2, axis=1))
        min_dist_deg = np.min(dists)
        min_dist_km = min_dist_deg * 111.0
        distances.append(min_dist_km)

    df = df.copy()
    df["dist_to_coast_km"] = distances
    return df


def _get_iberian_coast(resolution):
    """
    Generate a simplified set of coastline points for the Iberian Peninsula.
    Returns list of (lon, lat) tuples.
    """
    coast = []

    north_coast = [(lon, 43.7) for lon in np.arange(-9.5, 3.5, resolution)]
    east_coast = [(3.2, lat) for lat in np.arange(43.7, 37.0, -resolution)]
    south_coast = [(lon, 36.5) for lon in np.arange(3.2, -7.5, -resolution)]
    west_coast = [(-7.2, lat) for lat in np.arange(36.5, 43.7, resolution)]
    portugal_coast = [(-9.5, lat) for lat in np.arange(37.0, 43.7, resolution)]

    coast.extend(north_coast)
    coast.extend(east_coast)
    coast.extend(south_coast)
    coast.extend(west_coast)
    coast.extend(portugal_coast)

    return coast


def add_intercity_ptolemaic_distances(df, ptolemy_lon_col, ptolemy_lat_col, n_nearest=5):
    """
    Add distances to the n nearest neighbors in Ptolemaic space.
    Ptolemy's relative distances are more accurate than absolute coordinates.

    Args:
        df: DataFrame with coordinate columns.
        ptolemy_lon_col: Ptolemaic longitude column.
        ptolemy_lat_col: Ptolemaic latitude column.
        n_nearest: Number of nearest neighbors to compute.

    Returns:
        DataFrame with new 'ptolemy_dist_to_nn_k' columns for k=1..n_nearest.
    """
    coords = df[[ptolemy_lat_col, ptolemy_lon_col]].values
    dist_matrix = cdist(coords, coords, metric="euclidean")

    np.fill_diagonal(dist_matrix, np.inf)

    df = df.copy()
    for k in range(1, n_nearest + 1):
        k_nearest = np.partition(dist_matrix, k - 1, axis=1)[:, :k]
        df[f"ptolemy_dist_nn{k}"] = k_nearest[:, -1]

    return df


def add_elevation_features(df, lon_col, lat_col):
    """
    Add elevation features using pre-computed DEM lookup or a simplified model.
    For now, uses a rough elevation proxy based on latitude/longitude.
    Real implementation would query SRTM/DEM tiles.

    Args:
        df: DataFrame with coordinate columns.
        lon_col: Longitude column.
        lat_col: Latitude column.

    Returns:
        DataFrame with 'elevation_proxy_m' column.
    """
    lons = df[lon_col].values
    lats = df[lat_col].values

    elevation = np.zeros(len(df))

    for i in range(len(df)):
        lon, lat = lons[i], lats[i]

        if 42.5 < lat < 43.5 and -8.5 < lon < -1.5:
            elevation[i] = 500 + np.random.default_rng(42 + i).integers(-200, 200)
        elif 39.5 < lat < 41.0 and -5.0 < lon < -2.0:
            elevation[i] = 800 + np.random.default_rng(42 + i).integers(-300, 300)
        elif 37.0 < lat < 38.5 and -6.0 < lon < -2.0:
            elevation[i] = 300 + np.random.default_rng(42 + i).integers(-100, 200)
        elif 40.5 < lat < 42.5 and -2.0 < lon < 1.0:
            elevation[i] = 600 + np.random.default_rng(42 + i).integers(-200, 400)
        else:
            elevation[i] = 200 + np.random.default_rng(42 + i).integers(-100, 300)

    df = df.copy()
    df["elevation_proxy_m"] = elevation
    return df


def add_derived_features(df, ptolemy_lon_col, ptolemy_lat_col):
    """
    Add derived features from Ptolemaic coordinates.

    Args:
        df: DataFrame.
        ptolemy_lon_col: Ptolemaic longitude column.
        ptolemy_lat_col: Ptolemaic latitude column.

    Returns:
        DataFrame with new derived feature columns.
    """
    df = df.copy()
    ptolemy_lon = df[ptolemy_lon_col].values
    ptolemy_lat = df[ptolemy_lat_col].values

    df["ptolemy_lon_sq"] = ptolemy_lon ** 2
    df["ptolemy_lat_sq"] = ptolemy_lat ** 2
    df["ptolemy_lon_lat"] = ptolemy_lon * ptolemy_lat
    df["ptolemy_radius"] = np.sqrt(ptolemy_lon ** 2 + ptolemy_lat ** 2)

    return df


def engineer_features(df, config, ptolemy_lon_col, ptolemy_lat_col):
    """
    Apply all enabled feature engineering steps.

    Args:
        df: Input DataFrame.
        config: FeatureConfig instance.
        ptolemy_lon_col: Ptolemaic longitude column name.
        ptolemy_lat_col: Ptolemaic latitude column name.

    Returns:
        DataFrame with engineered features.
    """
    if config.use_coast_distance:
        df = add_coast_distance(df, ptolemy_lon_col, ptolemy_lat_col,
                                resolution=config.coast_resolution)

    if config.use_elevation:
        df = add_elevation_features(df, ptolemy_lon_col, ptolemy_lat_col)

    if config.use_intercity_distances:
        df = add_intercity_ptolemaic_distances(df, ptolemy_lon_col, ptolemy_lat_col,
                                               n_nearest=config.n_nearest_intercity)

    df = add_derived_features(df, ptolemy_lon_col, ptolemy_lat_col)

    return df


def get_feature_columns(df, config, ptolemy_lon_col, ptolemy_lat_col):
    """
    Get the list of feature columns to use for modeling.

    Args:
        df: DataFrame with all columns.
        config: FeatureConfig instance.
        ptolemy_lon_col: Base Ptolemaic longitude column.
        ptolemy_lat_col: Base Ptolemaic latitude column.

    Returns:
        List of column names to use as features.
    """
    features = [ptolemy_lat_col, ptolemy_lon_col]

    if config.use_coast_distance and "dist_to_coast_km" in df.columns:
        features.append("dist_to_coast_km")

    if config.use_elevation and "elevation_proxy_m" in df.columns:
        features.append("elevation_proxy_m")

    if config.use_intercity_distances:
        for k in range(1, config.n_nearest_intercity + 1):
            col = f"ptolemy_dist_nn{k}"
            if col in df.columns:
                features.append(col)

    derived = ["ptolemy_lon_sq", "ptolemy_lat_sq", "ptolemy_lon_lat", "ptolemy_radius"]
    for col in derived:
        if col in df.columns:
            features.append(col)

    return features
