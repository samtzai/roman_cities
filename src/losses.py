"""
Geographic loss functions and distance metrics for coordinate prediction.
"""

import numpy as np


def haversine_km(lat1, lon1, lat2, lon2):
    """
    Calculate the great-circle distance between two points on Earth using the Haversine formula.

    Args:
        lat1, lon1: Coordinates of point 1 in degrees.
        lat2, lon2: Coordinates of point 2 in degrees.

    Returns:
        Distance in kilometers.
    """
    R = 6371.0
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)

    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r

    a = np.sin(dlat / 2) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    return R * c


def haversine_batch(lat_pred, lon_pred, lat_true, lon_true):
    """
    Batch Haversine distance calculation for arrays of coordinates.

    Args:
        lat_pred, lon_pred: Predicted coordinates (arrays or scalars).
        lat_true, lon_true: True coordinates (arrays or scalars).

    Returns:
        Array of distances in kilometers.
    """
    lat_pred = np.asarray(lat_pred)
    lon_pred = np.asarray(lon_pred)
    lat_true = np.asarray(lat_true)
    lon_true = np.asarray(lon_true)

    return haversine_km(lat_true, lon_true, lat_pred, lon_pred)


def geographic_error_metrics(lat_pred, lon_pred, lat_true, lon_true):
    """
    Compute comprehensive geographic error metrics.

    Args:
        lat_pred, lon_pred: Predicted coordinates.
        lat_true, lon_true: True coordinates.

    Returns:
        Dictionary with MAE_km, MedianAE_km, MaxAE_km, Mean_lat_error_deg, Mean_lon_error_deg.
    """
    distances_km = haversine_batch(lat_pred, lon_pred, lat_true, lon_true)

    lat_errors_deg = np.abs(np.asarray(lat_pred) - np.asarray(lat_true))
    lon_errors_deg = np.abs(np.asarray(lon_pred) - np.asarray(lon_true))

    return {
        "MAE_km": float(np.mean(distances_km)),
        "MedianAE_km": float(np.median(distances_km)),
        "MaxAE_km": float(np.max(distances_km)),
        "MinAE_km": float(np.min(distances_km)),
        "StdAE_km": float(np.std(distances_km)),
        "Mean_lat_error_deg": float(np.mean(lat_errors_deg)),
        "Mean_lon_error_deg": float(np.mean(lon_errors_deg)),
    }


def coordinate_wise_mae_km(lat_pred, lon_pred, lat_true, lon_true):
    """
    Compute coordinate-wise MAE in approximate kilometers.
    Uses 111.32 km/degree for latitude and longitude-dependent scaling for longitude.

    Args:
        lat_pred, lon_pred: Predicted coordinates.
        lat_true, lon_true: True coordinates.

    Returns:
        Tuple of (mae_lat_km, mae_lon_km).
    """
    lat_errors_deg = np.abs(np.asarray(lat_pred) - np.asarray(lat_true))
    lon_errors_deg = np.abs(np.asarray(lon_pred) - np.asarray(lon_true))

    lat_km_per_deg = 111.32
    mean_lat = np.radians(np.mean([lat_true, lat_pred]))
    lon_km_per_deg = 111.32 * np.cos(mean_lat)

    mae_lat_km = float(np.mean(lat_errors_deg * lat_km_per_deg))
    mae_lon_km = float(np.mean(lon_errors_deg * lon_km_per_deg))

    return mae_lat_km, mae_lon_km
