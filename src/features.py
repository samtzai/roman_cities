"""
Feature engineering for Roman Cities coordinate prediction.
Adds geographic and topological features beyond raw Ptolemaic coordinates.
"""

import os
import warnings

import numpy as np
import pandas as pd
import requests
from scipy.spatial.distance import cdist

try:
    import rasterio
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False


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


def add_elevation_features(df, lon_col, lat_col, srtm_cache_dir=None, use_real_dem=True):
    """
    Add elevation features using SRTM DEM data.

    Downloads and caches SRTM 30m tiles if not present. Falls back to
    a simplified regional model if DEM download fails.

    Args:
        df: DataFrame with coordinate columns (modern coordinates expected).
        lon_col: Longitude column (modern).
        lat_col: Latitude column (modern).
        srtm_cache_dir: Directory to cache downloaded DEM tiles.
        use_real_dem: Whether to attempt real SRTM download.

    Returns:
        DataFrame with 'elevation_m' column.
    """
    if use_real_dem and HAS_RASTERIO:
        try:
            elevations = _get_srtm_elevations(
                df[lon_col].values, df[lat_col].values, cache_dir=srtm_cache_dir,
            )
            if elevations is not None:
                df = df.copy()
                df["elevation_m"] = elevations
                return df
        except Exception as e:
            warnings.warn(f"SRTM DEM lookup failed: {e}. Falling back to regional model.")

    return _add_regional_elevation_proxy(df, lon_col, lat_col)


def _get_srtm_elevations(lons, lats, cache_dir=None):
    """
    Retrieve elevation values from SRTM DEM tiles.

    Uses the OpenTopography API to download SRTM GL1 30m tiles.

    Args:
        lons: Array of longitudes.
        lats: Array of latitudes.
        cache_dir: Directory to cache DEM tiles.

    Returns:
        Array of elevation values in meters, or None if unavailable.
    """
    if cache_dir is None:
        cache_dir = os.path.join(os.path.dirname(__file__), "..", "data", "srtm_cache")

    os.makedirs(cache_dir, exist_ok=True)

    lons = np.asarray(lons)
    lats = np.asarray(lats)

    min_lon, max_lon = np.floor(lons.min()), np.ceil(lons.max())
    min_lat, max_lat = np.floor(lats.min()), np.ceil(lats.max())

    tile_files = []
    for lon_tile in range(int(min_lon), int(max_lon)):
        for lat_tile in range(int(min_lat), int(max_lat)):
            tile_filename = f"N{lat_tile:02d}W{abs(lon_tile):03d}.tif" if lon_tile < 0 else f"N{lat_tile:02d}E{lon_tile:03d}.tif"
            if lon_tile < 0:
                lon_str = f"W{abs(lon_tile):03d}"
            else:
                lon_str = f"E{lon_tile:03d}"
            lat_str = f"N{lat_tile:02d}" if lat_tile >= 0 else f"S{abs(lat_tile):02d}"
            tile_filename = f"{lat_str}{lon_str}.tif"
            tile_path = os.path.join(cache_dir, tile_filename)
            tile_files.append((lon_tile, lat_tile, tile_path))

    base_url = "https://s3.amazonaws.com/sgm-tiles/tiles"

    for lon_tile, lat_tile, tile_path in tile_files:
        if not os.path.exists(tile_path):
            if lon_tile < 0:
                lon_str = f"W{abs(lon_tile):03d}"
            else:
                lon_str = f"E{lon_tile:03d}"
            lat_str = f"N{lat_tile:02d}" if lat_tile >= 0 else f"S{abs(lat_tile):02d}"

            filename = f"{lat_str}{lon_str}.tif"
            url = f"{base_url}/{filename}"

            try:
                resp = requests.get(url, timeout=30)
                if resp.status_code == 200:
                    with open(tile_path, "wb") as f:
                        f.write(resp.content)
            except requests.RequestException:
                pass

    valid_tiles = [tp for _, _, tp in tile_files if os.path.exists(tp)]

    if not valid_tiles:
        return None

    elevations = np.full(len(lons), np.nan)

    for tile_path in valid_tiles:
        try:
            with rasterio.open(tile_path) as src:
                rows, cols = rasterio.transform.rowcol(src.transform, lons, lats)
                mask = (rows >= 0) & (rows < src.height) & (cols >= 0) & (cols < src.width)
                if not mask.any():
                    continue
                valid_rows = rows[mask]
                valid_cols = cols[mask]
                band_data = src.read(1)
                tile_elev = band_data[valid_rows, valid_cols]
                tile_elev[tile_elev == src.nodata] = np.nan
                elevations[mask] = tile_elev
        except Exception:
            continue

    nan_mask = np.isnan(elevations)
    if nan_mask.all():
        return None

    if nan_mask.any():
        median_elev = np.nanmedian(elevations)
        elevations[nan_mask] = median_elev

    return elevations


def _add_regional_elevation_proxy(df, lon_col, lat_col):
    """
    Add a simplified regional elevation model when SRTM is unavailable.

    Uses known Iberian topography: Meseta Central ~600-800m,
    Pyrenees ~1000-2000m, Cantabrian Mountains ~800-1500m,
    Guadalquivir valley ~100-300m, Ebro valley ~200-400m.

    Args:
        df: DataFrame with coordinate columns.
        lon_col: Longitude column.
        lat_col: Latitude column.

    Returns:
        DataFrame with 'elevation_m' column.
    """
    lons = df[lon_col].values
    lats = df[lat_col].values

    elevation = np.zeros(len(df))

    for i in range(len(df)):
        lon, lat = lons[i], lats[i]

        if 42.5 < lat < 43.5 and -8.5 < lon < -1.5:
            elevation[i] = 800
        elif 40.0 < lat < 42.5 and -6.0 < lon < -2.0:
            elevation[i] = 750
        elif 39.0 < lat < 40.5 and -5.0 < lon < -1.0:
            elevation[i] = 650
        elif 37.0 < lat < 39.0 and -6.5 < lon < -2.0:
            elevation[i] = 350
        elif 40.5 < lat < 42.5 and -1.0 < lon < 2.0:
            elevation[i] = 400
        elif 42.5 < lat < 43.5 and -3.0 < lon < 3.0:
            elevation[i] = 1000
        elif 37.0 < lat < 38.0 and -5.0 < lon < -2.0:
            elevation[i] = 200
        elif 43.0 < lat < 44.0 and -6.0 < lon < 3.0:
            elevation[i] = 1200
        elif 36.0 < lat < 38.0 and 10.0 < lon < 18.0:
            elevation[i] = 300
        elif 43.0 < lat < 46.0 and 0.0 < lon < 10.0:
            elevation[i] = 500
        elif 45.0 < lat < 50.0 and -5.0 < lon < 5.0:
            elevation[i] = 200
        elif 41.0 < lat < 45.0 and 8.0 < lon < 14.0:
            elevation[i] = 400
        elif 38.0 < lat < 42.0 and 12.0 < lon < 16.0:
            elevation[i] = 300
        elif 51.0 < lat < 55.0 and -5.0 < lon < 3.0:
            elevation[i] = 150
        else:
            elevation[i] = 500

    df = df.copy()
    df["elevation_m"] = elevation
    return df


def add_roman_road_distances(df, lon_col, lat_col, cache_dir=None):
    """
    Add distance to nearest known Roman road.

    Uses a simplified network of major Roman roads in the Iberian Peninsula
    based on historical records (Via Augusta, Via de la Plata, etc.).

    Args:
        df: DataFrame with coordinate columns.
        lon_col: Longitude column.
        lat_col: Latitude column.
        cache_dir: Directory to cache road network data.

    Returns:
        DataFrame with 'dist_to_roman_road_km' column.
    """
    roads = _get_iberian_roman_roads()

    points = df[[lon_col, lat_col]].values
    road_points = np.array(roads)

    distances = []
    for pt in points:
        dists = np.sqrt(np.sum((road_points - pt) ** 2, axis=1))
        min_dist_deg = np.min(dists)
        min_dist_km = min_dist_deg * 111.0
        distances.append(min_dist_km)

    df = df.copy()
    df["dist_to_roman_road_km"] = distances
    return df


def _get_iberian_roman_roads(resolution=0.25):
    """
    Generate a simplified network of major Roman roads in Hispania.

    Based on known routes:
    - Via Augusta: Gades (Cadiz) -> Corduba -> Tarraco -> Pyrenees
    - Via de la Plata: Emerita Augusta -> Asturica Augusta
    - Via Caesar Augusta: Tarraco -> Caesar Augusta -> Asturica
    - Coastal roads and secondary routes

    Returns list of (lon, lat) tuples.
    """
    roads = []

    def _interpolate(start, end, step):
        slon, slat = start
        elon, elat = end
        pts = []
        dist = np.sqrt((elon - slon) ** 2 + (elat - slat) ** 2)
        n_steps = max(int(dist / step), 2)
        for i in range(n_steps + 1):
            t = i / n_steps
            pts.append((slon + t * (elon - slon), slat + t * (elat - slat)))
        return pts

    roads.extend(_interpolate((-6.3, 36.5), (-4.8, 37.9), resolution))
    roads.extend(_interpolate((-4.8, 37.9), (-4.5, 37.9), resolution))
    roads.extend(_interpolate((-4.5, 37.9), (-2.9, 38.0), resolution))
    roads.extend(_interpolate((-2.9, 38.0), (-1.5, 39.0), resolution))
    roads.extend(_interpolate((-1.5, 39.0), (0.5, 40.5), resolution))
    roads.extend(_interpolate((0.5, 40.5), (1.2, 41.1), resolution))
    roads.extend(_interpolate((1.2, 41.1), (2.0, 41.5), resolution))
    roads.extend(_interpolate((2.0, 41.5), (3.0, 42.0), resolution))

    roads.extend(_interpolate((-6.3, 38.9), (-6.0, 39.5), resolution))
    roads.extend(_interpolate((-6.0, 39.5), (-5.7, 40.0), resolution))
    roads.extend(_interpolate((-5.7, 40.0), (-5.7, 40.5), resolution))
    roads.extend(_interpolate((-5.7, 40.5), (-5.8, 41.5), resolution))
    roads.extend(_interpolate((-5.8, 41.5), (-6.0, 42.5), resolution))

    roads.extend(_interpolate((-3.7, 40.4), (-4.5, 41.0), resolution))
    roads.extend(_interpolate((-4.5, 41.0), (-4.8, 41.6), resolution))
    roads.extend(_interpolate((-4.8, 41.6), (-3.7, 42.8), resolution))
    roads.extend(_interpolate((-3.7, 42.8), (-2.9, 42.3), resolution))

    roads.extend(_interpolate((-6.3, 38.9), (-5.0, 39.0), resolution))
    roads.extend(_interpolate((-5.0, 39.0), (-3.7, 40.4), resolution))

    roads.extend(_interpolate((-6.3, 36.5), (-6.3, 38.0), resolution))
    roads.extend(_interpolate((-6.3, 38.0), (-6.3, 38.9), resolution))

    roads.extend(_interpolate((1.2, 41.1), (0.0, 41.7), resolution))
    roads.extend(_interpolate((0.0, 41.7), (-1.0, 42.3), resolution))
    roads.extend(_interpolate((-1.0, 42.3), (-2.9, 42.3), resolution))

    return roads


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
        df = add_elevation_features(df, ptolemy_lon_col, ptolemy_lat_col,
                                    use_real_dem=config.use_real_dem)

    if config.use_roman_road_distance:
        df = add_roman_road_distances(df, ptolemy_lon_col, ptolemy_lat_col)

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

    if config.use_elevation:
        for col in ["elevation_m", "elevation_proxy_m"]:
            if col in df.columns:
                features.append(col)
                break

    if config.use_roman_road_distance and "dist_to_roman_road_km" in df.columns:
        features.append("dist_to_roman_road_km")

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
