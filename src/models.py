import joblib  # Import joblib for saving models
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from xgboost import XGBRegressor  # Import XGBoost Regressor


def fit_polynomial_model(
    df,
    ptolemy_lat_col,
    ptolemy_lon_col,
    modern_lat_col,
    modern_lon_col,
    degree=2,
    output_path=None,
):
    """
    Fits a polynomial regression model to transform Ptolemaic coordinates into modern coordinates.

    Args:
        filename (str): Path to the Excel file containing the data.
        ptolemy_lat_col (str): Column name for Ptolemaic latitude.
        ptolemy_lon_col (str): Column name for Ptolemaic longitude.
        modern_lat_col (str): Column name for modern latitude.
        modern_lon_col (str): Column name for modern longitude.
        degree (int): Degree of the polynomial to fit. Default is 2.
        output_path (str): Path to save the fitted models. If None, models are not saved.

    Returns:
        tuple: Two scikit-learn pipelines, one for latitude and one for longitude.
    """
    # Load the data
    # df = pd.read_excel(filename)

    # Extract Ptolemaic and modern coordinates
    X = df[[ptolemy_lat_col, ptolemy_lon_col]].values
    y_lat = df[modern_lat_col].values
    y_lon = df[modern_lon_col].values

    # Create polynomial regression pipelines
    lat_model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
    lon_model = make_pipeline(PolynomialFeatures(degree), LinearRegression())

    # Fit the models
    lat_model.fit(X, y_lat)
    lon_model.fit(X, y_lon)

    # Save the models if output_path is provided
    if output_path:
        joblib.dump(lat_model, f"{output_path}_lat_model.pkl")
        joblib.dump(lon_model, f"{output_path}_lon_model.pkl")

    return lat_model, lon_model


def fit_random_forest_model(
    df,
    ptolemy_lat_col,
    ptolemy_lon_col,
    modern_lat_col,
    modern_lon_col,
    n_estimators=100,
    random_state=42,
    output_path=None,
):
    """
    Fits a Random Forest model to transform Ptolemaic coordinates into modern coordinates.

    Args:
        filename (str): Path to the Excel file containing the data.
        ptolemy_lat_col (str): Column name for Ptolemaic latitude.
        ptolemy_lon_col (str): Column name for Ptolemaic longitude.
        modern_lat_col (str): Column name for modern latitude.
        modern_lon_col (str): Column name for modern longitude.
        n_estimators (int): Number of trees in the random forest. Default is 100.
        random_state (int): Random seed for reproducibility. Default is 42.
        output_path (str): Path to save the fitted models. If None, models are not saved.

    Returns:
        tuple: Two Random Forest models, one for latitude and one for longitude.
    """
    # Load the data
    # df = pd.read_excel(filename)

    # Extract Ptolemaic and modern coordinates
    X = df[[ptolemy_lat_col, ptolemy_lon_col]].values
    y_lat = df[modern_lat_col].values
    y_lon = df[modern_lon_col].values

    # Create and fit Random Forest models
    lat_model = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state)
    lon_model = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state)

    lat_model.fit(X, y_lat)
    lon_model.fit(X, y_lon)

    # Save the models if output_path is provided
    if output_path:
        joblib.dump(lat_model, f"{output_path}_lat_model.pkl")
        joblib.dump(lon_model, f"{output_path}_lon_model.pkl")

    return lat_model, lon_model


def fit_xgboost_model(
    df,
    ptolemy_lat_col,
    ptolemy_lon_col,
    modern_lat_col,
    modern_lon_col,
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42,
    output_path=None,
):
    """
    Fits an XGBoost model to transform Ptolemaic coordinates into modern coordinates.

    Args:
        filename (str): Path to the Excel file containing the data.
        ptolemy_lat_col (str): Column name for Ptolemaic latitude.
        ptolemy_lon_col (str): Column name for Ptolemaic longitude.
        modern_lat_col (str): Column name for modern latitude.
        modern_lon_col (str): Column name for modern longitude.
        n_estimators (int): Number of boosting rounds. Default is 100.
        learning_rate (float): Learning rate for the model. Default is 0.1.
        max_depth (int): Maximum depth of the trees. Default is 3.
        random_state (int): Random seed for reproducibility. Default is 42.
        output_path (str): Path to save the fitted models. If None, models are not saved.

    Returns:
        tuple: Two XGBoost models, one for latitude and one for longitude.
    """
    # Load the data
    # df = pd.read_excel(filename)

    # Extract Ptolemaic and modern coordinates
    X = df[[ptolemy_lat_col, ptolemy_lon_col]].values
    y_lat = df[modern_lat_col].values
    y_lon = df[modern_lon_col].values

    # Create and fit XGBoost models
    lat_model = XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        random_state=random_state,
    )
    lon_model = XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        random_state=random_state,
    )

    lat_model.fit(X, y_lat)
    lon_model.fit(X, y_lon)

    # Save the models if output_path is provided
    if output_path:
        joblib.dump(lat_model, f"{output_path}_lat_model.pkl")
        joblib.dump(lon_model, f"{output_path}_lon_model.pkl")

    return lat_model, lon_model
