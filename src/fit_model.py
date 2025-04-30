import os

import joblib  # Import joblib for saving models
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error  # Import MAE calculation
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from xgboost import XGBRegressor  # Import XGBoost Regressor

from .plot_coordinates import plot_roman_cities


def fit_polynomial_model(
    filename,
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
    df = pd.read_excel(filename)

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
    filename,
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
    df = pd.read_excel(filename)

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
    filename,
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
    df = pd.read_excel(filename)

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


def add_corrected_coordinates_and_plot(
    filename,
    ptolemy_lat_col,
    ptolemy_lon_col,
    modern_lat_col,
    modern_lon_col,
    model_tuple,
    corrected_lat_col="Corrected_Lat",
    corrected_lon_col="Corrected_Lon",
    model_name="Model",
    output_path=None,
):
    """
    Adds corrected coordinates to the DataFrame and plots regression and residual plots.

    Args:
        filename (str): Path to the Excel file containing the data.
        ptolemy_lat_col (str): Column name for Ptolemaic latitude.
        ptolemy_lon_col (str): Column name for Ptolemaic longitude.
        modern_lat_col (str): Column name for modern latitude.
        modern_lon_col (str): Column name for modern longitude.
        model_tuple (tuple): Tuple containing the latitude and longitude models.
        corrected_lat_col (str): Column name for corrected latitude. Default is "Corrected_Lat".
        corrected_lon_col (str): Column name for corrected longitude. Default is "Corrected_Lon".
        model_name (str): Name of the model used for the transformation. Default is "Model".
        output_path (str): Path to save the regression plot. If None, the plot is shown.

    Returns:
        DataFrame: Updated DataFrame with corrected coordinates.
    """
    # Load the data
    df = pd.read_excel(filename)
    lat_model, lon_model = model_tuple

    # Extract Ptolemaic coordinates
    X = df[[ptolemy_lat_col, ptolemy_lon_col]].values

    # Predict corrected coordinates
    df[corrected_lat_col] = lat_model.predict(X)
    df[corrected_lon_col] = lon_model.predict(X)

    # Calculate residuals
    df["Residual_Lat"] = df[modern_lat_col] - df[corrected_lat_col]
    df["Residual_Lon"] = df[modern_lon_col] - df[corrected_lon_col]

    # Calculate R² scores
    r2_lat = lat_model.score(X, df[modern_lat_col])
    r2_lon = lon_model.score(X, df[modern_lon_col])

    # Calculate MAE
    mae_lat = mean_absolute_error(df[modern_lat_col], df[corrected_lat_col])
    mae_lon = mean_absolute_error(df[modern_lon_col], df[corrected_lon_col])

    # Plot regression and residual plots
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))

    # Latitude regression plot
    axes[0, 0].scatter(df[modern_lat_col], df[corrected_lat_col], alpha=0.7, color="blue")
    axes[0, 0].plot(
        [df[modern_lat_col].min(), df[modern_lat_col].max()],
        [df[modern_lat_col].min(), df[modern_lat_col].max()],
        color="red",
        linestyle="--",
    )
    axes[0, 0].set_title(f"{model_name} Latitude Regression (R²={r2_lat:.2f}, MAE={mae_lat:.2f})")
    axes[0, 0].set_xlabel("Actual Modern Latitude")
    axes[0, 0].set_ylabel("Predicted Modern Latitude")

    # Longitude regression plot
    axes[0, 1].scatter(df[modern_lon_col], df[corrected_lon_col], alpha=0.7, color="green")
    axes[0, 1].plot(
        [df[modern_lon_col].min(), df[modern_lon_col].max()],
        [df[modern_lon_col].min(), df[modern_lon_col].max()],
        color="red",
        linestyle="--",
    )
    axes[0, 1].set_title(f"{model_name} Longitude Regression (R²={r2_lon:.2f}, MAE={mae_lon:.2f})")
    axes[0, 1].set_xlabel("Actual Modern Longitude")
    axes[0, 1].set_ylabel("Predicted Modern Longitude")

    # Latitude residual plot
    axes[1, 0].scatter(df[modern_lat_col], df["Residual_Lat"], alpha=0.7, color="purple")
    axes[1, 0].axhline(0, color="red", linestyle="--")
    axes[1, 0].set_title(f"{model_name} Latitude Residuals")
    axes[1, 0].set_xlabel("Actual Modern Latitude")
    axes[1, 0].set_ylabel("Residuals (Modern - Predicted)")

    # Longitude residual plot
    axes[1, 1].scatter(df[modern_lon_col], df["Residual_Lon"], alpha=0.7, color="orange")
    axes[1, 1].axhline(0, color="red", linestyle="--")
    axes[1, 1].set_title(f"{model_name} Longitude Residuals")
    axes[1, 1].set_xlabel("Actual Modern Longitude")
    axes[1, 1].set_ylabel("Residuals (Modern - Predicted)")

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()

    return df


if __name__ == "__main__":
    file_path = "data/roman_cities.xlsx"  # Replace with your file path
    os.makedirs("out", exist_ok=True)

    # Fit models
    model_tuple_1degree = fit_polynomial_model(
        filename=file_path,
        ptolemy_lat_col="Ptolemy_Lat",
        ptolemy_lon_col="Ptolemy_Lon",
        modern_lat_col="Modern_Lat",
        modern_lon_col="Modern_Lon",
        degree=1,
        output_path="out/1degree",
    )
    model_tuple_2degree = fit_polynomial_model(
        filename=file_path,
        ptolemy_lat_col="Ptolemy_Lat",
        ptolemy_lon_col="Ptolemy_Lon",
        modern_lat_col="Modern_Lat",
        modern_lon_col="Modern_Lon",
        degree=2,
        output_path="out/2degree",
    )
    model_tuple_rf = fit_random_forest_model(
        filename=file_path,
        ptolemy_lat_col="Ptolemy_Lat",
        ptolemy_lon_col="Ptolemy_Lon",
        modern_lat_col="Modern_Lat",
        modern_lon_col="Modern_Lon",
        n_estimators=100,
        random_state=42,
        output_path="out/rf",
    )
    model_tuple_xgb = fit_xgboost_model(
        filename=file_path,
        ptolemy_lat_col="Ptolemy_Lat",
        ptolemy_lon_col="Ptolemy_Lon",
        modern_lat_col="Modern_Lat",
        modern_lon_col="Modern_Lon",
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42,
        output_path="out/xgb",
    )

    # Add corrected coordinates and plot regression per model
    df_1degree = add_corrected_coordinates_and_plot(
        filename=file_path,
        ptolemy_lat_col="Ptolemy_Lat",
        ptolemy_lon_col="Ptolemy_Lon",
        modern_lat_col="Modern_Lat",
        modern_lon_col="Modern_Lon",
        model_tuple=model_tuple_1degree,
        corrected_lat_col="Corrected_Lat_1degree",
        corrected_lon_col="Corrected_Lon_1degree",
        model_name="1st Degree Polynomial",
        output_path="out/roman_cities_regression_1degree.png",
    )

    df_2degree = add_corrected_coordinates_and_plot(
        filename=file_path,
        ptolemy_lat_col="Ptolemy_Lat",
        ptolemy_lon_col="Ptolemy_Lon",
        modern_lat_col="Modern_Lat",
        modern_lon_col="Modern_Lon",
        model_tuple=model_tuple_2degree,
        corrected_lat_col="Corrected_Lat_2degree",
        corrected_lon_col="Corrected_Lon_2degree",
        model_name="2nd Degree Polynomial",
        output_path="out/roman_cities_regression_2degree.png",
    )

    df_rf = add_corrected_coordinates_and_plot(
        filename=file_path,
        ptolemy_lat_col="Ptolemy_Lat",
        ptolemy_lon_col="Ptolemy_Lon",
        modern_lat_col="Modern_Lat",
        modern_lon_col="Modern_Lon",
        model_tuple=model_tuple_rf,
        corrected_lat_col="Corrected_Lat_RF",
        corrected_lon_col="Corrected_Lon_RF",
        model_name="Random Forest",
        output_path="out/roman_cities_regression_rf.png",
    )

    df_xgb = add_corrected_coordinates_and_plot(
        filename=file_path,
        ptolemy_lat_col="Ptolemy_Lat",
        ptolemy_lon_col="Ptolemy_Lon",
        modern_lat_col="Modern_Lat",
        modern_lon_col="Modern_Lon",
        model_tuple=model_tuple_xgb,
        corrected_lat_col="Corrected_Lat_XGB",
        corrected_lon_col="Corrected_Lon_XGB",
        model_name="XGBoost",
        output_path="out/roman_cities_regression_xgb.png",
    )

    # Save the DataFrames with corrected coordinates in a single one as excel file
    combined_df_path = "out/roman_cities_corrected_coordinates.xlsx"
    df_all = pd.concat([df_1degree, df_2degree, df_rf, df_xgb], axis=1)
    df_all.to_excel(combined_df_path, index=False)
    print("Corrected coordinates saved to out/roman_cities_corrected_coordinates.xlsx")

    # Plot the original and corrected coordinates
    plot_roman_cities(
        combined_df_path,
        output_path="out/roman_cities_plot.png",
        modern_lat_col="Modern_Lat",
        modern_lon_col="Modern_Lon",
        ptolemy_lat_col="Ptolemy_Lat",
        ptolemy_lon_col="Ptolemy_Lon",
        city_col="City",
        model_name="Original",
    )
    plot_roman_cities(
        combined_df_path,
        output_path="out/roman_cities_plot_1degree.png",
        modern_lat_col="Modern_Lat",
        modern_lon_col="Modern_Lon",
        ptolemy_lat_col="Corrected_Lat_1degree",
        ptolemy_lon_col="Corrected_Lon_1degree",
        city_col="City",
        model_name="1st Degree Polynomial",
    )
    plot_roman_cities(
        combined_df_path,
        output_path="out/roman_cities_plot_2degree.png",
        modern_lat_col="Modern_Lat",
        modern_lon_col="Modern_Lon",
        ptolemy_lat_col="Corrected_Lat_2degree",
        ptolemy_lon_col="Corrected_Lon_2degree",
        city_col="City",
        model_name="2nd Degree Polynomial",
    )
    plot_roman_cities(
        combined_df_path,
        output_path="out/roman_cities_plot_rf.png",
        modern_lat_col="Modern_Lat",
        modern_lon_col="Modern_Lon",
        ptolemy_lat_col="Corrected_Lat_RF",
        ptolemy_lon_col="Corrected_Lon_RF",
        city_col="City",
        model_name="Random Forest",
    )
    plot_roman_cities(
        combined_df_path,
        output_path="out/roman_cities_plot_xgb.png",
        modern_lat_col="Modern_Lat",
        modern_lon_col="Modern_Lon",
        ptolemy_lat_col="Corrected_Lat_XGB",
        ptolemy_lon_col="Corrected_Lon_XGB",
        city_col="City",
        model_name="XGBoost",
    )

    print("Plots saved to out/roman_cities_plot_*.png")
    print("Regression plots saved to out/roman_cities_regression_*.png")
