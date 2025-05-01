import os

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score  # Import MAE calculation

from .models import fit_polynomial_model, fit_random_forest_model, fit_xgboost_model
from .plot_maps import plot_iberia_grid, plot_roman_cities
from .reports import generate_pdf_report


def add_corrected_coordinates_and_plot(
    df,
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
        tuple: Updated DataFrame, MAE and R² scores for latitude and longitude.
    """
    # Load the data
    lat_model, lon_model = model_tuple

    # Extract Ptolemaic coordinates
    X = df[[ptolemy_lat_col, ptolemy_lon_col]].values

    # Predict corrected coordinates
    if lat_model is not None and lon_model is not None:
        df[corrected_lat_col] = lat_model.predict(X)
        df[corrected_lon_col] = lon_model.predict(X)
    else:
        df[corrected_lat_col] = df[ptolemy_lat_col]
        df[corrected_lon_col] = df[ptolemy_lon_col]

    # Calculate residuals
    df["Residual_Lat"] = df[modern_lat_col] - df[corrected_lat_col]
    df["Residual_Lon"] = df[modern_lon_col] - df[corrected_lon_col]

    # Calculate R² scores
    r2_lat = r2_score(df[modern_lat_col], df[corrected_lat_col])
    r2_lon = r2_score(df[modern_lon_col], df[corrected_lon_col])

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

    return df, {"MAE_Lat": mae_lat, "R2_Lat": r2_lat, "MAE_Lon": mae_lon, "R2_Lon": r2_lon}


if __name__ == "__main__":
    file_path = "data/roman_cities.xlsx"  # Replace with your file path
    df = pd.read_excel(file_path)
    os.makedirs("out", exist_ok=True)

    # Fit models
    model_tuple_1degree = fit_polynomial_model(
        df,
        ptolemy_lat_col="Ptolemy_Lat",
        ptolemy_lon_col="Ptolemy_Lon",
        modern_lat_col="Modern_Lat",
        modern_lon_col="Modern_Lon",
        degree=1,
        output_path="out/1degree",
    )
    model_tuple_2degree = fit_polynomial_model(
        df,
        ptolemy_lat_col="Ptolemy_Lat",
        ptolemy_lon_col="Ptolemy_Lon",
        modern_lat_col="Modern_Lat",
        modern_lon_col="Modern_Lon",
        degree=2,
        output_path="out/2degree",
    )
    model_tuple_rf = fit_random_forest_model(
        df,
        ptolemy_lat_col="Ptolemy_Lat",
        ptolemy_lon_col="Ptolemy_Lon",
        modern_lat_col="Modern_Lat",
        modern_lon_col="Modern_Lon",
        n_estimators=100,
        random_state=42,
        output_path="out/rf",
    )
    model_tuple_xgb = fit_xgboost_model(
        df,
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
    regression_plots = {}
    mae_r2_scores = {}
    map_plots = {}

    # Plot the original coordinates

    df_, scores = add_corrected_coordinates_and_plot(
        df,
        ptolemy_lat_col="Ptolemy_Lat",
        ptolemy_lon_col="Ptolemy_Lon",
        modern_lat_col="Modern_Lat",
        modern_lon_col="Modern_Lon",
        model_tuple=(None, None),
        corrected_lat_col="Corrected_Lat_Original",
        corrected_lon_col="Corrected_Lon_Original",
        model_name="Original",
        output_path="out/roman_cities_regression_original.png",
    )
    regression_plots["Original"] = "out/roman_cities_regression_original.png"
    map_plots["Original"] = "out/roman_cities_map_Original.png"
    mae_r2_scores["Original"] = scores
    plot_roman_cities(
        df,
        output_path=map_plots["Original"],
        modern_lat_col="Modern_Lat",
        modern_lon_col="Modern_Lon",
        ptolemy_lat_col="Corrected_Lat_Original",
        ptolemy_lon_col="Corrected_Lon_Original",
        city_col="City",
        model_name="Original",
    )

    # Fit and plot for each model
    df, scores = add_corrected_coordinates_and_plot(
        df,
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
    regression_plots["1st Degree Polynomial"] = "out/roman_cities_regression_1degree.png"
    map_plots["1st Degree Polynomial"] = "out/roman_cities_map_1degree.png"
    mae_r2_scores["1st Degree Polynomial"] = scores
    plot_roman_cities(
        df,
        output_path=map_plots["1st Degree Polynomial"],
        modern_lat_col="Modern_Lat",
        modern_lon_col="Modern_Lon",
        ptolemy_lat_col="Corrected_Lat_1degree",
        ptolemy_lon_col="Corrected_Lon_1degree",
        city_col="City",
        model_name="1st Degree Polynomial",
    )

    df, scores = add_corrected_coordinates_and_plot(
        df,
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
    regression_plots["2nd Degree Polynomial"] = "out/roman_cities_regression_2degree.png"
    map_plots["2nd Degree Polynomial"] = "out/roman_cities_map_2degree.png"
    mae_r2_scores["2nd Degree Polynomial"] = scores
    plot_roman_cities(
        df,
        output_path=map_plots["2nd Degree Polynomial"],
        modern_lat_col="Modern_Lat",
        modern_lon_col="Modern_Lon",
        ptolemy_lat_col="Corrected_Lat_2degree",
        ptolemy_lon_col="Corrected_Lon_2degree",
        city_col="City",
        model_name="2nd Degree Polynomial",
    )

    df, scores = add_corrected_coordinates_and_plot(
        df,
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
    regression_plots["Random Forest"] = "out/roman_cities_regression_rf.png"
    map_plots["Random Forest"] = "out/roman_cities_map_rf.png"
    mae_r2_scores["Random Forest"] = scores
    plot_roman_cities(
        df,
        output_path=map_plots["Random Forest"],
        modern_lat_col="Modern_Lat",
        modern_lon_col="Modern_Lon",
        ptolemy_lat_col="Corrected_Lat_RF",
        ptolemy_lon_col="Corrected_Lon_RF",
        city_col="City",
        model_name="Random Forest",
    )

    df, scores = add_corrected_coordinates_and_plot(
        df,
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
    regression_plots["XGBoost"] = "out/roman_cities_regression_xgb.png"
    map_plots["XGBoost"] = "out/roman_cities_map_xgb.png"
    mae_r2_scores["XGBoost"] = scores
    plot_roman_cities(
        df,
        output_path=map_plots["XGBoost"],
        modern_lat_col="Modern_Lat",
        modern_lon_col="Modern_Lon",
        ptolemy_lat_col="Corrected_Lat_XGB",
        ptolemy_lon_col="Corrected_Lon_XGB",
        city_col="City",
        model_name="XGBoost",
    )

    # Generate Iberian grid maps for each model
    grid_plots = {}
    for model_name, model_tuple in [
        ("1st Degree Polynomial", model_tuple_1degree),
        ("2nd Degree Polynomial", model_tuple_2degree),
        ("Random Forest", model_tuple_rf),
        ("XGBoost", model_tuple_xgb),
    ]:
        grid_output_path = f"out/iberia_grid_{model_name.replace(' ', '_').lower()}.png"
        plot_iberia_grid(
            df,
            model_lat=model_tuple[0],
            model_lon=model_tuple[1],
            output_path=grid_output_path,
            model_name=model_name,
        )
        grid_plots[model_name] = grid_output_path

    # save df with corrected coordinates
    df.to_excel("out/roman_cities_corrected_coordinates.xlsx", index=False)

    # Generate PDF report with grid plots included
    report_path = generate_pdf_report(
        output_dir="out",
        report_filename="model_results_report.pdf",
        regression_plots=regression_plots,
        map_plots=map_plots,
        grid_plots=grid_plots,  # Pass the grid plots here
        mae_r2_scores=mae_r2_scores,
    )
    print(f"PDF report generated at {report_path}")
