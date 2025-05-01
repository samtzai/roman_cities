import os

import joblib  # Import joblib for saving models
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.platypus import Image
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score # Import MAE calculation
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from xgboost import XGBRegressor  # Import XGBoost Regressor

from .plot_coordinates import plot_roman_cities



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


def wrap_text(text, max_width, font_size, font_name="Helvetica"):
    """
    Wraps text to fit within a specified width.

    Args:
        text (str): The text to wrap.
        max_width (int): The maximum width in points.
        font_size (int): The font size in points.
        font_name (str): The font name.

    Returns:
        list: A list of wrapped lines.
    """
    from reportlab.pdfbase.pdfmetrics import stringWidth

    words = text.split()
    lines = []
    current_line = []

    for word in words:
        test_line = " ".join(current_line + [word])
        line_width = stringWidth(test_line, font_name, font_size)
        if line_width <= max_width:
            current_line.append(word)
        else:
            lines.append(" ".join(current_line))
            current_line = [word]

    if current_line:
        lines.append(" ".join(current_line))

    return lines

def generate_pdf_report(
    output_dir,
    report_filename="model_results_report.pdf",
    regression_plots=None,
    map_plots=None,
    mae_r2_scores=None,
):
    """
    Generates a PDF report summarizing the results of the models.

    Args:
        output_dir (str): Directory where the report will be saved.
        report_filename (str): Name of the PDF report file. Default is "model_results_report.pdf".
        regression_plots (dict): Dictionary containing paths to regression plots for each model.
                                 Example: {"1st Degree Polynomial": "out/roman_cities_regression_1degree.png", ...}
        map_plots (dict): Dictionary containing paths to map plots for each model.
                          Example: {"1st Degree Polynomial": "out/roman_cities_map_1degree.png", ...}
        mae_r2_scores (dict): Dictionary containing MAE and R² scores for each model.
                              Example: {"1st Degree Polynomial": {"MAE_Lat": 0.12, "R2_Lat": 0.95, ...}, ...}

    Returns:
        str: Path to the generated PDF report.
    """
    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Path to save the PDF report
    report_path = os.path.join(output_dir, report_filename)

    # Create a canvas for the PDF
    c = canvas.Canvas(report_path, pagesize=letter)
    width, height = letter

    # Title
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 50, "Model Results Report")

    # Adding summary:

    overview_text = (
        "Roman cities and roads, once correctly identified, can be appropriately conserved, "
        "ensuring the preservation of invaluable historical and cultural heritage. The correct "
        "identification of Roman transport routes will also vindicate the accuracy of recent studies "
        "on the network of Roman transport infrastructure, shedding light on its connectivity, "
        "functionality, and impact on ancient societies.\n\n"
        "With this aim in mind, this project presents a set of methods to estimate the modern locations "
        "of ancient Roman cities. These methods rely on regression models that map ancient Ptolemaic "
        "coordinates of cities to their modern counterparts, using already known Roman cities as reference points. "
        "This approach not only aids in the conservation of Roman cities and roads but also provides researchers "
        "with a powerful tool to estimate the locations of unknown cities, further enriching our understanding of Roman history."
    )

    wrapped_text = wrap_text(overview_text, max_width=500, font_size=12)

    c.setFont("Helvetica", 12)
    text_object = c.beginText(50, height - 100)
    text_object.setFont("Helvetica", 12)
    y_position = height - 100
    line_height = 14
    for line in wrapped_text:
        c.drawString(50, y_position, line)
        y_position -= line_height
    c.drawText(text_object)

    # Add a page break
    c.showPage()

    # Add a summary for each model
    y_position = height - 100
    for model_name in regression_plots.keys():
        # Add model name
        c.setFont("Helvetica-Bold", 14)
        c.drawString(50, y_position, f"Model: {model_name}")
        y_position -= 20

        # Add MAE and R² scores
        if mae_r2_scores and model_name in mae_r2_scores:
            scores = mae_r2_scores[model_name]
            c.setFont("Helvetica", 12)
            c.drawString(
                70,
                y_position,
                f"Latitude - MAE: {scores['MAE_Lat']:.2f}, R²: {scores['R2_Lat']:.2f}",
            )
            y_position -= 15
            c.drawString(
                70,
                y_position,
                f"Longitude - MAE: {scores['MAE_Lon']:.2f}, R²: {scores['R2_Lon']:.2f}",
            )
            y_position -= 20

        # Add regression plot
        if regression_plots and model_name in regression_plots:
            plot_path = regression_plots[model_name]
            if os.path.exists(plot_path):
                try:
                    img = Image(plot_path, width=400, height=300)
                    img.drawOn(c, 50, y_position - 300)
                    y_position -= 320
                except Exception as e:
                    c.setFont("Helvetica", 10)
                    c.drawString(70, y_position, f"Error loading regression plot: {e}")
                    y_position -= 20

        # Add map plot
        if map_plots and model_name in map_plots:
            map_path = map_plots[model_name]
            if os.path.exists(map_path):
                try:
                    img = Image(map_path, width=400, height=300)
                    img.drawOn(c, 50, y_position - 300)
                    y_position -= 320
                except Exception as e:
                    c.setFont("Helvetica", 10)
                    c.drawString(70, y_position, f"Error loading map plot: {e}")
                    y_position -= 20

        # Add a page break if space is insufficient
        if y_position < 100:
            c.showPage()
            y_position = height - 50

    # Generate separate barplots for latitude and longitude metrics in subplots
    if mae_r2_scores:
        models = list(mae_r2_scores.keys())
        mae_lat = [mae_r2_scores[model]["MAE_Lat"] for model in models]
        mae_lon = [mae_r2_scores[model]["MAE_Lon"] for model in models]
        r2_lat = [mae_r2_scores[model]["R2_Lat"] for model in models]
        r2_lon = [mae_r2_scores[model]["R2_Lon"] for model in models]

        # Create a figure with 2x2 subplots
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Latitude R² subplot
        axes[0, 0].bar(models, r2_lat, color="green", alpha=0.7)
        axes[0, 0].set_title("Latitude R²")
        axes[0, 0].set_ylabel("R² Scores")
        axes[0, 0].tick_params(axis="x", rotation=45)
        axes[0, 0].set_ylim(min(r2_lat) - 0.05, 1.0)  # Adjust y-axis range

        # Latitude MAE subplot
        axes[0, 1].bar(models, mae_lat, color="blue", alpha=0.7)
        axes[0, 1].set_title("Latitude MAE")
        axes[0, 1].set_ylabel("MAE Scores")
        axes[0, 1].tick_params(axis="x", rotation=45)

        # Longitude R² subplot
        axes[1, 0].bar(models, r2_lon, color="green", alpha=0.7)
        axes[1, 0].set_title("Longitude R²")
        axes[1, 0].set_ylabel("R² Scores")
        axes[1, 0].tick_params(axis="x", rotation=45)
        axes[1, 0].set_ylim(min(r2_lon) - 0.05, 1.0)  # Adjust y-axis range

        # Longitude MAE subplot
        axes[1, 1].bar(models, mae_lon, color="blue", alpha=0.7)
        axes[1, 1].set_title("Longitude MAE")
        axes[1, 1].set_ylabel("MAE Scores")
        axes[1, 1].tick_params(axis="x", rotation=45)

        # Adjust layout and save the figure
        plt.tight_layout()
        metrics_barplot_path = os.path.join(output_dir, "metrics_comparison.png")
        plt.savefig(metrics_barplot_path, dpi=300, bbox_inches="tight")
        plt.close()

        # Add the combined barplot to the PDF
        if os.path.exists(metrics_barplot_path):
            c.showPage()
            c.drawImage(metrics_barplot_path, 50, height - 400, width=500, height=300)

    # Save the PDF
    c.save()

    return report_path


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

    #Plot the original coordinates
        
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

    # save df with corrected coordinates
    df.to_excel("out/roman_cities_corrected_coordinates.xlsx", index=False)

    # Generate PDF report
    report_path = generate_pdf_report(
        output_dir="out",
        report_filename="model_results_report.pdf",
        regression_plots=regression_plots,
        map_plots=map_plots,
        mae_r2_scores=mae_r2_scores,
    )
    print(f"PDF report generated at {report_path}")
