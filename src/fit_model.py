import os

import pandas as pd

from .models import (add_corrected_coordinates_and_plot, fit_polynomial_model,
                     fit_random_forest_model, fit_spline_model,
                     fit_xgboost_model)
from .plot_maps import plot_iberia_grid, plot_roman_cities
from .reports import generate_pdf_report


def fit_and_plot_model(
    df, model_name, model_tuple, corrected_lat_col, corrected_lon_col, output_prefix
):
    """Fits a model, adds corrected coordinates, and generates plots."""
    regression_plot_path = f"{output_prefix}_regression.png"
    map_plot_path = f"{output_prefix}_map.png"

    df, scores = add_corrected_coordinates_and_plot(
        df,
        ptolemy_lat_col="Ptolemy_Lat",
        ptolemy_lon_col="Ptolemy_Lon",
        modern_lat_col="Modern_Lat",
        modern_lon_col="Modern_Lon",
        model_tuple=model_tuple,
        corrected_lat_col=corrected_lat_col,
        corrected_lon_col=corrected_lon_col,
        model_name=model_name,
        output_path=regression_plot_path,
    )

    plot_roman_cities(
        df,
        output_path=map_plot_path,
        modern_lat_col="Modern_Lat",
        modern_lon_col="Modern_Lon",
        ptolemy_lat_col=corrected_lat_col,
        ptolemy_lon_col=corrected_lon_col,
        city_col="City",
        model_name=model_name,
    )

    # Generate error heatmap paths based on the map plot path
    base_path = map_plot_path.rsplit('.', 1)[0]  # Remove file extension
    lat_heatmap_path = f"{base_path}_lat_error_heatmap.png"
    lon_heatmap_path = f"{base_path}_lon_error_heatmap.png"
    
    error_heatmaps = {
        'lat': lat_heatmap_path,
        'lon': lon_heatmap_path
    }

    return df, scores, regression_plot_path, map_plot_path, error_heatmaps


def generate_grid_plots(df, models, output_dir):
    """Generates Iberian grid maps for each model."""
    grid_plots = {}
    for model_name, model_tuple in models.items():
        grid_output_path = f"{output_dir}/iberia_grid_{model_name.replace(' ', '_').lower()}.png"
        plot_iberia_grid(
            df,
            model_lat=model_tuple[0],
            model_lon=model_tuple[1],
            output_path=grid_output_path,
            model_name=model_name,
        )
        grid_plots[model_name] = grid_output_path
    return grid_plots


def run_model_analysis(input_file, output_dir):
    """
    Run complete model analysis pipeline.
    
    Args:
        input_file (str): Path to the input Excel file with Roman cities data
        output_dir (str): Directory where output files will be saved
    
    Returns:
        str: Path to the generated PDF report
    """
    # Load data
    df = pd.read_excel(input_file)
    os.makedirs(output_dir, exist_ok=True)

    # Fit models
    models = {
        "1st Degree Polynomial": fit_polynomial_model(
            df,
            ptolemy_lat_col="Ptolemy_Lat",
            ptolemy_lon_col="Ptolemy_Lon",
            modern_lat_col="Modern_Lat",
            modern_lon_col="Modern_Lon",
            degree=1,
            output_path=f"{output_dir}/1degree",
        ),
        "2nd Degree Polynomial": fit_polynomial_model(
            df,
            ptolemy_lat_col="Ptolemy_Lat",
            ptolemy_lon_col="Ptolemy_Lon",
            modern_lat_col="Modern_Lat",
            modern_lon_col="Modern_Lon",
            degree=2,
            output_path=f"{output_dir}/2degree",
        ),
        "3nd Degree Polynomial": fit_polynomial_model(
            df,
            ptolemy_lat_col="Ptolemy_Lat",
            ptolemy_lon_col="Ptolemy_Lon",
            modern_lat_col="Modern_Lat",
            modern_lon_col="Modern_Lon",
            degree=3,
            output_path=f"{output_dir}/3degree",
        ),
        "Random Forest": fit_random_forest_model(
            df,
            ptolemy_lat_col="Ptolemy_Lat",
            ptolemy_lon_col="Ptolemy_Lon",
            modern_lat_col="Modern_Lat",
            modern_lon_col="Modern_Lon",
            n_estimators=100,
            random_state=42,
            output_path=f"{output_dir}/rf",
        ),
        "XGBoost": fit_xgboost_model(
            df,
            ptolemy_lat_col="Ptolemy_Lat",
            ptolemy_lon_col="Ptolemy_Lon",
            modern_lat_col="Modern_Lat",
            modern_lon_col="Modern_Lon",
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=42,
            output_path=f"{output_dir}/xgb",
        ),
        "Spline": fit_spline_model(
            df,
            ptolemy_lat_col="Ptolemy_Lat",
            ptolemy_lon_col="Ptolemy_Lon",
            modern_lat_col="Modern_Lat",
            modern_lon_col="Modern_Lon",
            n_knots=5,
            degree=3,
            output_path=f"{output_dir}/spline",
        ),
    }

    # Add corrected coordinates and plot regression per model
    regression_plots = {}
    map_plots = {}
    error_heatmaps_plots = {}
    mae_r2_scores = {}

    # Original coordinates
    df, scores, regression_plot, map_plot, error_heatmaps = fit_and_plot_model(
        df,
        model_name="Original",
        model_tuple=(None, None),
        corrected_lat_col="Corrected_Lat_Original",
        corrected_lon_col="Corrected_Lon_Original",
        output_prefix=f"{output_dir}/roman_cities_original",
    )
    regression_plots["Original"] = regression_plot
    map_plots["Original"] = map_plot
    error_heatmaps_plots["Original"] = error_heatmaps
    mae_r2_scores["Original"] = scores

    # Models
    for model_name, model_tuple in models.items():
        corrected_lat_col = f"Corrected_Lat_{model_name.replace(' ', '_')}"
        corrected_lon_col = f"Corrected_Lon_{model_name.replace(' ', '_')}"
        output_prefix = f"{output_dir}/roman_cities_{model_name.replace(' ', '_').lower()}"

        df, scores, regression_plot, map_plot, error_heatmaps = fit_and_plot_model(
            df,
            model_name=model_name,
            model_tuple=model_tuple,
            corrected_lat_col=corrected_lat_col,
            corrected_lon_col=corrected_lon_col,
            output_prefix=output_prefix,
        )
        regression_plots[model_name] = regression_plot
        map_plots[model_name] = map_plot
        error_heatmaps_plots[model_name] = error_heatmaps
        mae_r2_scores[model_name] = scores

    # Generate grid plots
    grid_plots = generate_grid_plots(df, models, output_dir)

    # Save corrected coordinates
    df.to_excel(f"{output_dir}/roman_cities_corrected_coordinates.xlsx", index=False)

    # Test the function with these ptolemaic coordinates with all the models and print them
    test_coordinates = [
        (37.41, 12.00),
        (42.50, 10.50),
    ]

    for model_name, model_tuple in models.items():
        for lat, lon in test_coordinates:
            if model_tuple[0] is not None:
                corrected_lat = model_tuple[0].predict([[lat, lon]])[0]
            else:
                corrected_lat = lat
            if model_tuple[1] is not None:
                corrected_lon = model_tuple[1].predict([[lat, lon]])[0]
            else:
                corrected_lon = lon
            print(
                f"Model: {model_name}, Input Coordinates: ({lat}, {lon}), Corrected Coordinates: ({corrected_lat}, {corrected_lon})"
            )

    # Generate PDF report
    report_filename = f"model_results_report_{os.path.basename(input_file).split('.')[0].split('_')[-1]}.pdf"
    report_path = generate_pdf_report(
        output_dir=output_dir,
        report_filename=report_filename,
        regression_plots=regression_plots,
        map_plots=map_plots,
        grid_plots=grid_plots,
        error_heatmaps=error_heatmaps_plots,
        mae_r2_scores=mae_r2_scores,
    )
    print(f"PDF report generated at {report_path}")
    return report_path


if __name__ == "__main__":
    # Default parameters - can be modified as needed
    input_file = "data/roman_cities_93_curated_muller.xlsx"
    output_dir = "outs/muller"    
    # Run the analysis
    run_model_analysis(input_file, output_dir)

    input_file = "data/roman_cities_93_curated_madrid.xlsx"
    output_dir = "outs/madrid"    
    # Run the analysis
    run_model_analysis(input_file, output_dir)

    input_file = "data/roman_cities_93_curated_vaticana.xlsx"
    output_dir = "outs/vaticana"    
    # Run the analysis
    run_model_analysis(input_file, output_dir)
