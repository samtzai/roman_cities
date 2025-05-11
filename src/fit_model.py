import os

import pandas as pd

from .models import (
    add_corrected_coordinates_and_plot,
    fit_polynomial_model,
    fit_random_forest_model,
    fit_xgboost_model,
)
from .plot_maps import convert_coordinates, plot_iberia_grid, plot_roman_cities
from .reports import generate_pdf_report


def evaluate_and_plot_model(
    df, model_name, model_tuple, corrected_lat_col, corrected_lon_col, output_prefix, target_lat_col, target_lon_col, use_projected_coordinates=True
):
    """Fits a model, adds corrected coordinates, and generates plots."""
    regression_plot_path = f"out/{output_prefix}_regression.png"
    map_plot_path = f"out/{output_prefix}_map.png"

    df, scores = add_corrected_coordinates_and_plot(
        df,
        ptolemy_lat_col="Ptolemy_Lat",
        ptolemy_lon_col="Ptolemy_Lon",
        modern_lat_col=target_lat_col,
        modern_lon_col=target_lon_col,
        model_tuple=model_tuple,
        corrected_lat_col=corrected_lat_col,
        corrected_lon_col=corrected_lon_col,
        model_name=model_name,
        output_path=regression_plot_path,
    )

    plot_roman_cities(
        df,
        output_path=map_plot_path,
        modern_lat_col=target_lat_col,
        modern_lon_col=target_lon_col,
        ptolemy_lat_col=corrected_lat_col,
        ptolemy_lon_col=corrected_lon_col,
        city_col="City",
        model_name=model_name,
        use_projected_coordinates=use_projected_coordinates,
    )

    return df, scores, regression_plot_path, map_plot_path


def generate_grid_plots(df, models,use_projected_coordinates):
    """Generates Iberian grid maps for each model."""
    grid_plots = {}
    for model_name, model_tuple in models.items():
        grid_output_path = f"out/iberia_grid_{model_name.replace(' ', '_').lower()}.png"
        plot_iberia_grid(
            df,
            model_lat=model_tuple[0],
            model_lon=model_tuple[1],
            output_path=grid_output_path,
            model_name=model_name,
            use_projected_coordinates=use_projected_coordinates,
        )
        grid_plots[model_name] = grid_output_path
    return grid_plots


if __name__ == "__main__":
    file_path = "data/roman_cities.xlsx"  # Replace with your file path
    df = pd.read_excel(file_path)
    df = convert_coordinates(
        df,
        "Modern_Lat",
        "Modern_Lon",
        projected_col_lat="Projected_Lat",
        projected_col_lon="Projected_Lon",
    )

    remove_from_train = []

    projected_coordinates = False
    if projected_coordinates:
        target_lat_col = "Projected_Lat"
        target_lon_col = "Projected_Lon"
    else:
        target_lat_col = "Modern_Lat"
        target_lon_col = "Modern_Lon"

    os.makedirs("out", exist_ok=True)

    #drop rows with these cities
    df_train = df[~df["City"].isin(remove_from_train)]
    # Fit models
    models = {
        "1st Degree Polynomial": fit_polynomial_model(
            df_train,
            ptolemy_lat_col="Ptolemy_Lat",
            ptolemy_lon_col="Ptolemy_Lon",
            modern_lat_col=target_lat_col,
            modern_lon_col=target_lon_col,
            degree=1,
            output_path="out/1degree",
        ),
        "2nd Degree Polynomial": fit_polynomial_model(
            df_train,
            ptolemy_lat_col="Ptolemy_Lat",
            ptolemy_lon_col="Ptolemy_Lon",
            modern_lat_col=target_lat_col,
            modern_lon_col=target_lon_col,
            degree=2,
            output_path="out/2degree",
        ),
        "3nd Degree Polynomial": fit_polynomial_model(
            df_train,
            ptolemy_lat_col="Ptolemy_Lat",
            ptolemy_lon_col="Ptolemy_Lon",
            modern_lat_col=target_lat_col,
            modern_lon_col=target_lon_col,
            degree=3,
            output_path="out/3degree",
        ),
        "Random Forest": fit_random_forest_model(
            df_train,
            ptolemy_lat_col="Ptolemy_Lat",
            ptolemy_lon_col="Ptolemy_Lon",
            modern_lat_col=target_lat_col,
            modern_lon_col=target_lon_col,
            n_estimators=120,
            random_state=42,
            output_path="out/rf",
        ),
        "XGBoost": fit_xgboost_model(
            df_train,
            ptolemy_lat_col="Ptolemy_Lat",
            ptolemy_lon_col="Ptolemy_Lon",
            modern_lat_col=target_lat_col,
            modern_lon_col=target_lon_col,
            n_estimators=20,
            learning_rate=1.0,
            max_depth=3,
            random_state=42,
            output_path="out/xgb",
        ),
    }

    # Add corrected coordinates and plot regression per model
    regression_plots = {}
    map_plots = {}
    mae_r2_scores = {}

    # Original coordinates
    df, scores, regression_plot, map_plot = evaluate_and_plot_model(
        df,
        model_name="Original",
        model_tuple=(None, None),
        corrected_lat_col="Corrected_Lat_Original",
        corrected_lon_col="Corrected_Lon_Original",
        output_prefix="roman_cities_original",
        target_lat_col=target_lat_col,
        target_lon_col=target_lon_col,
        use_projected_coordinates=projected_coordinates,
    )
    regression_plots["Original"] = regression_plot
    map_plots["Original"] = map_plot
    mae_r2_scores["Original"] = scores

    # Models
    for model_name, model_tuple in models.items():
        corrected_lat_col = f"Corrected_Lat_{model_name.replace(' ', '_')}"
        corrected_lon_col = f"Corrected_Lon_{model_name.replace(' ', '_')}"
        output_prefix = f"roman_cities_{model_name.replace(' ', '_').lower()}"

        df, scores, regression_plot, map_plot = evaluate_and_plot_model(
            df,
            model_name=model_name,
            model_tuple=model_tuple,
            corrected_lat_col=corrected_lat_col,
            corrected_lon_col=corrected_lon_col,
            output_prefix=output_prefix,
            target_lat_col=target_lat_col,
            target_lon_col=target_lon_col,
            use_projected_coordinates=projected_coordinates,
        )
        regression_plots[model_name] = regression_plot
        map_plots[model_name] = map_plot
        mae_r2_scores[model_name] = scores

    # Generate grid plots
    grid_plots = generate_grid_plots(df, models, projected_coordinates)

    # Save corrected coordinates
    df.to_excel("out/roman_cities_corrected_coordinates.xlsx", index=False)


    # Test the function with these ptolemaic coordinates with all the models and print them
    # 1. Long 10,25 lat 43,42
    # 2. 11,33 y 40,83
    # 3. 10,33 y 41,33
    # 4. 10,83 y 39,92


    test_coordinates = [
        (43.42, 10.25),
        (40.83, 11.33),
        (41.33, 10.33),
        (39.92, 10.83),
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
    # Save the dataframe with corrected coordinates
    df.to_excel("out/roman_cities_corrected_coordinates.xlsx", index=False)
    # Save the dataframe with corrected coordinates




    # Generate PDF report
    report_path = generate_pdf_report(
        output_dir="out",
        report_filename="model_results_report.pdf",
        regression_plots=regression_plots,
        map_plots=map_plots,
        grid_plots=grid_plots,
        mae_r2_scores=mae_r2_scores,
    )
    print(f"PDF report generated at {report_path}")
