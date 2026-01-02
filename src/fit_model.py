"""
Roman Cities Analysis - Main entry point.

This module provides a clean interface for running Roman cities coordinate
transformation analysis using various regression models.
"""
import os

import pandas as pd

from .analysis_pipeline import AnalysisPipeline
from .config import DEFAULT_CONFIG


def run_model_analysis(input_file: str, output_dir: str) -> str:
    """
    Run complete model analysis pipeline.
    
    Args:
        input_file (str): Path to the input Excel file with Roman cities data
        output_dir (str): Directory where output files will be saved
    
    Returns:
        str: Path to the generated PDF report
    """
    pipeline = AnalysisPipeline(DEFAULT_CONFIG)
    return pipeline.run_analysis(input_file, output_dir)


def run_batch_analysis(datasets: dict = None) -> dict:
    """
    Run analysis on multiple datasets.
    
    Args:
        datasets (dict): Dictionary mapping dataset names to file paths.
                        Uses default config if None.
    
    Returns:
        dict: Dictionary mapping dataset names to report paths
    """
    pipeline = AnalysisPipeline(DEFAULT_CONFIG)
    return pipeline.run_batch_analysis(datasets)


def run_dual_analysis(datasets: dict = None, use_kfold: bool = True) -> dict:
    """
    Run analysis on multiple datasets using k-fold cross-validation.
    Provides separate results for train, validation, and test sets.
    
    Args:
        datasets (dict): Dictionary mapping dataset names to file paths.
                        Uses default config if None.
        use_kfold (bool): If True, uses k-fold cross-validation with train/val/test splits.
                         If False, runs standard analysis (legacy behavior).
    
    Returns:
        dict: Dictionary mapping analysis types to report paths
    """
    import copy

    from .config import AnalysisConfig, ConfidentLearningConfig
    
    results = {}
    
    if use_kfold:
        # Run k-fold analysis with confident learning
        print("=" * 60)
        print("RUNNING K-FOLD CROSS-VALIDATION ANALYSIS")
        print("K-Fold provides separate train/validation/test results")
        print("=" * 60)
        
        kfold_config = copy.deepcopy(DEFAULT_CONFIG)
        kfold_config.confident_learning.enabled = True
        kfold_config.confident_learning.cv_folds = 5  # Use 5 folds
        
        # Modify output directories to include "kfold" suffix
        if datasets is None:
            datasets = kfold_config.input_files
        
        kfold_datasets = {}
        for name, filepath in datasets.items():
            kfold_datasets[name + "_kfold"] = filepath
        
        pipeline_kfold = AnalysisPipeline(kfold_config)
        
        # Run fold-based analysis for each dataset
        kfold_results = {}
        for dataset_name, input_file in kfold_datasets.items():
            output_dir = f"outs/{dataset_name}"
            try:
                print(f"\nProcessing {dataset_name}...")
                report_path = pipeline_kfold.run_analysis(input_file, output_dir, use_folds=True)
                kfold_results[dataset_name] = report_path
            except Exception as e:
                import traceback
                print(f"Error processing {dataset_name}: {e}")
                print("Traceback:")
                traceback.print_exc()
                kfold_results[dataset_name] = None
        
        results['kfold'] = kfold_results
        
        print("\n" + "=" * 60)
        print("K-FOLD ANALYSIS COMPLETE")
        print("=" * 60)
        print("Results show metrics from validation/test sets only")
        print("Check the Excel files for 'Fold' column indicating train/test assignments")
        print("\nK-fold analysis results:", results['kfold'])
        
    else:
        # Legacy behavior: Run standard analysis and confident learning analysis separately
        # Run standard analysis (without confident learning)
        print("=" * 60)
        print("RUNNING STANDARD ANALYSIS (WITHOUT CONFIDENT LEARNING)")
        print("=" * 60)
        standard_config = copy.deepcopy(DEFAULT_CONFIG)
        standard_config.confident_learning.enabled = False
        pipeline_standard = AnalysisPipeline(standard_config)
        results['standard'] = pipeline_standard.run_batch_analysis(datasets)
        
        # Run confident learning analysis
        print("\n" + "=" * 60)
        print("RUNNING CONFIDENT LEARNING ANALYSIS")
        print("=" * 60)
        cl_config = copy.deepcopy(DEFAULT_CONFIG)
        cl_config.confident_learning.enabled = True
        
        # Modify output directories to include "confident_learning" suffix
        if datasets is None:
            datasets = cl_config.input_files
        
        cl_datasets = {}
        for name, filepath in datasets.items():
            cl_datasets[name + "_confident_learning"] = filepath
        
        pipeline_cl = AnalysisPipeline(cl_config)
        results['confident_learning'] = pipeline_cl.run_batch_analysis(cl_datasets)
        
        print("\n" + "=" * 60)
        print("ANALYSIS COMPLETE")
        print("=" * 60)
        print("Standard analysis results:", results['standard'])
        print("Confident learning analysis results:", results['confident_learning'])
    
    return results


# Legacy functions for backward compatibility
def fit_and_plot_model(
    df, model_name, model_tuple, corrected_lat_col, corrected_lon_col, output_prefix
):
    """
    Legacy function for backward compatibility.
    Fits a model, adds corrected coordinates, and generates plots.
    """
    from .models import add_corrected_coordinates_and_plot
    from .plot_maps import plot_roman_cities
    
    regression_plot_path = f"{output_prefix}_regression.png"
    map_plot_path = f"{output_prefix}_map.png"

    df, scores = add_corrected_coordinates_and_plot(
        df,
        ptolemy_lat_col="Ptolemy_Lat",
        ptolemy_lon_col="Ptolemy_Lon",
        modern_lat_col="Modern_Lat",
        modern_lon_col="Modern_Lon",
        model_wrapper=model_tuple,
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
    """
    Legacy function for backward compatibility.
    Generates Iberian grid maps for each model.
    """
    from .plot_maps import plot_iberia_grid
    
    grid_plots = {}
    for model_name, model_tuple in models.items():
        grid_output_path = f"{output_dir}/iberia_grid_{model_name.replace(' ', '_').lower()}.png"
        plot_iberia_grid(
            df,
            model_wrapper=model_tuple,
            output_path=grid_output_path,
            model_name=model_name,
        )
        grid_plots[model_name] = grid_output_path
    return grid_plots


if __name__ == "__main__":
    # Run analysis on all default datasets
    print("Running Roman Cities Analysis...")
    print("=" * 50)
    
    # Use the new batch analysis functionality
    reports = run_batch_analysis()
    
    print("\nAnalysis Summary:")
    print("=" * 50)
    for dataset, report_path in reports.items():
        if report_path:
            print(f"✓ {dataset.capitalize()}: {report_path}")
        else:
            print(f"✗ {dataset.capitalize()}: Failed to generate report")
    
    print("\nAnalysis complete!")
