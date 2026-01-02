"""
Main analysis pipeline for Roman Cities coordinate transformation.
"""
import os
from typing import Any, Dict

import numpy as np
import pandas as pd

from .config import AnalysisConfig
from .data_loader import DataLoader
from .model_factory import ModelFactory
from .models import add_corrected_coordinates_and_plot
from .plot_maps import plot_iberia_grid, plot_roman_cities
from .reports import generate_pdf_report


class AnalysisPipeline:
    """Main pipeline for running Roman Cities analysis."""
    
    def __init__(self, config: AnalysisConfig = None):
        """
        Initialize the analysis pipeline.
        
        Args:
            config: Analysis configuration. Uses default if None.
        """
        self.config = config or AnalysisConfig()
        # Pass n_folds from confident_learning config to data_loader
        n_folds = getattr(self.config.confident_learning, 'cv_folds', 5)
        random_state = getattr(self.config.confident_learning, 'random_state', 42)
        self.data_loader = DataLoader(self.config.data, n_folds=n_folds, random_state=random_state)
        self.model_factory = ModelFactory(self.config.data, self.config.confident_learning)
    
    def run_analysis(self, input_file: str, output_dir: str, use_folds: bool = False) -> str:
        """
        Run complete analysis pipeline.
        
        Args:
            input_file: Path to input Excel file
            output_dir: Directory for output files
            use_folds: If True, perform fold-based cross-validation analysis
            
        Returns:
            str: Path to generated PDF report
        """
        if use_folds:
            return self.run_fold_based_analysis(input_file, output_dir)
        
        print(f"Starting analysis for {input_file}")
        print(f"Output directory: {output_dir}")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Load and validate data
        df = self.data_loader.load_data(input_file)
        print(f"Loaded data with {len(df)} cities")
        
        # Create all models
        print("Fitting models...")
        models = self.model_factory.create_all_models(
            self.config.models, df, output_dir
        )
        
        # Run analysis for each model
        regression_plots = {}
        map_plots = {}
        error_heatmaps_plots = {}
        error_vectors_plots = {}
        mae_r2_scores = {}
        confident_learning_info = {}
        
        # Process original coordinates first
        print("Processing original coordinates...")
        df, scores, regression_plot, map_plot, error_heatmaps, error_vectors = self._process_model(
            df, "Original", None, output_dir
        )
        regression_plots["Original"] = regression_plot
        map_plots["Original"] = map_plot
        error_heatmaps_plots["Original"] = error_heatmaps
        error_vectors_plots["Original"] = error_vectors
        mae_r2_scores["Original"] = scores
        
        # Process each fitted model
        for model_name, model_result in models.items():
            print(f"Processing {model_name}...")
            
            # Extract model wrapper and confident learning info if present
            if self.config.confident_learning.enabled and isinstance(model_result, tuple) and len(model_result) == 2:
                # Neural network with confident learning: (wrapper, cl_info)
                model_wrapper, cl_info = model_result
                confident_learning_info[model_name] = cl_info
                print(f"  Confident learning removed {cl_info['total_removed_count']} outliers "
                      f"({cl_info['total_removal_percentage']:.1f}%)")
            elif self.config.confident_learning.enabled and isinstance(model_result, tuple) and len(model_result) == 3:
                # Traditional models with confident learning: (lat_model, lon_model, cl_info)
                lat_model, lon_model, cl_info = model_result
                model_wrapper = (lat_model, lon_model)
                confident_learning_info[model_name] = cl_info
                print(f"  Confident learning removed {cl_info['total_removed_count']} outliers "
                      f"({cl_info['total_removal_percentage']:.1f}%)")
            else:
                # No confident learning: either single wrapper or tuple of models
                model_wrapper = model_result
            
            df, scores, regression_plot, map_plot, error_heatmaps, error_vectors = self._process_model(
                df, model_name, model_wrapper, output_dir
            )
            regression_plots[model_name] = regression_plot
            map_plots[model_name] = map_plot
            error_heatmaps_plots[model_name] = error_heatmaps
            error_vectors_plots[model_name] = error_vectors
            mae_r2_scores[model_name] = scores
        
        # Update models dict to contain only the model wrappers for grid plots
        models_for_grid = {}
        for model_name, model_result in models.items():
            if self.config.confident_learning.enabled and isinstance(model_result, tuple) and len(model_result) == 2:
                # Neural network with confident learning: (wrapper, cl_info)
                model_wrapper, _ = model_result
                models_for_grid[model_name] = model_wrapper
            elif self.config.confident_learning.enabled and isinstance(model_result, tuple) and len(model_result) == 3:
                # Traditional models with confident learning: (lat_model, lon_model, cl_info)
                lat_model, lon_model, _ = model_result
                models_for_grid[model_name] = (lat_model, lon_model)
            else:
                # No confident learning: either single wrapper or tuple of models
                models_for_grid[model_name] = model_result
        
        # Generate grid plots
        print("Generating grid plots...")
        grid_plots = self._generate_grid_plots(df, models_for_grid, output_dir)
        
        # Save corrected coordinates
        corrected_coords_path = f"{output_dir}/roman_cities_corrected_coordinates.xlsx"
        self.data_loader.save_results(df, corrected_coords_path)
        print(f"Saved corrected coordinates to {corrected_coords_path}")
        
        # Test models on sample coordinates
        print("Testing models on sample coordinates...")
        self.model_factory.test_models_on_coordinates(models_for_grid, self.config.test_coordinates)
        
        # Generate PDF report
        print("Generating PDF report...")
        report_filename = self._generate_report_filename(input_file)
        report_path = generate_pdf_report(
            output_dir=output_dir,
            report_filename=report_filename,
            regression_plots=regression_plots,
            map_plots=map_plots,
            grid_plots=grid_plots,
            error_heatmaps=error_heatmaps_plots,
            error_vectors=error_vectors_plots,
            mae_r2_scores=mae_r2_scores,
            confident_learning_info=confident_learning_info if self.config.confident_learning.enabled else None,
        )
        
        print(f"Analysis complete! PDF report generated at {report_path}")
        return report_path
    
    def _process_model(
        self, 
        df: pd.DataFrame, 
        model_name: str, 
        model_wrapper, 
        output_dir: str
    ) -> tuple:
        """
        Process a single model: fit, plot, and calculate metrics.
        
        Args:
            df: DataFrame with data
            model_name: Name of the model
            model_wrapper: Single model wrapper or tuple of models, or None for original
            output_dir: Output directory
            
        Returns:
            tuple: (updated_df, scores, regression_plot_path, map_plot_path, error_heatmaps)
        """
        # Create model-specific subdirectory
        model_suffix = model_name.replace(' ', '_').lower()
        model_output_dir = f"{output_dir}/{model_suffix}"
        os.makedirs(model_output_dir, exist_ok=True)
        
        # Generate file paths in model subdirectory
        regression_plot_path = f"{model_output_dir}/roman_cities_{model_suffix}_regression.png"
        map_plot_path = f"{model_output_dir}/roman_cities_{model_suffix}_map.png"
        
        # Get corrected coordinate column names
        if model_name == "Original":
            corrected_lat_col = "Corrected_Lat_Original"
            corrected_lon_col = "Corrected_Lon_Original"
        else:
            corrected_lat_col = f"Corrected_Lat_{model_name.replace(' ', '_')}"
            corrected_lon_col = f"Corrected_Lon_{model_name.replace(' ', '_')}"
        
        # Add corrected coordinates and plot
        df, scores = add_corrected_coordinates_and_plot(
            df=df,
            ptolemy_lat_col=self.config.data.ptolemy_lat_col,
            ptolemy_lon_col=self.config.data.ptolemy_lon_col,
            modern_lat_col=self.config.data.modern_lat_col,
            modern_lon_col=self.config.data.modern_lon_col,
            model_wrapper=model_wrapper,
            corrected_lat_col=corrected_lat_col,
            corrected_lon_col=corrected_lon_col,
            model_name=model_name,
            output_path=regression_plot_path,
        )
        
        # Generate map plot
        plot_roman_cities(
            df=df,
            output_path=map_plot_path,
            modern_lat_col=self.config.data.modern_lat_col,
            modern_lon_col=self.config.data.modern_lon_col,
            ptolemy_lat_col=corrected_lat_col,
            ptolemy_lon_col=corrected_lon_col,
            city_col=self.config.data.city_col,
            model_name=model_name,
        )
        
        # Generate error heatmap and error vector paths
        base_path = map_plot_path.rsplit('.', 1)[0]
        error_heatmaps = {
            'lat': f"{base_path}_lat_error_heatmap.png",
            'lon': f"{base_path}_lon_error_heatmap.png"
        }
        error_vectors = f"{base_path}_error_vectors.png"
        
        return df, scores, regression_plot_path, map_plot_path, error_heatmaps, error_vectors
    
    def _generate_grid_plots(
        self, 
        df: pd.DataFrame, 
        models: Dict[str, tuple], 
        output_dir: str
    ) -> Dict[str, str]:
        """
        Generate Iberian grid plots for all models.
        
        Args:
            df: DataFrame with data
            models: Dictionary of fitted models
            output_dir: Output directory
            
        Returns:
            Dict[str, str]: Dictionary mapping model names to grid plot paths
        """
        grid_plots = {}
        
        for model_name, model_tuple in models.items():
            # Create model-specific subdirectory
            model_suffix = model_name.replace(' ', '_').lower()
            model_output_dir = f"{output_dir}/{model_suffix}"
            os.makedirs(model_output_dir, exist_ok=True)
            
            grid_output_path = f"{model_output_dir}/iberia_grid_{model_suffix}.png"
            plot_iberia_grid(
                df=df,
                model_wrapper=model_tuple,
                output_path=grid_output_path,
                model_name=model_name,
            )
            grid_plots[model_name] = grid_output_path
        
        return grid_plots
    
    def _generate_report_filename(self, input_file: str) -> str:
        """
        Generate report filename based on input file.
        
        Args:
            input_file: Path to input file
            
        Returns:
            str: Generated report filename
        """
        base_name = os.path.basename(input_file)
        # Extract the dataset identifier (e.g., 'muller', 'madrid', 'vaticana')
        parts = base_name.split('.')[0].split('_')
        if len(parts) > 0:
            dataset_id = parts[-1]
            return f"model_results_report_{dataset_id}.pdf"
        else:
            return "model_results_report.pdf"
    
    def run_batch_analysis(self, datasets: Dict[str, str] = None) -> Dict[str, str]:
        """
        Run analysis on multiple datasets.
        
        Args:
            datasets: Dictionary mapping dataset names to file paths.
                     Uses default config if None.
        
        Returns:
            Dict[str, str]: Dictionary mapping dataset names to report paths
        """
        if datasets is None:
            datasets = self.config.input_files
        
        reports = {}
        
        for dataset_name, input_file in datasets.items():
            output_dir = f"outs/{dataset_name}"
            try:
                report_path = self.run_analysis(input_file, output_dir)
                reports[dataset_name] = report_path
            except Exception as e:
                print(f"Error processing {dataset_name}: {e}")
                reports[dataset_name] = None
        
        return reports
    
    def run_fold_based_analysis(self, input_file: str, output_dir: str) -> str:
        """
        Run fold-based cross-validation analysis.
        
        Args:
            input_file: Path to input Excel file
            output_dir: Directory for output files
            
        Returns:
            str: Path to generated PDF report
        """
        print(f"Starting fold-based analysis for {input_file}")
        print(f"Output directory: {output_dir}")
        print(f"Number of folds: {self.data_loader.n_folds}")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Load and validate data
        df = self.data_loader.load_data(input_file)
        print(f"Loaded data with {len(df)} cities")
        
        # Add fold column to dataframe
        df = self.data_loader.add_fold_column(df, fold_column="Fold")
        print(f"Assigned folds to data")
        
        # Storage for fold results
        fold_regression_plots = {}
        fold_map_plots = {}
        fold_error_heatmaps_plots = {}
        fold_error_vectors_plots = {}
        fold_mae_r2_scores = {}
        fold_confident_learning_info = {}
        
        # Process each fold
        for fold_num in range(1, self.data_loader.n_folds + 1):
            print(f"\n{'='*60}")
            print(f"Processing Fold {fold_num}/{self.data_loader.n_folds}")
            print(f"{'='*60}")
            
            # Split data into train and test
            train_df, test_df = self.data_loader.get_fold_split(df, fold_num, fold_column="Fold")
            print(f"  Train size: {len(train_df)}, Test size: {len(test_df)}")
            
            # Create fold-specific output directory
            fold_output_dir = f"{output_dir}/fold_{fold_num}"
            os.makedirs(fold_output_dir, exist_ok=True)
            
            # Create all models on training data
            print(f"  Fitting models on training data...")
            models = self.model_factory.create_all_models(
                self.config.models, train_df, fold_output_dir
            )
            
            # Initialize dictionaries for this fold
            fold_regression_plots[fold_num] = {}
            fold_map_plots[fold_num] = {}
            fold_error_heatmaps_plots[fold_num] = {}
            fold_error_vectors_plots[fold_num] = {}
            fold_mae_r2_scores[fold_num] = {}
            fold_confident_learning_info[fold_num] = {}
            
            # Process original coordinates on test data
            print(f"  Processing original coordinates...")
            test_df, scores, regression_plot, map_plot, error_heatmaps, error_vectors = self._process_model(
                test_df, "Original", None, fold_output_dir
            )
            fold_regression_plots[fold_num]["Original"] = regression_plot
            fold_map_plots[fold_num]["Original"] = map_plot
            fold_error_heatmaps_plots[fold_num]["Original"] = error_heatmaps
            fold_error_vectors_plots[fold_num]["Original"] = error_vectors
            fold_mae_r2_scores[fold_num]["Original"] = scores
            
            # Process each fitted model on test data
            for model_name, model_result in models.items():
                print(f"  Processing {model_name} on test data...")
                
                # Extract model wrapper and confident learning info if present
                if self.config.confident_learning.enabled and isinstance(model_result, tuple) and len(model_result) == 2:
                    # Neural network with confident learning: (wrapper, cl_info)
                    model_wrapper, cl_info = model_result
                    fold_confident_learning_info[fold_num][model_name] = cl_info
                    print(f"    Confident learning removed {cl_info['total_removed_count']} outliers "
                          f"({cl_info['total_removal_percentage']:.1f}%)")
                elif self.config.confident_learning.enabled and isinstance(model_result, tuple) and len(model_result) == 3:
                    # Traditional models with confident learning: (lat_model, lon_model, cl_info)
                    lat_model, lon_model, cl_info = model_result
                    model_wrapper = (lat_model, lon_model)
                    fold_confident_learning_info[fold_num][model_name] = cl_info
                    print(f"    Confident learning removed {cl_info['total_removed_count']} outliers "
                          f"({cl_info['total_removal_percentage']:.1f}%)")
                else:
                    # No confident learning: either single wrapper or tuple of models
                    model_wrapper = model_result
                
                test_df, scores, regression_plot, map_plot, error_heatmaps, error_vectors = self._process_model(
                    test_df, model_name, model_wrapper, fold_output_dir
                )
                fold_regression_plots[fold_num][model_name] = regression_plot
                fold_map_plots[fold_num][model_name] = map_plot
                fold_error_heatmaps_plots[fold_num][model_name] = error_heatmaps
                fold_error_vectors_plots[fold_num][model_name] = error_vectors
                fold_mae_r2_scores[fold_num][model_name] = scores
            
            # Update df with test_df results for this fold
            df.update(test_df)
        
        # Save corrected coordinates with fold information
        corrected_coords_path = f"{output_dir}/roman_cities_corrected_coordinates_folds.xlsx"
        self.data_loader.save_results(df, corrected_coords_path)
        print(f"\nSaved corrected coordinates to {corrected_coords_path}")
        
        # Generate aggregated PDF report
        print("\nGenerating fold-based PDF report...")
        report_filename = self._generate_report_filename(input_file)
        report_filename = report_filename.replace(".pdf", "_folds.pdf")
        
        # Use the first available fold's plots as representative
        # In a more sophisticated version, you might want to aggregate or show all folds
        if fold_regression_plots:
            first_fold_num = min(fold_regression_plots.keys())
            representative_regression = fold_regression_plots[first_fold_num]
            representative_maps = fold_map_plots[first_fold_num]
            representative_heatmaps = fold_error_heatmaps_plots[first_fold_num]
            representative_vectors = fold_error_vectors_plots[first_fold_num]
        else:
            representative_regression = {}
            representative_maps = {}
            representative_heatmaps = {}
            representative_vectors = {}
        
        report_path = generate_pdf_report(
            output_dir=output_dir,
            report_filename=report_filename,
            regression_plots=representative_regression,
            map_plots=representative_maps,
            grid_plots={},  # Skip grid plots for fold-based analysis
            error_heatmaps=representative_heatmaps,
            error_vectors=representative_vectors,
            mae_r2_scores=self._aggregate_fold_scores(fold_mae_r2_scores),
            confident_learning_info=self._aggregate_confident_learning_info(fold_confident_learning_info) if self.config.confident_learning.enabled else None,
        )
        
        print(f"\nFold-based analysis complete! PDF report generated at {report_path}")
        return report_path
    
    def _aggregate_fold_scores(self, fold_scores: Dict[int, Dict[str, Dict[str, float]]]) -> Dict[str, Dict[str, float]]:
        """
        Aggregate scores across all folds.
        
        Args:
            fold_scores: Dictionary mapping fold numbers to model scores
            
        Returns:
            Dict: Aggregated scores with mean and std for each model
        """
        aggregated = {}
        
        # Get all model names from first fold
        if not fold_scores:
            return aggregated
        
        first_fold = list(fold_scores.keys())[0]
        model_names = fold_scores[first_fold].keys()
        
        for model_name in model_names:
            # Collect scores across all folds
            mae_lat_scores = []
            mae_lon_scores = []
            r2_lat_scores = []
            r2_lon_scores = []
            
            for fold_num in fold_scores.keys():
                scores = fold_scores[fold_num].get(model_name, {})
                mae_lat_scores.append(scores.get('mae_lat', 0))
                mae_lon_scores.append(scores.get('mae_lon', 0))
                r2_lat_scores.append(scores.get('r2_lat', 0))
                r2_lon_scores.append(scores.get('r2_lon', 0))
            
            # Calculate mean scores
            aggregated[model_name] = {
                'mae_lat': np.mean(mae_lat_scores),
                'mae_lon': np.mean(mae_lon_scores),
                'r2_lat': np.mean(r2_lat_scores),
                'r2_lon': np.mean(r2_lon_scores),
                'mae_lat_std': np.std(mae_lat_scores),
                'mae_lon_std': np.std(mae_lon_scores),
                'r2_lat_std': np.std(r2_lat_scores),
                'r2_lon_std': np.std(r2_lon_scores),
            }
        
        return aggregated
    
    def _aggregate_confident_learning_info(self, fold_cl_info: Dict[int, Dict[str, Dict]]) -> Dict[str, Dict]:
        """
        Aggregate confident learning info across all folds.
        
        Args:
            fold_cl_info: Dictionary mapping fold numbers to confident learning info
            
        Returns:
            Dict: Aggregated confident learning information
        """
        aggregated = {}
        
        if not fold_cl_info:
            return aggregated
        
        first_fold = list(fold_cl_info.keys())[0]
        model_names = fold_cl_info[first_fold].keys()
        
        for model_name in model_names:
            total_removed = []
            removal_percentages = []
            
            for fold_num in fold_cl_info.keys():
                cl_info = fold_cl_info[fold_num].get(model_name, {})
                total_removed.append(cl_info.get('total_removed_count', 0))
                removal_percentages.append(cl_info.get('total_removal_percentage', 0))
            
            aggregated[model_name] = {
                'total_removed_count': int(np.mean(total_removed)),
                'total_removal_percentage': np.mean(removal_percentages),
                'total_removed_count_std': np.std(total_removed),
                'total_removal_percentage_std': np.std(removal_percentages),
            }
        
        return aggregated