"""
Main analysis pipeline for Roman Cities coordinate transformation.
Supports standard analysis, k-fold cross-validation, spatial CV, and feature engineering.
"""

import os

import numpy as np
import pandas as pd

from .config import AnalysisConfig
from .data_loader import DataLoader
from .losses import geographic_error_metrics
from .model_factory import ModelFactory
from .models import add_corrected_coordinates_and_plot
from .plot_maps import plot_iberia_grid, plot_roman_cities
from .reports import generate_pdf_report


class AnalysisPipeline:
    """Main pipeline for running Roman Cities analysis."""

    def __init__(self, config=None):
        self.config = config or AnalysisConfig()
        n_folds = getattr(self.config.confident_learning, "cv_folds", 5)
        random_state = getattr(self.config.confident_learning, "random_state", 42)
        use_spatial = getattr(self.config.spatial_cv, "use_spatial_cv", False)

        self.data_loader = DataLoader(
            self.config.data, n_folds=n_folds, random_state=random_state,
            use_spatial_cv=use_spatial,
        )
        self.model_factory = ModelFactory(
            self.config.data, self.config.confident_learning, self.config.features,
        )

    def run_analysis(self, input_file, output_dir, use_folds=False):
        """Run complete analysis pipeline."""
        if use_folds:
            return self.run_fold_based_analysis(input_file, output_dir)
        return self.run_standard_analysis(input_file, output_dir)

    def run_standard_analysis(self, input_file, output_dir):
        """Run standard analysis on full dataset."""
        print(f"Starting analysis for {input_file}")
        print(f"Output directory: {output_dir}")

        os.makedirs(output_dir, exist_ok=True)

        df = self.data_loader.load_data(input_file)
        print(f"Loaded data with {len(df)} cities")

        feature_cfg = self.config.features
        df = self.data_loader.apply_feature_engineering(
            df, feature_cfg, self.config.data.ptolemy_lon_col, self.config.data.ptolemy_lat_col,
        )
        feature_cols = self.data_loader.get_feature_columns()

        print("Fitting models...")
        models = self.model_factory.create_all_models(
            self.config.models, df, output_dir, feature_cols,
        )

        regression_plots = {}
        map_plots = {}
        error_heatmaps_plots = {}
        error_vectors_plots = {}
        mae_r2_scores = {}
        confident_learning_info = {}

        print("Processing original coordinates...")
        df, scores, reg_plot, map_plot, err_heatmaps, err_vectors = self._process_model(
            df, "Original", None, output_dir, feature_cols,
        )
        regression_plots["Original"] = reg_plot
        map_plots["Original"] = map_plot
        error_heatmaps_plots["Original"] = err_heatmaps
        error_vectors_plots["Original"] = err_vectors
        mae_r2_scores["Original"] = scores

        for model_name, model_result in models.items():
            print(f"Processing {model_name}...")
            model_wrapper, cl_info = self._extract_model_result(model_result)

            if cl_info is not None:
                confident_learning_info[model_name] = cl_info
                print(
                    f"  Confident learning removed {cl_info['total_removed_count']} outliers "
                    f"({cl_info['total_removal_percentage']:.1f}%)"
                )

            df, scores, reg_plot, map_plot, err_heatmaps, err_vectors = self._process_model(
                df, model_name, model_wrapper, output_dir, feature_cols,
            )
            regression_plots[model_name] = reg_plot
            map_plots[model_name] = map_plot
            error_heatmaps_plots[model_name] = err_heatmaps
            error_vectors_plots[model_name] = err_vectors
            mae_r2_scores[model_name] = scores

        models_for_grid = {}
        for model_name, model_result in models.items():
            wrapper, _ = self._extract_model_result(model_result)
            models_for_grid[model_name] = wrapper

        print("Generating grid plots...")
        grid_plots = self._generate_grid_plots(df, models_for_grid, output_dir)

        corrected_coords_path = f"{output_dir}/roman_cities_corrected_coordinates.xlsx"
        self.data_loader.save_results(df, corrected_coords_path)
        print(f"Saved corrected coordinates to {corrected_coords_path}")

        print("Testing models on sample coordinates...")
        self.model_factory.test_models_on_coordinates(models_for_grid, self.config.test_coordinates)

        print("Generating PDF report...")
        report_filename = self._generate_report_filename(input_file)
        report_path = generate_pdf_report(
            output_dir=output_dir, report_filename=report_filename,
            regression_plots=regression_plots, map_plots=map_plots,
            grid_plots=grid_plots, error_heatmaps=error_heatmaps_plots,
            error_vectors=error_vectors_plots, mae_r2_scores=mae_r2_scores,
            confident_learning_info=confident_learning_info if self.config.confident_learning.enabled else None,
        )

        print(f"Analysis complete! PDF report generated at {report_path}")
        return report_path, mae_r2_scores

    def run_fold_based_analysis(self, input_file, output_dir):
        """Run fold-based cross-validation analysis."""
        print(f"Starting fold-based analysis for {input_file}")
        print(f"Output directory: {output_dir}")
        print(f"Number of folds: {self.data_loader.n_folds}")

        os.makedirs(output_dir, exist_ok=True)

        df = self.data_loader.load_data(input_file)
        print(f"Loaded data with {len(df)} cities")

        feature_cfg = self.config.features
        df = self.data_loader.apply_feature_engineering(
            df, feature_cfg, self.config.data.ptolemy_lon_col, self.config.data.ptolemy_lat_col,
        )
        feature_cols = self.data_loader.get_feature_columns()

        use_spatial = getattr(self.config.spatial_cv, "use_spatial_cv", False)
        n_regions = getattr(self.config.spatial_cv, "n_regions", 4)

        if use_spatial:
            df = self.data_loader.perform_spatial_split(df, n_regions=n_regions)
            fold_col = "SpatialFold"
            self.data_loader.n_folds = n_regions
        else:
            df = self.data_loader.add_fold_column(df, fold_column="Fold")
            fold_col = "Fold"

        fold_regression_plots = {}
        fold_map_plots = {}
        fold_error_heatmaps = {}
        fold_error_vectors = {}
        fold_mae_r2_scores = {}
        fold_confident_learning = {}

        for fold_num in range(1, self.data_loader.n_folds + 1):
            print(f"\n{'=' * 60}")
            print(f"Processing Fold {fold_num}/{self.data_loader.n_folds}")
            print(f"{'=' * 60}")

            train_df, test_df = self.data_loader.get_fold_split(df, fold_num, fold_col)
            print(f"  Train: {len(train_df)}, Test: {len(test_df)}")

            fold_output_dir = f"{output_dir}/fold_{fold_num}"
            os.makedirs(fold_output_dir, exist_ok=True)

            print(f"  Fitting models on training data...")
            models = self.model_factory.create_all_models(
                self.config.models, train_df, fold_output_dir, feature_cols,
            )

            fold_regression_plots[fold_num] = {}
            fold_map_plots[fold_num] = {}
            fold_error_heatmaps[fold_num] = {}
            fold_error_vectors[fold_num] = {}
            fold_mae_r2_scores[fold_num] = {}
            fold_confident_learning[fold_num] = {}

            print(f"  Processing Original on test data...")
            test_df, scores, reg_plot, map_plot, err_heatmaps, err_vectors = self._process_model(
                test_df, "Original", None, fold_output_dir, feature_cols,
            )
            fold_regression_plots[fold_num]["Original"] = reg_plot
            fold_map_plots[fold_num]["Original"] = map_plot
            fold_error_heatmaps[fold_num]["Original"] = err_heatmaps
            fold_error_vectors[fold_num]["Original"] = err_vectors
            fold_mae_r2_scores[fold_num]["Original"] = scores

            for model_name, model_result in models.items():
                print(f"  Processing {model_name} on test data...")
                model_wrapper, cl_info = self._extract_model_result(model_result)

                if cl_info is not None:
                    fold_confident_learning[fold_num][model_name] = cl_info
                    print(
                        f"    Confident learning removed {cl_info['total_removed_count']} outliers "
                        f"({cl_info['total_removal_percentage']:.1f}%)"
                    )

                test_df, scores, reg_plot, map_plot, err_heatmaps, err_vectors = self._process_model(
                    test_df, model_name, model_wrapper, fold_output_dir, feature_cols,
                )
                fold_regression_plots[fold_num][model_name] = reg_plot
                fold_map_plots[fold_num][model_name] = map_plot
                fold_error_heatmaps[fold_num][model_name] = err_heatmaps
                fold_error_vectors[fold_num][model_name] = err_vectors
                fold_mae_r2_scores[fold_num][model_name] = scores

            df.update(test_df)

        corrected_coords_path = f"{output_dir}/roman_cities_corrected_coordinates_folds.xlsx"
        self.data_loader.save_results(df, corrected_coords_path)
        print(f"\nSaved corrected coordinates to {corrected_coords_path}")

        print("\nGenerating fold-based PDF report...")
        report_filename = self._generate_report_filename(input_file).replace(".pdf", "_folds.pdf")

        if fold_regression_plots:
            first_fold = min(fold_regression_plots.keys())
            rep_regression = fold_regression_plots[first_fold]
            rep_maps = fold_map_plots[first_fold]
            rep_heatmaps = fold_error_heatmaps[first_fold]
            rep_vectors = fold_error_vectors[first_fold]
        else:
            rep_regression = {}
            rep_maps = {}
            rep_heatmaps = {}
            rep_vectors = {}

        report_path = generate_pdf_report(
            output_dir=output_dir, report_filename=report_filename,
            regression_plots=rep_regression, map_plots=rep_maps,
            grid_plots={}, error_heatmaps=rep_heatmaps,
            error_vectors=rep_vectors,
            mae_r2_scores=self._aggregate_fold_scores(fold_mae_r2_scores),
            confident_learning_info=self._aggregate_confident_learning_info(fold_confident_learning)
            if self.config.confident_learning.enabled else None,
        )

        print(f"\nFold-based analysis complete! PDF report at {report_path}")
        aggregated_scores = self._aggregate_fold_scores(fold_mae_r2_scores)
        return report_path, aggregated_scores

    def run_batch_analysis(self, datasets=None):
        """Run analysis on multiple datasets."""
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

    def _process_model(self, df, model_name, model_wrapper, output_dir, feature_cols=None):
        """Process a single model: fit, plot, and calculate metrics."""
        model_suffix = model_name.replace(" ", "_").lower()
        model_output_dir = f"{output_dir}/{model_suffix}"
        os.makedirs(model_output_dir, exist_ok=True)

        regression_plot_path = f"{model_output_dir}/roman_cities_{model_suffix}_regression.png"
        map_plot_path = f"{model_output_dir}/roman_cities_{model_suffix}_map.png"

        if model_name == "Original":
            corrected_lat_col = "Corrected_Lat_Original"
            corrected_lon_col = "Corrected_Lon_Original"
        else:
            corrected_lat_col = f"Corrected_Lat_{model_name.replace(' ', '_')}"
            corrected_lon_col = f"Corrected_Lon_{model_name.replace(' ', '_')}"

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
            feature_cols=feature_cols,
        )

        plot_roman_cities(
            df=df, output_path=map_plot_path,
            modern_lat_col=self.config.data.modern_lat_col,
            modern_lon_col=self.config.data.modern_lon_col,
            ptolemy_lat_col=corrected_lat_col,
            ptolemy_lon_col=corrected_lon_col,
            city_col=self.config.data.city_col,
            model_name=model_name,
        )

        base_path = map_plot_path.rsplit(".", 1)[0]
        error_heatmaps = {
            "lat": f"{base_path}_lat_error_heatmap.png",
            "lon": f"{base_path}_lon_error_heatmap.png",
        }
        error_vectors = f"{base_path}_error_vectors.png"

        return df, scores, regression_plot_path, map_plot_path, error_heatmaps, error_vectors

    def _generate_grid_plots(self, df, models, output_dir):
        """Generate Iberian grid plots for all models."""
        grid_plots = {}
        for model_name, model_tuple in models.items():
            model_suffix = model_name.replace(" ", "_").lower()
            model_output_dir = f"{output_dir}/{model_suffix}"
            os.makedirs(model_output_dir, exist_ok=True)

            grid_output_path = f"{model_output_dir}/iberia_grid_{model_suffix}.png"
            plot_iberia_grid(
                df=df, model_wrapper=model_tuple, output_path=grid_output_path,
                model_name=model_name,
            )
            grid_plots[model_name] = grid_output_path

        return grid_plots

    def _generate_report_filename(self, input_file):
        """Generate report filename based on input file."""
        base_name = os.path.basename(input_file)
        parts = base_name.split(".")[0].split("_")
        if len(parts) > 0:
            dataset_id = parts[-1]
            return f"model_results_report_{dataset_id}.pdf"
        return "model_results_report.pdf"

    def _extract_model_result(self, model_result):
        """Extract model wrapper and confident learning info from result."""
        if isinstance(model_result, tuple) and len(model_result) == 2:
            if isinstance(model_result[1], dict) and "total_removed_count" in model_result[1]:
                return model_result[0], model_result[1]
            return model_result, None
        elif isinstance(model_result, tuple) and len(model_result) == 3:
            wrapper = (model_result[0], model_result[1])
            return wrapper, model_result[2]
        return model_result, None

    def _aggregate_fold_scores(self, fold_scores):
        """Aggregate scores across all folds."""
        aggregated = {}
        if not fold_scores:
            return aggregated

        first_fold = list(fold_scores.keys())[0]
        model_names = fold_scores[first_fold].keys()

        for model_name in model_names:
            mae_lat_scores, mae_lon_scores = [], []
            r2_lat_scores, r2_lon_scores = [], []
            mae_km_scores = []

            for fold_num in fold_scores.keys():
                scores = fold_scores[fold_num].get(model_name, {})
                mae_lat_scores.append(scores.get("MAE_Lat", 0))
                mae_lon_scores.append(scores.get("MAE_Lon", 0))
                r2_lat_scores.append(scores.get("R2_Lat", 0))
                r2_lon_scores.append(scores.get("R2_Lon", 0))
                mae_km_scores.append(scores.get("MAE_km", 0))

            aggregated[model_name] = {
                "mae_lat": np.mean(mae_lat_scores),
                "mae_lon": np.mean(mae_lon_scores),
                "r2_lat": np.mean(r2_lat_scores),
                "r2_lon": np.mean(r2_lon_scores),
                "mae_km": np.mean(mae_km_scores),
                "mae_lat_std": np.std(mae_lat_scores),
                "mae_lon_std": np.std(mae_lon_scores),
                "r2_lat_std": np.std(r2_lat_scores),
                "r2_lon_std": np.std(r2_lon_scores),
                "mae_km_std": np.std(mae_km_scores),
            }

        return aggregated

    def _aggregate_confident_learning_info(self, fold_cl_info):
        """Aggregate confident learning info across all folds."""
        aggregated = {}
        if not fold_cl_info:
            return aggregated

        first_fold = list(fold_cl_info.keys())[0]
        model_names = fold_cl_info[first_fold].keys()

        for model_name in model_names:
            total_removed, removal_percentages = [], []

            for fold_num in fold_cl_info.keys():
                cl_info = fold_cl_info[fold_num].get(model_name, {})
                total_removed.append(cl_info.get("total_removed_count", 0))
                removal_percentages.append(cl_info.get("total_removal_percentage", 0))

            aggregated[model_name] = {
                "total_removed_count": int(np.mean(total_removed)),
                "total_removal_percentage": np.mean(removal_percentages),
                "total_removed_count_std": np.std(total_removed),
                "total_removal_percentage_std": np.std(removal_percentages),
            }

        return aggregated
