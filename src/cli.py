#!/usr/bin/env python3
"""
Command-line interface for Roman Cities analysis.
"""

import argparse
import sys
from pathlib import Path

from .analysis_pipeline import AnalysisPipeline
from .config import DEFAULT_CONFIG, AnalysisConfig


def main():
    """Main command-line interface."""
    parser = argparse.ArgumentParser(
        description="Roman Cities Coordinate Transformation Analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run comparative analysis (baseline vs enhanced with k-fold)
  python -m src.cli --comparative

  # Run analysis on a single file
  python -m src.cli -i data/muller.xlsx -o output/muller

  # Run with fold-based cross-validation
  python -m src.cli -i data/muller.xlsx -o output/muller --use-folds

  # Run with spatial cross-validation
  python -m src.cli -i data/muller.xlsx -o output/muller --use-folds --spatial-cv --n-regions 4

  # Run batch analysis on all default datasets
  python -m src.cli --batch
        """
    )

    parser.add_argument("-i", "--input", type=str, help="Path to input Excel file")
    parser.add_argument("-o", "--output", type=str, help="Output directory")
    parser.add_argument("--batch", action="store_true", help="Run analysis on all default datasets")
    parser.add_argument("--comparative", action="store_true", help="Run comparative analysis (baseline vs enhanced)")

    parser.add_argument("--test-coords", nargs="*", help='Test coordinates as "lat,lon" pairs')
    parser.add_argument(
        "--models", nargs="*",
        choices=["polynomial1", "polynomial2", "polynomial3", "rf", "xgboost", "spline",
                 "neural_net", "gpr", "ptolemaic_affine", "ensemble"],
        help="Select specific models (default: all)",
    )

    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose output")
    parser.add_argument("--use-folds", action="store_true", help="Use k-fold cross-validation")
    parser.add_argument("--spatial-cv", action="store_true", help="Use spatial (region-based) cross-validation")
    parser.add_argument("--n-regions", type=int, default=4, help="Number of spatial regions")

    parser.add_argument("--no-features", action="store_true", help="Disable feature engineering")
    parser.add_argument("--confident-learning", action="store_true", help="Enable confident learning")

    args = parser.parse_args()

    if args.comparative:
        from .fit_model import run_comparative_analysis
        run_comparative_analysis(
            input_file=args.input,
            output_dir=args.output,
            use_folds=args.use_folds,
        )
        return

    if not args.batch and (not args.input or not args.output):
        parser.error("Either --batch or both --input and --output must be specified")

    config = _create_config(args)
    pipeline = AnalysisPipeline(config)

    try:
        if args.batch:
            print("Running batch analysis on all default datasets...")
            reports = pipeline.run_batch_analysis()
            print("\nBatch Analysis Results:")
            print("=" * 50)
            for dataset, report_path in reports.items():
                status = f"OK: {report_path}" if report_path else "FAILED"
                print(f"  {dataset}: {status}")
        else:
            print(f"Running analysis on {args.input}")
            report_path = pipeline.run_analysis(args.input, args.output, use_folds=args.use_folds)
            print(f"Analysis complete: {report_path}")

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


def _create_config(args):
    """Create analysis configuration from command-line arguments."""
    config = AnalysisConfig()

    if args.test_coords:
        test_coords = []
        for coord_str in args.test_coords:
            try:
                lat, lon = map(float, coord_str.split(","))
                test_coords.append((lat, lon))
            except ValueError:
                raise ValueError(f"Invalid coordinate format: {coord_str}. Use 'lat,lon'.")
        config.test_coordinates = test_coords

    if args.models:
        model_mapping = {
            "polynomial1": "1st Degree Polynomial",
            "polynomial2": "2nd Degree Polynomial",
            "polynomial3": "3rd Degree Polynomial",
            "rf": "Random Forest",
            "xgboost": "XGBoost",
            "spline": "Spline",
            "neural_net": "Neural Network",
            "gpr": "Gaussian Process",
            "ptolemaic_affine": "Ptolemaic Affine",
            "ensemble": "Ensemble Stack",
        }
        selected = {}
        for key in args.models:
            name = model_mapping[key]
            if name in config.models:
                selected[name] = config.models[name]
        config.models = selected

    if args.spatial_cv:
        config.spatial_cv.use_spatial_cv = True
        config.spatial_cv.n_regions = args.n_regions

    if args.no_features:
        config.features.use_coast_distance = False
        config.features.use_intercity_distances = False
        config.features.use_elevation = False

    if args.confident_learning:
        config.confident_learning.enabled = True

    return config


if __name__ == "__main__":
    main()
