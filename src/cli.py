#!/usr/bin/env python3
"""
Command-line interface for Roman Cities analysis.

This script provides a convenient command-line interface for running
the Roman cities coordinate transformation analysis.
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
  # Run analysis on a single file
  python -m src.cli -i data/muller.xlsx -o output/muller

  # Run batch analysis on all default datasets
  python -m src.cli --batch

  # Run analysis with custom test coordinates
  python -m src.cli -i data/muller.xlsx -o output/muller --test-coords 37.41,12.00 42.50,10.50
        """
    )
    
    # Input/output arguments
    parser.add_argument(
        '-i', '--input', 
        type=str,
        help='Path to input Excel file with Roman cities data'
    )
    parser.add_argument(
        '-o', '--output',
        type=str,
        help='Output directory for results'
    )
    
    # Batch processing
    parser.add_argument(
        '--batch',
        action='store_true',
        help='Run analysis on all default datasets'
    )
    
    # Configuration options
    parser.add_argument(
        '--test-coords',
        nargs='*',
        help='Test coordinates as "lat,lon" pairs (e.g., "37.41,12.00" "42.50,10.50")'
    )
    
    # Model selection
    parser.add_argument(
        '--models',
        nargs='*',
        choices=['polynomial1', 'polynomial2', 'polynomial3', 'rf', 'xgboost', 'spline', 'neural_net'],
        help='Select specific models to run (default: all models)'
    )
    
    # Verbosity
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Enable verbose output'
    )
    
    # Fold-based analysis
    parser.add_argument(
        '--use-folds',
        action='store_true',
        help='Perform fold-based cross-validation analysis (trains on k-1 folds, tests on 1 fold)'
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.batch and (not args.input or not args.output):
        parser.error("Either --batch or both --input and --output must be specified")
    
    # Create configuration
    config = create_config(args)
    
    # Create pipeline
    pipeline = AnalysisPipeline(config)
    
    try:
        if args.batch:
            print("Running batch analysis on all default datasets...")
            reports = pipeline.run_batch_analysis()
            
            print("\nBatch Analysis Results:")
            print("=" * 50)
            for dataset, report_path in reports.items():
                if report_path:
                    print(f"✓ {dataset.capitalize()}: {report_path}")
                else:
                    print(f"✗ {dataset.capitalize()}: Failed")
        else:
            print(f"Running analysis on {args.input}")
            report_path = pipeline.run_analysis(args.input, args.output, use_folds=args.use_folds)
            print(f"✓ Analysis complete: {report_path}")
            
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


def create_config(args):
    """Create analysis configuration from command-line arguments."""
    config = AnalysisConfig()
    
    # Parse test coordinates
    if args.test_coords:
        test_coords = []
        for coord_str in args.test_coords:
            try:
                lat, lon = map(float, coord_str.split(','))
                test_coords.append((lat, lon))
            except ValueError:
                raise ValueError(f"Invalid coordinate format: {coord_str}. Use 'lat,lon' format.")
        config.test_coordinates = test_coords
    
    # Filter models if specified
    if args.models:
        model_mapping = {
            'polynomial1': '1st Degree Polynomial',
            'polynomial2': '2nd Degree Polynomial', 
            'polynomial3': '3nd Degree Polynomial',
            'rf': 'Random Forest',
            'xgboost': 'XGBoost',
            'spline': 'Spline',
            'neural_net': 'Neural Network'
        }
        
        selected_models = {}
        for model_key in args.models:
            model_name = model_mapping[model_key]
            if model_name in config.models:
                selected_models[model_name] = config.models[model_name]
        
        config.models = selected_models
    
    return config


if __name__ == "__main__":
    main()