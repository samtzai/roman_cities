#!/usr/bin/env python3
"""
Example script demonstrating how to use confident learning with Roman Cities analysis.

This script shows how to:
1. Enable confident learning in the configuration
2. Configure different outlier detection methods
3. Run analysis with confident learning
4. Interpret the results
"""

from src.analysis_pipeline import AnalysisPipeline
from src.config import AnalysisConfig, ConfidentLearningConfig


def example_confident_learning_iqr():
    """Example using IQR method for outlier detection."""
    print("=" * 60)
    print("Example 1: Confident Learning with IQR Method")
    print("=" * 60)
    
    # Create confident learning configuration with IQR method
    cl_config = ConfidentLearningConfig(
        enabled=True,
        outlier_method="iqr",
        iqr_factor=1.5,  # Standard IQR factor
        cv_folds=5,
        random_state=42
    )
    
    # Create analysis configuration
    config = AnalysisConfig()
    config.confident_learning = cl_config
    
    # Run analysis
    pipeline = AnalysisPipeline(config)
    
    # Use a smaller dataset for demonstration
    input_file = "data/roman_cities_93_curated_muller.xlsx"
    output_dir = "outs/confident_learning_iqr_example"
    
    try:
        report_path = pipeline.run_analysis(input_file, output_dir)
        print(f"\nAnalysis completed successfully!")
        print(f"Report generated at: {report_path}")
        print(f"Check the report for confident learning statistics.")
    except Exception as e:
        print(f"Analysis failed: {e}")


def example_confident_learning_zscore():
    """Example using Z-score method for outlier detection."""
    print("\n" + "=" * 60)
    print("Example 2: Confident Learning with Z-Score Method")
    print("=" * 60)
    
    # Create confident learning configuration with Z-score method
    cl_config = ConfidentLearningConfig(
        enabled=True,
        outlier_method="zscore",
        zscore_threshold=2.5,  # More conservative threshold
        cv_folds=3,  # Fewer folds for smaller datasets
        random_state=42
    )
    
    # Create analysis configuration
    config = AnalysisConfig()
    config.confident_learning = cl_config
    
    # Run analysis
    pipeline = AnalysisPipeline(config)
    
    input_file = "data/roman_cities_93_curated_madrid.xlsx"
    output_dir = "outs/confident_learning_zscore_example"
    
    try:
        report_path = pipeline.run_analysis(input_file, output_dir)
        print(f"\nAnalysis completed successfully!")
        print(f"Report generated at: {report_path}")
        print(f"Check the report for confident learning statistics.")
    except Exception as e:
        print(f"Analysis failed: {e}")


def example_confident_learning_percentile():
    """Example using percentile method for outlier detection."""
    print("\n" + "=" * 60)
    print("Example 3: Confident Learning with Percentile Method")
    print("=" * 60)
    
    # Create confident learning configuration with percentile method
    cl_config = ConfidentLearningConfig(
        enabled=True,
        outlier_method="percentile",
        percentile_threshold=90.0,  # Remove top 10% of errors
        cv_folds=5,
        random_state=42
    )
    
    # Create analysis configuration
    config = AnalysisConfig()
    config.confident_learning = cl_config
    
    # Run analysis
    pipeline = AnalysisPipeline(config)
    
    input_file = "data/roman_cities_93_curated_vaticana.xlsx"
    output_dir = "outs/confident_learning_percentile_example"
    
    try:
        report_path = pipeline.run_analysis(input_file, output_dir)
        print(f"\nAnalysis completed successfully!")
        print(f"Report generated at: {report_path}")
        print(f"Check the report for confident learning statistics.")
    except Exception as e:
        print(f"Analysis failed: {e}")


def example_without_confident_learning():
    """Example without confident learning for comparison."""
    print("\n" + "=" * 60)
    print("Example 4: Traditional Analysis (No Confident Learning)")
    print("=" * 60)
    
    # Create configuration with confident learning disabled
    cl_config = ConfidentLearningConfig(enabled=False)
    
    config = AnalysisConfig()
    config.confident_learning = cl_config
    
    # Run analysis
    pipeline = AnalysisPipeline(config)
    
    input_file = "data/roman_cities_93_curated_muller.xlsx"
    output_dir = "outs/traditional_analysis_example"
    
    try:
        report_path = pipeline.run_analysis(input_file, output_dir)
        print(f"\nAnalysis completed successfully!")
        print(f"Report generated at: {report_path}")
        print(f"Compare this with confident learning results to see the difference.")
    except Exception as e:
        print(f"Analysis failed: {e}")


def main():
    """Run all examples to demonstrate confident learning."""
    print("Confident Learning Examples for Roman Cities Analysis")
    print("====================================================")
    print()
    print("This script demonstrates how to use confident learning to improve")
    print("model training by removing outliers with high residuals.")
    print()
    print("Three outlier detection methods are available:")
    print("1. IQR (Interquartile Range) - removes values outside Q1-1.5*IQR to Q3+1.5*IQR")
    print("2. Z-Score - removes values with |z-score| > threshold")
    print("3. Percentile - removes values above a certain percentile threshold")
    print()
    
    # Run examples
    try:
        example_confident_learning_iqr()
        example_confident_learning_zscore()
        example_confident_learning_percentile()
        example_without_confident_learning()
        
        print("\n" + "=" * 60)
        print("All examples completed!")
        print("=" * 60)
        print("\nTo use confident learning in your own analysis:")
        print("1. Create a ConfidentLearningConfig with desired parameters")
        print("2. Set it in your AnalysisConfig")
        print("3. Run the analysis as usual")
        print("4. Check the generated report for filtering statistics")
        print("\nRecommendations:")
        print("- Start with IQR method (iqr_factor=1.5) for balanced filtering")
        print("- Use Z-score method (threshold=2.0-3.0) for more statistical control")
        print("- Use percentile method (90-95%) for removing worst predictions")
        print("- Compare results with and without confident learning")
        
    except KeyboardInterrupt:
        print("\nExecution interrupted by user.")
    except Exception as e:
        print(f"\nUnexpected error: {e}")


if __name__ == "__main__":
    main()