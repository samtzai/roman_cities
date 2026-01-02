"""
Example: How to use fold-based analysis with the Roman Cities analysis pipeline.
"""

from src.analysis_pipeline import AnalysisPipeline
from src.config import AnalysisConfig, ConfidentLearningConfig

# Example 1: Basic fold-based analysis
# =====================================
print("Example 1: Basic fold-based analysis")
print("=" * 60)

config = AnalysisConfig()
pipeline = AnalysisPipeline(config)

# Run fold-based analysis on a dataset
# This will:
# 1. Split data into 5 folds (default)
# 2. For each fold: train on 4 folds, test on 1 fold
# 3. Generate plots and metrics for each fold
# 4. Aggregate results across all folds
input_file = "data/muller98.xlsx"
output_dir = "outs/muller98_folds"

report_path = pipeline.run_analysis(
    input_file=input_file,
    output_dir=output_dir,
    use_folds=True  # Enable fold-based analysis
)
print(f"Report generated at: {report_path}")


# Example 2: Fold-based analysis with custom number of folds
# ===========================================================
print("\nExample 2: Custom number of folds with confident learning")
print("=" * 60)

# Configure with custom number of folds
custom_config = AnalysisConfig()
custom_config.confident_learning = ConfidentLearningConfig(
    enabled=True,
    cv_folds=10,  # Use 10 folds instead of default 5
    random_state=42
)

pipeline_custom = AnalysisPipeline(custom_config)

# Run analysis
report_path = pipeline_custom.run_analysis(
    input_file="data/madrid98.xlsx",
    output_dir="outs/madrid98_10folds",
    use_folds=True
)
print(f"Report generated at: {report_path}")


# Example 3: Regular analysis (no folds) for comparison
# ======================================================
print("\nExample 3: Regular analysis (no folds)")
print("=" * 60)

# This is the original behavior - trains on all data
report_path = pipeline.run_analysis(
    input_file="data/greacus98.xlsx",
    output_dir="outs/greacus98_no_folds",
    use_folds=False  # Disable fold-based analysis (default)
)
print(f"Report generated at: {report_path}")


# Example 4: Using CLI
# ====================
print("\nExample 4: Using CLI for fold-based analysis")
print("=" * 60)
print("From command line, run:")
print("  python -m src.cli -i data/muller98.xlsx -o outs/muller98_folds --use-folds")
print("\nThis will:")
print("  - Load the data")
print("  - Split into folds")
print("  - Train models on k-1 folds")
print("  - Test on the remaining fold")
print("  - Repeat for all folds")
print("  - Generate aggregated report with mean and std of metrics")
