# Confident Learning for Roman Cities Analysis

This document explains how to use confident learning to improve model training by removing outliers with high residuals.

## Overview

Confident learning is a technique that identifies and removes training data points that are likely to be mislabeled or noisy. In the context of Roman Cities coordinate transformation, it helps remove cities with coordinates that have high prediction errors, which can improve overall model performance.

## How It Works

1. **Initial Model Training**: A temporary model is trained on the full dataset
2. **Cross-Validation Residuals**: Cross-validation is used to calculate unbiased prediction residuals for each data point
3. **Outlier Detection**: Data points with high residuals are identified using statistical methods
4. **Filtered Training**: The final model is trained on the cleaned dataset (outliers removed)

## Configuration

### Basic Usage

```python
from src.config import AnalysisConfig, ConfidentLearningConfig
from src.analysis_pipeline import AnalysisPipeline

# Enable confident learning with default settings
config = AnalysisConfig()
config.confident_learning.enabled = True

pipeline = AnalysisPipeline(config)
```

### Advanced Configuration

```python
# Custom confident learning configuration
cl_config = ConfidentLearningConfig(
    enabled=True,
    outlier_method="iqr",  # Options: "iqr", "zscore", "percentile"
    iqr_factor=1.5,        # For IQR method
    zscore_threshold=2.0,  # For Z-score method
    percentile_threshold=95.0,  # For percentile method
    cv_folds=5,            # Cross-validation folds
    random_state=42        # For reproducibility
)

config = AnalysisConfig()
config.confident_learning = cl_config
```

## Outlier Detection Methods

### 1. IQR (Interquartile Range)
- **Best for**: Balanced outlier removal
- **How it works**: Removes data points outside Q1 - factor×IQR to Q3 + factor×IQR
- **Parameter**: `iqr_factor` (default: 1.5)
- **Recommendation**: Start with factor=1.5, increase for more conservative filtering

```python
cl_config = ConfidentLearningConfig(
    enabled=True,
    outlier_method="iqr",
    iqr_factor=1.5  # Standard box plot outlier definition
)
```

### 2. Z-Score
- **Best for**: Statistical control over outlier definition
- **How it works**: Removes data points with |z-score| > threshold
- **Parameter**: `zscore_threshold` (default: 2.0)
- **Recommendation**: Use 2.0-3.0 depending on desired strictness

```python
cl_config = ConfidentLearningConfig(
    enabled=True,
    outlier_method="zscore",
    zscore_threshold=2.5  # Remove points >2.5 standard deviations from mean
)
```

### 3. Percentile
- **Best for**: Removing worst performing predictions
- **How it works**: Removes data points above the specified percentile
- **Parameter**: `percentile_threshold` (default: 95.0)
- **Recommendation**: Use 90-95% for moderate filtering

```python
cl_config = ConfidentLearningConfig(
    enabled=True,
    outlier_method="percentile",
    percentile_threshold=90.0  # Remove worst 10% of predictions
)
```

## Example Usage

### Command Line
```bash
# Run the demo script
python examples/confident_learning_demo.py
```

### Python Script
```python
from src.config import AnalysisConfig, ConfidentLearningConfig
from src.analysis_pipeline import AnalysisPipeline

# Configure confident learning
cl_config = ConfidentLearningConfig(
    enabled=True,
    outlier_method="iqr",
    iqr_factor=1.5
)

config = AnalysisConfig()
config.confident_learning = cl_config

# Run analysis
pipeline = AnalysisPipeline(config)
report_path = pipeline.run_analysis(
    input_file="data/roman_cities_93_curated_muller.xlsx",
    output_dir="outs/confident_learning_example"
)

print(f"Analysis complete! Report at: {report_path}")
```

## Understanding the Results

### Console Output
When confident learning is enabled, you'll see messages like:
```
Confident learning: Removed 5 outliers (5.4%) from training data
```

### PDF Report
The generated PDF report includes a "Confident Learning Data Filtering" section for each model with:
- Original vs. filtered training set sizes
- Number and percentage of outliers removed
- Outlier detection method used
- List of removed cities (if applicable)

### Saved Files
For each model, confident learning information is saved as:
```
outs/your_output_dir/model_name/model_name_confident_learning_info.json
```

## Best Practices

### 1. Start Conservative
- Begin with IQR method and factor=1.5
- Check results before using more aggressive filtering

### 2. Compare Results
- Always compare confident learning results with traditional training
- Look for improvements in validation metrics

### 3. Domain Knowledge
- Review the list of removed cities in the report
- Ensure that important historical sites aren't being filtered out inappropriately

### 4. Cross-Validation
- Use adequate CV folds (3-5) for reliable residual estimation
- More folds = better estimates but slower computation

### 5. Model-Specific Tuning
- Different models may benefit from different outlier detection methods
- Neural networks might be more sensitive to outliers than tree-based models

## When to Use Confident Learning

### Good Candidates
- Datasets with known measurement errors
- Historical data with uncertain coordinates
- When overfitting to noisy data is suspected
- Small datasets where outliers have disproportionate impact

### Proceed with Caution
- Very small datasets (< 30 samples)
- When all data points are considered highly reliable
- When domain expertise suggests "outliers" are actually important

## Performance Considerations

- **Speed**: Adds computational overhead for cross-validation
- **Memory**: Minimal additional memory usage
- **Accuracy**: Often improves generalization by removing noisy training data

## Troubleshooting

### No Outliers Detected
- Try a less conservative threshold
- Check if your data actually has outliers
- Verify cross-validation is working (check CV folds parameter)

### Too Many Outliers Removed
- Use more conservative thresholds
- Switch to a different outlier detection method
- Review the removed cities list for domain relevance

### Unexpected Results
- Check the confident learning info JSON files
- Compare residual statistics between methods
- Verify your model is training correctly on the filtered data