# Fold-Based Cross-Validation Analysis

## Overview

The Roman Cities analysis pipeline now supports fold-based cross-validation analysis. This feature allows you to train models on a subset of the data (k-1 folds) and test on the remaining fold, repeating this process for each fold. This provides a more robust evaluation of model performance and helps detect overfitting.

## Key Features

### 1. DataLoader Enhancements

The `DataLoader` class now includes methods for fold-based data splitting:

- **`add_fold_column(df, fold_column='Fold')`**: Adds a fold assignment column to the dataframe
  - Uses KFold from sklearn with shuffling
  - Configurable number of folds (default: 5)
  - Configurable random state for reproducibility (default: 42)

- **`get_fold_split(df, fold_num, fold_column='Fold')`**: Splits data into train/test based on fold number
  - Returns tuple of (train_df, test_df)
  - Train data contains all folds except fold_num
  - Test data contains only fold_num

### 2. Analysis Pipeline Updates

The `AnalysisPipeline` class has been enhanced with:

- **`run_analysis(input_file, output_dir, use_folds=False)`**: Updated to support fold-based analysis
  - Set `use_folds=True` to enable fold-based cross-validation
  - Set `use_folds=False` (default) for traditional full-dataset training

- **`run_fold_based_analysis(input_file, output_dir)`**: New method that implements fold-based analysis
  - Splits data into folds
  - For each fold:
    - Trains all models on k-1 folds
    - Evaluates on the remaining fold
    - Generates plots and metrics for validation/test data only
  - Aggregates results across all folds (mean and standard deviation)

### 3. CLI Support

The command-line interface now supports the `--use-folds` flag:

```bash
python -m src.cli -i data/muller98.xlsx -o outs/muller98_folds --use-folds
```

## How It Works

### Traditional Analysis (use_folds=False)
1. Load all data
2. Train models on all data points
3. Evaluate on all data points (may overfit)
4. Generate report

### Fold-Based Analysis (use_folds=True)
1. Load all data
2. Assign each row to a fold (1 through k)
3. For fold 1:
   - Train on folds 2, 3, 4, 5
   - Test on fold 1 (validation/test data)
   - Save predictions for fold 1
4. Repeat for folds 2, 3, 4, 5
5. Aggregate metrics (mean ± std) across all folds
6. Generate report with aggregated results

## Configuration

The number of folds is controlled by the `cv_folds` parameter in `ConfidentLearningConfig`:

```python
from src.config import AnalysisConfig, ConfidentLearningConfig

config = AnalysisConfig()
config.confident_learning = ConfidentLearningConfig(
    enabled=True,
    cv_folds=10,  # Use 10 folds
    random_state=42
)

pipeline = AnalysisPipeline(config)
```

## Output Structure

### Fold-Based Analysis Output

```
outs/dataset_folds/
├── fold_1/
│   ├── original/
│   │   └── roman_cities_original_map.png
│   ├── 1st_degree_polynomial/
│   │   └── roman_cities_1degree_map.png
│   ├── random_forest/
│   │   └── roman_cities_rf_map.png
│   └── ...
├── fold_2/
│   └── ...
├── fold_3/
│   └── ...
├── fold_4/
│   └── ...
├── fold_5/
│   └── ...
├── roman_cities_corrected_coordinates_folds.xlsx
└── model_results_report_dataset_folds.pdf
```

### Data File Output

The corrected coordinates file includes a `Fold` column indicating which fold each city was assigned to:

| City | Ptolemy_Lat | Ptolemy_Lon | Modern_Lat | Modern_Lon | Fold | Corrected_Lat_1st_Degree_Polynomial | ... |
|------|-------------|-------------|------------|------------|------|-------------------------------------|-----|
| Rome | 41.9 | 12.5 | 41.9 | 12.5 | 1 | 41.85 | ... |
| Athens | 37.9 | 23.7 | 37.9 | 23.7 | 3 | 37.95 | ... |
| ... | ... | ... | ... | ... | ... | ... | ... |

## Aggregated Metrics

The fold-based analysis provides aggregated metrics across all folds:

- **MAE (Mean Absolute Error)**
  - `mae_lat`: Mean MAE for latitude across all folds
  - `mae_lat_std`: Standard deviation of latitude MAE
  - `mae_lon`: Mean MAE for longitude across all folds
  - `mae_lon_std`: Standard deviation of longitude MAE

- **R² Score**
  - `r2_lat`: Mean R² for latitude across all folds
  - `r2_lat_std`: Standard deviation of latitude R²
  - `r2_lon`: Mean R² for longitude across all folds
  - `r2_lon_std`: Standard deviation of longitude R²

These metrics provide a more realistic estimate of model performance on unseen data.

## Benefits

1. **Reduced Overfitting**: Models are evaluated on data they haven't seen during training
2. **Better Generalization**: Metrics reflect performance on validation/test sets
3. **Robustness**: Aggregated metrics show consistency across different data splits
4. **Confidence Intervals**: Standard deviations provide uncertainty estimates
5. **Fair Comparison**: All cities are used for both training and testing

## Example Usage

See [example_fold_analysis.py](example_fold_analysis.py) for complete examples.

### Quick Start

```python
from src.analysis_pipeline import AnalysisPipeline

pipeline = AnalysisPipeline()

# Run fold-based analysis
report = pipeline.run_analysis(
    input_file="data/muller98.xlsx",
    output_dir="outs/muller98_folds",
    use_folds=True
)
```

### Command Line

```bash
# Regular analysis (trains on all data)
python -m src.cli -i data/muller98.xlsx -o outs/muller98

# Fold-based analysis (trains on k-1 folds, tests on 1 fold)
python -m src.cli -i data/muller98.xlsx -o outs/muller98_folds --use-folds
```

## Notes

- The fold assignment is deterministic (controlled by `random_state`)
- Grid plots are currently skipped in fold-based analysis (can be added if needed)
- The PDF report shows results from fold 1 as representative examples, with aggregated metrics in the summary
- For confident learning, outliers are detected and removed during training for each fold independently
