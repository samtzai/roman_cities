# K-Fold Cross-Validation Update

## Summary

The `run_dual_analysis()` function in [run_analysis.py](run_analysis.py) has been updated to use **k-fold cross-validation by default**. This provides proper train/validation/test splits and more realistic performance metrics.

## What Changed?

### Before (Training on ALL data)
```python
# run_dual_analysis() - OLD BEHAVIOR
# 1. Train models on entire dataset
# 2. Test models on same entire dataset
# 3. Risk of overfitting
# 4. Optimistic metrics
```

### After (K-Fold Cross-Validation)
```python
# run_dual_analysis() - NEW BEHAVIOR (default)
# 1. Split data into 5 folds
# 2. For each fold:
#    - Train on 4 folds (80% of data)
#    - Test on 1 fold (20% of data) - UNSEEN during training
# 3. Aggregate metrics across all folds
# 4. Realistic metrics with confidence intervals
```

## How It Works

### K-Fold Process (5 Folds)
```
Dataset (50 cities) → Split into 5 folds (10 cities each)

Iteration 1:  Train=[Fold2,3,4,5]  Test=[Fold1]  → Metrics1
Iteration 2:  Train=[Fold1,3,4,5]  Test=[Fold2]  → Metrics2
Iteration 3:  Train=[Fold1,2,4,5]  Test=[Fold3]  → Metrics3
Iteration 4:  Train=[Fold1,2,3,5]  Test=[Fold4]  → Metrics4
Iteration 5:  Train=[Fold1,2,3,4]  Test=[Fold5]  → Metrics5

Final: Aggregate(Metrics1-5) → Mean ± Std
```

### Train/Val/Test Breakdown
- **Training Set**: 80% of data (4 out of 5 folds)
- **Validation/Test Set**: 20% of data (1 out of 5 folds)
- **Each city**: Used for testing exactly once
- **No data leakage**: Test data never seen during training

## Usage

### Run with K-Fold (Default - Recommended)
```bash
python3 run_analysis.py
```

or

```python
from src.fit_model import run_dual_analysis

# K-fold enabled by default
results = run_dual_analysis()
```

### Run without K-Fold (Legacy Behavior)
```python
from src.fit_model import run_dual_analysis

# Disable k-fold to use old behavior
results = run_dual_analysis(use_kfold=False)
```

### Run on Specific Dataset
```python
from src.fit_model import run_dual_analysis

datasets = {
    'muller98': 'data/muller98.xlsx'
}

results = run_dual_analysis(datasets=datasets, use_kfold=True)
```

## Output Structure

### With K-Fold
```
outs/
├── muller98_kfold/
│   ├── fold_1/
│   │   ├── original/
│   │   ├── 1st_degree_polynomial/
│   │   ├── random_forest/
│   │   └── ...
│   ├── fold_2/
│   ├── fold_3/
│   ├── fold_4/
│   ├── fold_5/
│   ├── roman_cities_corrected_coordinates_folds.xlsx  ← Contains 'Fold' column
│   └── model_results_report_muller98_folds.pdf        ← Aggregated metrics
├── madrid98_kfold/
└── greacus98_kfold/
```

### Excel Output
The corrected coordinates file includes a **Fold** column:
```
City     | Ptolemy_Lat | Modern_Lat | Fold | Corrected_Lat_RF | ...
---------|-------------|------------|------|------------------|----
Rome     | 41.9        | 41.9       | 1    | 41.85           | ...
Athens   | 37.9        | 37.9       | 3    | 37.92           | ...
Sparta   | 37.0        | 37.1       | 3    | 37.08           | ...
```

Each city was tested when its fold number came up (e.g., Rome tested in iteration 1).

## Metrics Output

### K-Fold Metrics (More Realistic)
```
Model: Random Forest
  MAE_lat: 0.22 ± 0.05°  ← Mean across 5 folds ± Std
  MAE_lon: 0.18 ± 0.04°
  R2_lat:  0.94 ± 0.03
  R2_lon:  0.96 ± 0.02
```

These metrics are computed on **validation/test data only** (data not seen during training).

### Legacy Metrics (Potentially Optimistic)
```
Model: Random Forest
  MAE_lat: 0.15°  ← Computed on same data used for training
  MAE_lon: 0.12°
  R2_lat:  0.98
  R2_lon:  0.99
```

## Benefits

✓ **No Overfitting**: Test data never seen during training  
✓ **Realistic Metrics**: Performance on unseen data  
✓ **Confidence Intervals**: Standard deviation shows consistency  
✓ **Fair Evaluation**: Every city gets an unbiased prediction  
✓ **Better Model Selection**: Compare models on validation performance  

## Configuration

K-fold parameters are controlled in the config:
```python
from src.config import AnalysisConfig, ConfidentLearningConfig

config = AnalysisConfig()
config.confident_learning = ConfidentLearningConfig(
    enabled=True,
    cv_folds=10,      # Change number of folds (default: 5)
    random_state=42   # For reproducibility
)
```

## Files Modified

1. **[src/data_loader.py](src/data_loader.py)**: Added fold management methods
2. **[src/analysis_pipeline.py](src/analysis_pipeline.py)**: Added fold-based analysis workflow
3. **[src/fit_model.py](src/fit_model.py)**: Updated `run_dual_analysis()` to use k-fold by default
4. **[src/cli.py](src/cli.py)**: Added `--use-folds` command-line flag

## Related Documentation

- [FOLD_BASED_ANALYSIS.md](FOLD_BASED_ANALYSIS.md) - Detailed documentation
- [FOLD_VISUALIZATION.md](FOLD_VISUALIZATION.md) - Visual diagrams
- [example_fold_analysis.py](example_fold_analysis.py) - Usage examples
- [test_fold_analysis.py](test_fold_analysis.py) - Test script

## Quick Start

Simply run:
```bash
python3 run_analysis.py
```

The script now uses k-fold cross-validation by default, providing proper train/validation/test results!
