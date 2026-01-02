# Visual Guide: Fold-Based Cross-Validation

## Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                    Input: Excel File                        │
│                  (All Roman Cities Data)                    │
└─────────────────────────────────────────────────────────────┘
                             ↓
┌─────────────────────────────────────────────────────────────┐
│              Add Fold Column (KFold Split)                  │
│  City      | Ptolemy_Lat | ... | Fold                      │
│  Rome      | 41.9        | ... | 1                         │
│  Athens    | 37.9        | ... | 3                         │
│  Sparta    | 37.0        | ... | 3                         │
│  Corinth   | 37.9        | ... | 5                         │
│  ...       | ...         | ... | ...                       │
└─────────────────────────────────────────────────────────────┘
                             ↓
┌─────────────────────────────────────────────────────────────┐
│                  Process Each Fold                          │
└─────────────────────────────────────────────────────────────┘

    ┌─────────── Fold 1 ──────────┐
    │  Train: Folds 2,3,4,5       │
    │  Test:  Fold 1              │
    │  ↓                           │
    │  Fit Models → Predict       │
    │  ↓                           │
    │  Generate Plots & Metrics   │
    └─────────────────────────────┘

    ┌─────────── Fold 2 ──────────┐
    │  Train: Folds 1,3,4,5       │
    │  Test:  Fold 2              │
    │  ↓                           │
    │  Fit Models → Predict       │
    │  ↓                           │
    │  Generate Plots & Metrics   │
    └─────────────────────────────┘

    ┌─────────── Fold 3 ──────────┐
    │  Train: Folds 1,2,4,5       │
    │  Test:  Fold 3              │
    │  ↓                           │
    │  Fit Models → Predict       │
    │  ↓                           │
    │  Generate Plots & Metrics   │
    └─────────────────────────────┘

    ┌─────────── Fold 4 ──────────┐
    │  Train: Folds 1,2,3,5       │
    │  Test:  Fold 4              │
    │  ↓                           │
    │  Fit Models → Predict       │
    │  ↓                           │
    │  Generate Plots & Metrics   │
    └─────────────────────────────┘

    ┌─────────── Fold 5 ──────────┐
    │  Train: Folds 1,2,3,4       │
    │  Test:  Fold 5              │
    │  ↓                           │
    │  Fit Models → Predict       │
    │  ↓                           │
    │  Generate Plots & Metrics   │
    └─────────────────────────────┘

                    ↓
┌─────────────────────────────────────────────────────────────┐
│              Aggregate Results Across Folds                 │
│                                                             │
│  For each model:                                            │
│    MAE_lat = mean([MAE_fold1, ..., MAE_fold5])            │
│    MAE_lat_std = std([MAE_fold1, ..., MAE_fold5])         │
│    R2_lat = mean([R2_fold1, ..., R2_fold5])               │
│    R2_lat_std = std([R2_fold1, ..., R2_fold5])            │
│    ... (same for longitude)                                │
└─────────────────────────────────────────────────────────────┘
                             ↓
┌─────────────────────────────────────────────────────────────┐
│                  Output: PDF Report                         │
│                                                             │
│  - Aggregated metrics (mean ± std)                         │
│  - Example plots from Fold 1                               │
│  - Confident learning info (if enabled)                    │
└─────────────────────────────────────────────────────────────┘
                             ↓
┌─────────────────────────────────────────────────────────────┐
│         Output: Excel File with Predictions                 │
│                                                             │
│  Contains corrected coordinates for all cities              │
│  Each city evaluated when it was in test fold               │
│  Includes "Fold" column for traceability                    │
└─────────────────────────────────────────────────────────────┘
```

## Key Differences: Traditional vs Fold-Based

### Traditional Analysis (use_folds=False)
```
┌──────────────────────────┐
│    All Cities (N=50)     │
└──────────────────────────┘
            ↓
    ┌──────────────┐
    │ Train on All │  ← May overfit!
    └──────────────┘
            ↓
    ┌──────────────┐
    │ Test on All  │  ← Optimistic metrics
    └──────────────┘
            ↓
      Single Report
```

### Fold-Based Analysis (use_folds=True)
```
┌──────────────────────────────────────────┐
│         All Cities (N=50)                │
│  Fold 1 | Fold 2 | Fold 3 | Fold 4 | 5  │
│  (10)   | (10)   | (10)   | (10)   |(10)│
└──────────────────────────────────────────┘
            ↓
    ┌──────────────────┐
    │ Iteration 1:     │
    │ Train: 2,3,4,5   │ ← 40 cities
    │ Test: 1          │ ← 10 cities (unseen!)
    └──────────────────┘
            ↓
    ┌──────────────────┐
    │ Iteration 2:     │
    │ Train: 1,3,4,5   │
    │ Test: 2          │
    └──────────────────┘
            ↓
         (... 3 more iterations)
            ↓
    ┌──────────────────┐
    │  Aggregate:      │
    │  Mean ± Std      │ ← Realistic metrics
    └──────────────────┘
            ↓
      Report with CI
```

## Example Metrics Output

### Traditional Analysis
```
Model: Random Forest
  MAE_lat: 0.15°
  MAE_lon: 0.12°
  R2_lat:  0.98
  R2_lon:  0.99
```
*(May be overly optimistic)*

### Fold-Based Analysis
```
Model: Random Forest
  MAE_lat: 0.22 ± 0.05°  ← Mean ± Std across folds
  MAE_lon: 0.18 ± 0.04°
  R2_lat:  0.94 ± 0.03
  R2_lon:  0.96 ± 0.02
```
*(More realistic estimate with uncertainty)*

## Fold Assignment Example

With 15 cities and 5 folds:
```
City         Fold    Notes
────────────────────────────────────────────
Rome           1     In test set during iteration 1
Athens         3     In test set during iteration 3
Sparta         3     In test set during iteration 3
Corinth        5     In test set during iteration 5
Delphi         4     In test set during iteration 4
Thebes         2     In test set during iteration 2
Argos          5     In test set during iteration 5
Megara         4     In test set during iteration 4
Elis           2     In test set during iteration 2
Olympia        1     In test set during iteration 1
Marathon       4     In test set during iteration 4
Salamis        1     In test set during iteration 1
Plataea        5     In test set during iteration 5
Thermopylae    2     In test set during iteration 2
Leuctra        3     In test set during iteration 3
```

Each city appears in exactly one test set, ensuring:
- ✓ Every city gets an unbiased prediction
- ✓ No data leakage between train and test
- ✓ Fair evaluation of model generalization
