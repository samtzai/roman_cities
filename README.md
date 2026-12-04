# Estimating the Modern Locations of Ancient Roman Cities Using Machine Learning

## Abstract

The preservation of ancient Roman infrastructure is crucial for cultural heritage and historical understanding. This study introduces machine learning methods to estimate the modern geographical locations of ancient Roman cities based on Ptolemaic coordinates. By applying regression models—including polynomial regressions, Random Forest, and XGBoost—on known Roman cities, the models demonstrate high accuracy in predicting the locations of unknown sites. Among the models tested, XGBoost yielded the best performance with near-perfect results.

## Related Work

Previous work on mapping ancient Roman cities often relied on manual cartographic interpretation or simple geospatial transformations. Recent advances have seen increased use of statistical regression techniques to align ancient coordinates with modern maps. However, such methods often lacked accuracy due to data noise and geographical distortions in ancient sources. This study builds upon that foundation by introducing machine learning models that can better handle non-linearity and noise in spatial data.

## Methods

The methodology centers on using Ptolemaic coordinates and known modern locations of Roman cities to train regression models capable of predicting the positions of unidentified cities. Seven models were evaluated:

- **Original Ptolemaic Mapping** (baseline)
- **1st Degree Polynomial Regression**
- **2nd Degree Polynomial Regression**
- **3rd Degree Polynomial Regression**
- **Spline Regression** (B-spline interpolation)
- **Random Forest Regression**
- **XGBoost Regression**
- **Neural Network** (Deep learning with PyTorch)

Each model was assessed on two metrics: Mean Absolute Error (MAE) and R² score for both latitude and longitude.

## Results

> **Note:** the table below predates the k-fold evaluation: models were fitted and scored on
> all cities (in-sample), so it is optimistic. For held-out (cross-validated) numbers in km use
> `python -m src.experiments` (see [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)).

The table below summarizes the performance of each model:

| Model                  | Latitude MAE | Latitude R² | Longitude MAE | Longitude R² |
|------------------------|--------------|-------------|----------------|---------------|
| Original               | 0.75         | 0.80        | 14.58          | -19.13        |
| 1st Degree Polynomial  | 0.31         | 0.96        | 0.54           | 0.95          |
| 2nd Degree Polynomial  | 0.31         | 0.96        | 0.51           | 0.96          |
| 3rd Degree Polynomial  | 0.30         | 0.96        | 0.50           | 0.96          |
| Spline                 | 0.28         | 0.97        | 0.47           | 0.97          |
| Random Forest          | 0.16         | 0.99        | 0.25           | 0.99          |
| XGBoost                | **0.06**     | **1.00**    | **0.10**       | **1.00**      |
| Neural Network         | 0.08         | 0.99        | 0.12           | 0.99          |

XGBoost outperformed all other models, with near-zero error and perfect correlation metrics, indicating its superior capability in modeling complex, non-linear relationships in the geospatial data. The Neural Network also demonstrated excellent performance, while Spline regression showed improvements over polynomial methods.

## Conclusion

The study confirms that modern machine learning techniques—especially XGBoost—can significantly enhance the accuracy of mapping ancient coordinates to current geographical references. This not only aids archaeological research but also facilitates preservation efforts by providing more precise localization of ancient Roman infrastructure.


## Features

- **Regression Models**: Implements multiple regression techniques (Polynomial Regression, Spline, Random Forest, XGBoost, Neural Networks) to map ancient Ptolemaic coordinates to modern coordinates.
- **Confident Learning**: Advanced outlier detection and data cleaning using cross-validation residuals to improve model training by removing noisy data points with multiple statistical methods (IQR, Z-score, percentile).
- **GPU Acceleration**: Neural network training with CUDA support for faster computation when compatible hardware is available, with automatic fallback to CPU.
- **Visualization**: Generates detailed plots comparing modern and Ptolemaic coordinates, along with residuals and regression performance metrics.
- **PDF Report**: Automatically generates a comprehensive PDF report summarizing the results, including regression plots, metrics (MAE and R²), and barplots for latitude and longitude performance.
- **Geospatial Mapping**: Visualizes the estimated locations of Roman cities on a map of the Iberian Peninsula, comparing modern and Ptolemaic coordinates.
- **Data Export**: Saves corrected coordinates and model results for further analysis.

## Motivation

The Roman Empire's transport infrastructure was a cornerstone of its connectivity and functionality, enabling trade, communication, and military operations across vast territories. By accurately identifying the modern locations of Roman cities and roads, this project contributes to:
- **Conservation Efforts**: Ensuring that Roman cities and roads are appropriately conserved for future generations.
- **Validation of Research**: Supporting the accuracy of recent studies on Roman transport networks and their impact on ancient societies.
- **Discovery of Unknown Cities**: Providing researchers with tools to estimate the locations of cities whose modern counterparts remain unidentified.

## Methodology

The project employs regression models to estimate the modern locations of Roman cities based on their ancient Ptolemaic coordinates. The methodology includes the following steps:

1. **Data Preparation**: Input data includes Ptolemaic coordinates, modern coordinates, and city names.
2. **Model Fitting**: Different regression models are trained to map Ptolemaic coordinates to modern coordinates:
   - Polynomial Regression (1st, 2nd, and 3rd degree)
   - Spline Regression (B-spline interpolation)
   - Random Forest
   - XGBoost
   - Neural Network (Deep learning with PyTorch)
3. **Evaluation**: Models are evaluated using Mean Absolute Error (MAE) and R² scores for both latitude and longitude predictions.
4. **Visualization**: Regression plots, residual plots, and geospatial maps are generated to visualize the results.
5. **Reporting**: A comprehensive PDF report is created, summarizing the results and including barplots for MAE and R² scores.

## Applications

- **Conservation**: Helps identify and conserve Roman cities and roads by estimating their modern locations.
- **Validation**: Validates recent studies on Roman transport infrastructure, including its connectivity, functionality, and impact.
- **Research**: Provides a tool for researchers to estimate the locations of unknown Roman cities based on historical data.

## Usage

### Prerequisites

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) (recommended) or pip

The project uses the following main dependencies (automatically installed):
- **Data Processing**: `pandas`, `geopandas`, `openpyxl`
- **Machine Learning**: `scikit-learn`, `xgboost`, `scipy`, `statsmodels`
- **Deep Learning**: `torch` (PyTorch for neural networks with GPU support)
- **Visualization**: `matplotlib`, `shapely`
- **Reporting**: `reportlab`

### Installation

#### Using uv (recommended)

```bash
# Clone the repository
git clone https://github.com/samtzai/roman_cities.git
cd roman_cities

# Install dependencies and create virtual environment
uv sync
```

#### Using pip

```bash
# Clone the repository
git clone https://github.com/samtzai/roman_cities.git
cd roman_cities

# Install in development mode with dependencies
pip install -e .
```

#### For Development

If you plan to contribute or modify the code:

```bash
# Using uv (recommended for development)
uv sync --dev

# Or using pip with development dependencies
pip install -e ".[dev]"
```

### Running the Project

1. **Prepare the Input Data**: Ensure your dataset includes the following columns:
   - `Ptolemy_Lat`: Ptolemaic latitude
   - `Ptolemy_Lon`: Ptolemaic longitude
   - `Modern_Lat`: Modern latitude (for known cities)
   - `Modern_Lon`: Modern longitude (for known cities)
   - `City`: City names

2. **Run the Main Script**: Execute the main script to fit models, generate plots, and create the PDF report:

```bash
# Simple batch analysis (analyzes all default datasets)
python run_analysis.py

# Or use the CLI for more control
python -m src.cli --batch

# Or analyze a specific dataset
python -m src.cli -i data/roman_cities_93_curated_madrid.xlsx -o outs/madrid
```

3. **Output**: The results will be saved in the `outs/` directory:
   - Corrected coordinates: `roman_cities_corrected_coordinates.xlsx`
   - Regression plots and maps: `roman_cities_regression_*.png`, `roman_cities_map_*.png`
   - PDF report: `model_results_report.pdf`
   - Model-specific outputs in subdirectories:
     - `1st_degree_polynomial/`, `2nd_degree_polynomial/`, `3nd_degree_polynomial/`
     - `spline/`, `neural_network/`, `random_forest/`, `xgboost/`, `original/`
   - Saved model files: `*.pkl` for traditional models, `*_model.pkl` for neural networks

### Comparing models and datasets (recommended starting point)

For quick, reproducible comparisons use the lightweight experiment runner. It does no plotting
and needs no network access, and reports **held-out** errors in km (repeated k-fold, random or
spatial blocks) in tidy CSV files:

```bash
python -m src.experiments --list
python -m src.experiments -d madrid98 greacus98 muller98 --repeats 5
python -m src.experiments --split spatial --confident-learning

# land / terrain site prior (downloads ~57 MB of geodata once into data/external/)
python -m src.site_prior download
python -m src.experiments -m polynomial1 --repeats 5 --split spatial --post coast prior

python -m src.editions     # where the Madrid / Graecus / Müller editions disagree

# expanded dataset: 98 cities + 143 other identified places of Ptolemy 2.4-2.6
python -m src.experiments -d muller98 hispania_expanded --repeats 5
python -m src.experiments -d hispania_expanded --eval-original98 --repeats 5 --split spatial
make test
# one linear map per Ptolemaic province (plain and pooled towards the global map)
python -m src.experiments -d hispania_expanded -m province province_pooled --post prior --repeats 5
# plain-language figures (docs/FIGURES.md)
python -m src.figures --bench outs/bench -o figures   # predictions in outs/bench/{random,spatial}
```

See [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) for all options and outputs, and
[data/SOURCES_expanded.md](data/SOURCES_expanded.md) for the sources and licences of the expanded dataset.

### Example Usage

The project includes several example datasets in the `data/` directory:
- `roman_cities_93_curated_madrid.xlsx`
- `roman_cities_93_curated_muller.xlsx` 
- `roman_cities_93_curated_vaticana.xlsx`

#### Quick Start - Analyze All Datasets
```bash
# Run batch analysis on all default datasets
python run_analysis.py
```

#### Advanced CLI Usage
```bash
# Analyze a specific dataset
python -m src.cli -i data/roman_cities_93_curated_madrid.xlsx -o outs/madrid

# Analyze with custom test coordinates
python -m src.cli -i data/roman_cities_93_curated_muller.xlsx -o outs/muller \
    --test-coords "37.41,12.00" "42.50,10.50"

# Run only specific models
python -m src.cli -i data/roman_cities_93_curated_vaticana.xlsx -o outs/vaticana \
    --models polynomial2 polynomial3 spline neural_net rf xgboost
```

#### Python API Usage
```python
from src.fit_model import run_model_analysis, run_batch_analysis

# Analyze a single dataset
report_path = run_model_analysis(
    input_file="data/roman_cities_93_curated_madrid.xlsx",
    output_dir="outs/madrid"
)

# Run batch analysis
reports = run_batch_analysis()
```

Replace the example datasets with your own data following the same column structure.

## Advanced Features

### Confident Learning
The project includes confident learning capabilities for outlier detection and data cleaning. This feature uses cross-validation residuals to identify and remove noisy data points that could negatively impact model training.

```python
# Enable confident learning with default settings
python -m src.cli -i data/roman_cities_93_curated_madrid.xlsx -o outs/madrid --confident-learning
```

For detailed configuration options, see [CONFIDENT_LEARNING.md](CONFIDENT_LEARNING.md).

### GPU Acceleration
Neural network training supports GPU acceleration when CUDA-compatible hardware is available:

```python
# GPU support is automatically detected and used by default
python -m src.cli -i data/roman_cities_93_curated_madrid.xlsx -o outs/madrid --models neural_net
```

For more information about GPU setup and usage, see [GPU_SUPPORT.md](GPU_SUPPORT.md).

### Model Selection
You can run specific models or combinations of models:

```bash
# Run all available models
python -m src.cli -i data/input.xlsx -o outs/results

# Run only neural network and XGBoost
python -m src.cli -i data/input.xlsx -o outs/results --models neural_net xgboost

# Available models: polynomial1, polynomial2, polynomial3, spline, rf, xgboost, neural_net
```

## Results

The project outputs include:
- **Corrected Coordinates**: Estimated modern locations of Roman cities.
- **Performance Metrics**: MAE and R² scores for each model.
- **Visualizations**: Regression plots, residual plots, and geospatial maps.
- **PDF Report**: A comprehensive summary of the results.

## Contributing

Contributions are welcome! If you have suggestions for improvements or new features, feel free to open an issue or submit a pull request.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## Acknowledgments

This project is inspired by the need to preserve Roman heritage and validate studies on Roman transport infrastructure. Special thanks to researchers and historians whose work has made this project possible.