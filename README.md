# Estimating the Modern Locations of Ancient Roman Cities Using Machine Learning

## Abstract

The preservation of ancient Roman infrastructure is crucial for cultural heritage and historical understanding. This study introduces machine learning methods to estimate the modern geographical locations of ancient Roman cities based on Ptolemaic coordinates. By applying regression models—including polynomial regressions, Random Forest, and XGBoost—on known Roman cities, the models demonstrate high accuracy in predicting the locations of unknown sites. Among the models tested, XGBoost yielded the best performance with near-perfect results.

## Related Work

Previous work on mapping ancient Roman cities often relied on manual cartographic interpretation or simple geospatial transformations. Recent advances have seen increased use of statistical regression techniques to align ancient coordinates with modern maps. However, such methods often lacked accuracy due to data noise and geographical distortions in ancient sources. This study builds upon that foundation by introducing machine learning models that can better handle non-linearity and noise in spatial data.

## Methods

The methodology centers on using Ptolemaic coordinates and known modern locations of Roman cities to train regression models capable of predicting the positions of unidentified cities. Five models were evaluated:

- **Original Ptolemaic Mapping** (baseline)
- **1st Degree Polynomial Regression**
- **2nd Degree Polynomial Regression**
- **Random Forest Regression**
- **XGBoost Regression**

Each model was assessed on two metrics: Mean Absolute Error (MAE) and R² score for both latitude and longitude.

## Results

The table below summarizes the performance of each model:

| Model                  | Latitude MAE | Latitude R² | Longitude MAE | Longitude R² |
|------------------------|--------------|-------------|----------------|---------------|
| Original               | 0.75         | 0.80        | 14.58          | -19.13        |
| 1st Degree Polynomial  | 0.31         | 0.96        | 0.54           | 0.95          |
| 2nd Degree Polynomial  | 0.31         | 0.96        | 0.51           | 0.96          |
| Random Forest          | 0.16         | 0.99        | 0.25           | 0.99          |
| XGBoost                | **0.06**     | **1.00**    | **0.10**       | **1.00**      |

XGBoost outperformed all other models, with near-zero error and perfect correlation metrics, indicating its superior capability in modeling complex, non-linear relationships in the geospatial data.

## Conclusion

The study confirms that modern machine learning techniques—especially XGBoost—can significantly enhance the accuracy of mapping ancient coordinates to current geographical references. This not only aids archaeological research but also facilitates preservation efforts by providing more precise localization of ancient Roman infrastructure.


## Features

- **Regression Models**: Implements multiple regression techniques (Polynomial Regression, Random Forest, XGBoost) to map ancient Ptolemaic coordinates to modern coordinates.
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
   - Polynomial Regression (1st and 2nd degree)
   - Random Forest
   - XGBoost
3. **Evaluation**: Models are evaluated using Mean Absolute Error (MAE) and R² scores for both latitude and longitude predictions.
4. **Visualization**: Regression plots, residual plots, and geospatial maps are generated to visualize the results.
5. **Reporting**: A comprehensive PDF report is created, summarizing the results and including barplots for MAE and R² scores.

## Applications

- **Conservation**: Helps identify and conserve Roman cities and roads by estimating their modern locations.
- **Validation**: Validates recent studies on Roman transport infrastructure, including its connectivity, functionality, and impact.
- **Research**: Provides a tool for researchers to estimate the locations of unknown Roman cities based on historical data.

## Usage

### Prerequisites

- Python 3.8+
- Required Python libraries: `pandas`, `numpy`, `matplotlib`, `geopandas`, `shapely`, `scikit-learn`, `xgboost`, `reportlab`

Install the required libraries using:

```bash
pip install -r requirements.txt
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
python src/fit_model.py
```

3. **Output**: The results will be saved in the `out/` directory:
   - Corrected coordinates: `roman_cities_corrected_coordinates.xlsx`
   - Regression plots and maps: `roman_cities_regression_*.png`, `roman_cities_map_*.png`
   - PDF report: `model_results_report.pdf`

### Example

The project includes an example dataset (`data/roman_cities.xlsx`) to demonstrate its functionality. Replace this file with your own dataset to analyze new data.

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