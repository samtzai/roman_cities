"""
Configuration file for Roman Cities analysis.
Contains all model parameters, file paths, and constants.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple


@dataclass
class ModelConfig:
    """Configuration for individual models."""
    name: str
    params: Dict[str, Any]
    output_suffix: str


@dataclass
class ConfidentLearningConfig:
    """Configuration for confident learning outlier detection."""
    enabled: bool = False
    outlier_method: str = "iqr"  # 'iqr', 'zscore', 'percentile'
    iqr_factor: float = 1.5
    zscore_threshold: float = 2.0
    percentile_threshold: float = 95.0
    cv_folds: int = 5
    random_state: int = 42


@dataclass
class DataConfig:
    """Configuration for data loading and processing."""
    ptolemy_lat_col: str = "Ptolemy_Lat"
    ptolemy_lon_col: str = "Ptolemy_Lon"
    modern_lat_col: str = "Modern_Lat"
    modern_lon_col: str = "Modern_Lon"
    city_col: str = "City"


@dataclass
class PlotConfig:
    """Configuration for plotting."""
    dpi: int = 300
    figsize: Tuple[int, int] = (12, 12)
    bbox_inches: str = "tight"


@dataclass
class AnalysisConfig:
    """Main configuration class for the analysis."""
    
    # Data configuration
    data: DataConfig = field(default_factory=DataConfig)
    
    # Plot configuration
    plot: PlotConfig = field(default_factory=PlotConfig)
    
    # Confident learning configuration
    confident_learning: ConfidentLearningConfig = field(default_factory=ConfidentLearningConfig)
    
    # Model configurations
    models: Dict[str, ModelConfig] = None
    
    # Test coordinates for model validation
    test_coordinates: List[Tuple[float, float]] = None
    
    # Default input files
    input_files: Dict[str, str] = None
    
    def __post_init__(self):
        if self.models is None:
            self.models = {
                "1st Degree Polynomial": ModelConfig(
                    name="1st Degree Polynomial",
                    params={"degree": 1},
                    output_suffix="1degree"
                ),
                "2nd Degree Polynomial": ModelConfig(
                    name="2nd Degree Polynomial", 
                    params={"degree": 2},
                    output_suffix="2degree"
                ),
                "3nd Degree Polynomial": ModelConfig(
                    name="3nd Degree Polynomial",
                    params={"degree": 3},
                    output_suffix="3degree"
                ),
                "Random Forest": ModelConfig(
                    name="Random Forest",
                    params={
                        "n_estimators": 200,
                        "random_state": 42
                    },
                    output_suffix="rf"
                ),
                "XGBoost": ModelConfig(
                    name="XGBoost",
                    params={
                        "n_estimators": 200,
                        "learning_rate": 0.1,
                        "max_depth": 3,
                        "random_state": 42
                    },
                    output_suffix="xgb"
                ),
                "Spline": ModelConfig(
                    name="Spline",
                    params={
                        "n_knots": 7,
                        "degree": 3
                    },
                    output_suffix="spline"
                ),
                "Neural Network": ModelConfig(
                    name="Neural Network",
                    params={
                        "hidden_sizes": [32, 16, 4],
                        "dropout_rate": 0.00,
                        "learning_rate": 0.01,
                        "epochs": 8000,
                        "batch_size": 16,
                        "early_stopping_patience": 1000000000,
                        "random_state": 42,
                        "weight_decay": 0.0001                    },
                    output_suffix="neural_net"
                )
            }
        
        if self.test_coordinates is None:
            self.test_coordinates = [
                (37.41, 12.00),
                (42.50, 10.50),
            ]
        
        if self.input_files is None:
            self.input_files = {
                "muller98": "data/roman_cities_98_curated_muller.xlsx",
                # "madrid98": "data/roman_cities_98_curated_madrid.xlsx", 
                # "greacus98": "data/roman_cities_98_curated_greacus.xlsx",
                # "copilot": "data/ciudades_romanas_hispania_copilot.xlsx",
            }


# Default configuration instance
DEFAULT_CONFIG = AnalysisConfig()