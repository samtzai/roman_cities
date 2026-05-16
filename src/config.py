"""
Configuration file for Roman Cities analysis.
Contains all model parameters, file paths, and constants.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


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
    outlier_method: str = "iqr"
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
    region_col: str = "Region"


@dataclass
class FeatureConfig:
    """Configuration for feature engineering."""
    use_coast_distance: bool = True
    use_elevation: bool = True
    use_real_dem: bool = True
    use_roman_road_distance: bool = True
    use_river_distance: bool = False
    use_intercity_distances: bool = False
    n_nearest_intercity: int = 5
    coast_resolution: float = 0.5


@dataclass
class SpatialCVConfig:
    """Configuration for spatial cross-validation."""
    use_spatial_cv: bool = False
    n_regions: int = 4
    spatial_method: str = "kmeans"
    random_state: int = 42


@dataclass
class LossConfig:
    """Configuration for loss functions and metrics."""
    use_geographic_loss: bool = True
    distance_metric: str = "haversine"
    report_km_errors: bool = True


@dataclass
class PtolemaicCorrectionConfig:
    """Configuration for Ptolemaic cartographic correction."""
    apply_correction: bool = True
    correction_method: str = "affine"
    estimate_meridian_offset: bool = True
    estimate_longitude_stretch: bool = True


@dataclass
class GPRConfig:
    """Configuration for Gaussian Process Regression."""
    kernel_type: str = "rbf_matern"
    length_scale_bounds: Tuple[float, float] = (1e-2, 1e3)
    noise_level_bounds: Tuple[float, float] = (1e-5, 1e2)
    n_restarts_optimizer: int = 10
    alpha: float = 1e-10


@dataclass
class PlotConfig:
    """Configuration for plotting."""
    dpi: int = 300
    figsize: Tuple[int, int] = (12, 12)
    bbox_inches: str = "tight"


@dataclass
class AnalysisConfig:
    """Main configuration class for the analysis."""

    data: DataConfig = field(default_factory=DataConfig)
    plot: PlotConfig = field(default_factory=PlotConfig)
    confident_learning: ConfidentLearningConfig = field(default_factory=ConfidentLearningConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    spatial_cv: SpatialCVConfig = field(default_factory=SpatialCVConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    ptolemaic_correction: PtolemaicCorrectionConfig = field(default_factory=PtolemaicCorrectionConfig)
    gpr: GPRConfig = field(default_factory=GPRConfig)

    models: Dict[str, ModelConfig] = None
    test_coordinates: List[Tuple[float, float]] = None
    input_files: Dict[str, str] = None

    def __post_init__(self):
        if self.models is None:
            self.models = {
                "1st Degree Polynomial": ModelConfig(
                    name="1st Degree Polynomial",
                    params={"degree": 1, "regularization": "ridge", "alpha": 1.0},
                    output_suffix="1degree"
                ),
                "2nd Degree Polynomial": ModelConfig(
                    name="2nd Degree Polynomial",
                    params={"degree": 2, "regularization": "ridge", "alpha": 1.0},
                    output_suffix="2degree"
                ),
                "3rd Degree Polynomial": ModelConfig(
                    name="3rd Degree Polynomial",
                    params={"degree": 3, "regularization": "ridge", "alpha": 10.0},
                    output_suffix="3degree"
                ),
                "Spline": ModelConfig(
                    name="Spline",
                    params={"n_knots": 7, "degree": 3, "regularization": "ridge", "alpha": 1.0},
                    output_suffix="spline"
                ),
                "Random Forest": ModelConfig(
                    name="Random Forest",
                    params={"n_estimators": 200, "random_state": 42},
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
                "Neural Network": ModelConfig(
                    name="Neural Network",
                    params={
                        "hidden_sizes": [32, 16, 4],
                        "dropout_rate": 0.00,
                        "learning_rate": 0.01,
                        "epochs": 2000,
                        "batch_size": 16,
                        "early_stopping_patience": 100,
                        "random_state": 42,
                        "weight_decay": 0.0001,
                    },
                    output_suffix="neural_net"
                ),
                "Gaussian Process": ModelConfig(
                    name="Gaussian Process",
                    params={
                        "kernel_type": "rbf_matern",
                        "n_restarts_optimizer": 10,
                        "random_state": 42,
                    },
                    output_suffix="gpr"
                ),
                "Ptolemaic Affine": ModelConfig(
                    name="Ptolemaic Affine",
                    params={
                        "correction_method": "affine",
                    },
                    output_suffix="ptolemaic_affine"
                ),
                "Ensemble Stack": ModelConfig(
                    name="Ensemble Stack",
                    params={
                        "base_models": ["Random Forest", "XGBoost", "Gaussian Process"],
                        "meta_model": "ridge",
                        "random_state": 42,
                    },
                    output_suffix="ensemble"
                ),
            }

        if self.test_coordinates is None:
            self.test_coordinates = [
                (37.41, 12.00),
                (42.50, 10.50),
            ]

        if self.input_files is None:
            self.input_files = {
                "madrid98": "data/roman_cities_98_curated_madrid.xlsx",
                "greacus98": "data/roman_cities_98_curated_greacus.xlsx",
                "expanded": "data/roman_cities_expanded.xlsx",
            }


DEFAULT_CONFIG = AnalysisConfig()
