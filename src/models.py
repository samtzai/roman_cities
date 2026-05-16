"""
Core model definitions for Roman Cities coordinate transformation.
Supports polynomial, spline, random forest, XGBoost, neural network,
Gaussian Process, Ptolemaic affine correction, and ensemble models.
"""

import json
import os
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    PolynomialFeatures,
    SplineTransformer,
    StandardScaler,
)
from xgboost import XGBRegressor

from .confident_learning import apply_confident_learning
from .ensemble import StackedEnsemble
from .gpr_model import GPRWrapper, fit_gpr_model
from .losses import geographic_error_metrics
from .ptolemaic_correction import PtolemaicAffineCorrection, PtolemaicSimilarityCorrection

try:
    from esda.moran import Moran
    from libpysal.weights import KNN
    HAS_SPATIAL = True
except ImportError:
    HAS_SPATIAL = False


def calculate_morans_i(df, residual_col, lat_col, lon_col, weights_type="knn", k=8):
    """Calculate Moran's I statistic for spatial autocorrelation in residuals."""
    if not HAS_SPATIAL:
        return None

    try:
        coords = df[[lon_col, lat_col]].values

        if weights_type.lower() == "knn":
            w = KNN.from_array(coords, k=k)
        else:
            w = KNN.from_array(coords, k=k)

        w.transform = "r"
        residuals = df[residual_col].values
        moran = Moran(residuals, w)

        return {
            "morans_i": moran.I,
            "expected_i": moran.EI,
            "variance": moran.VI_norm,
            "z_score": moran.z_norm,
            "p_value": moran.p_norm,
            "interpretation": _interpret_morans_i(moran.I, moran.p_norm),
        }
    except Exception as e:
        print(f"Error calculating Moran's I: {e}")
        return None


def _interpret_morans_i(morans_i, p_value, alpha=0.05):
    """Interpret Moran's I test results."""
    if p_value > alpha:
        return f"No significant spatial autocorrelation (p={p_value:.4f})"
    elif morans_i > 0:
        return f"Significant positive spatial autocorrelation (I={morans_i:.4f}, p={p_value:.4f})"
    else:
        return f"Significant negative spatial autocorrelation (I={morans_i:.4f}, p={p_value:.4f})"


class SimpleNeuralNetwork(nn.Module):
    """Simple neural network with dense layers and dropout for coordinate transformation."""

    def __init__(self, input_size=2, hidden_sizes=(64, 32, 16), output_size=2, dropout_rate=0.2):
        super().__init__()
        layers = []
        prev_size = input_size

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_size = hidden_size

        layers.append(nn.Linear(prev_size, output_size))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class NeuralNetworkWrapper:
    """Wrapper for PyTorch model with sklearn-compatible interface."""

    def __init__(self, model, scaler_X=None, scaler_y_lat=None, scaler_y_lon=None, device=None):
        self.model = model
        self.scaler_X = scaler_X
        self.scaler_y_lat = scaler_y_lat
        self.scaler_y_lon = scaler_y_lon
        self.device = device if device is not None else torch.device("cpu")
        self.model.to(self.device)
        self._last_std = None

    def predict(self, X):
        """Predict coordinates. Returns (lat_pred, lon_pred)."""
        self.model.eval()

        if self.scaler_X is not None:
            X = self.scaler_X.transform(X)

        X_tensor = torch.FloatTensor(X).to(self.device)

        with torch.no_grad():
            predictions = self.model(X_tensor).cpu().numpy()

        lat_pred = predictions[:, 0].reshape(-1, 1)
        lon_pred = predictions[:, 1].reshape(-1, 1)

        if self.scaler_y_lat is not None:
            lat_pred = self.scaler_y_lat.inverse_transform(lat_pred).flatten()
        else:
            lat_pred = lat_pred.flatten()

        if self.scaler_y_lon is not None:
            lon_pred = self.scaler_y_lon.inverse_transform(lon_pred).flatten()
        else:
            lon_pred = lon_pred.flatten()

        return lat_pred, lon_pred


def fit_neural_network_model(
    df, ptolemy_lat_col, ptolemy_lon_col, modern_lat_col, modern_lon_col,
    hidden_sizes=(64, 32, 16), dropout_rate=0.2, learning_rate=0.001,
    epochs=1000, batch_size=32, early_stopping_patience=50, random_state=42,
    use_gpu=True, weight_decay=0.0, output_path=None,
    use_confident_learning=False, outlier_method="iqr", city_col=None,
    feature_cols=None, **confident_learning_kwargs,
):
    """Fit a neural network model for coordinate transformation."""
    training_df = df.copy()
    filtering_info = None

    if use_confident_learning:
        from sklearn.neural_network import MLPRegressor

        temp_lat_model = MLPRegressor(
            hidden_layer_sizes=(32, 16), max_iter=200, random_state=random_state
        )
        temp_lon_model = MLPRegressor(
            hidden_layer_sizes=(32, 16), max_iter=200, random_state=random_state
        )

        training_df, filtering_info = apply_confident_learning(
            df=df, ptolemy_lat_col=ptolemy_lat_col, ptolemy_lon_col=ptolemy_lon_col,
            modern_lat_col=modern_lat_col, modern_lon_col=modern_lon_col,
            lat_model=temp_lat_model, lon_model=temp_lon_model,
            city_col=city_col, outlier_method=outlier_method,
            **confident_learning_kwargs,
        )
        print(f"Confident learning: Removed {filtering_info['total_removed_count']} outliers "
              f"({filtering_info['total_removal_percentage']:.1f}%)")

    if use_gpu and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU for training")

    torch.manual_seed(random_state)
    np.random.seed(random_state)

    if feature_cols is not None:
        X = training_df[feature_cols].values
    else:
        X = training_df[[ptolemy_lat_col, ptolemy_lon_col]].values

    y_lat = training_df[modern_lat_col].values.reshape(-1, 1)
    y_lon = training_df[modern_lon_col].values.reshape(-1, 1)

    scaler_X = StandardScaler()
    scaler_y_lat = StandardScaler()
    scaler_y_lon = StandardScaler()

    X_scaled = scaler_X.fit_transform(X)
    y_lat_scaled = scaler_y_lat.fit_transform(y_lat)
    y_lon_scaled = scaler_y_lon.fit_transform(y_lon)

    X_tensor = torch.FloatTensor(X_scaled).to(device)
    y_combined = np.column_stack([y_lat_scaled.flatten(), y_lon_scaled.flatten()])
    y_tensor = torch.FloatTensor(y_combined).to(device)

    input_size = X_scaled.shape[1]
    model = SimpleNeuralNetwork(
        input_size=input_size, hidden_sizes=hidden_sizes,
        output_size=2, dropout_rate=dropout_rate,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=20, min_lr=1e-7,
    )

    model.train()
    best_loss = float("inf")
    patience_counter = 0

    for epoch in range(epochs):
        outputs = model(X_tensor)
        loss = criterion(outputs, y_tensor)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        current_loss = loss.item()
        scheduler.step(current_loss)

        if current_loss < best_loss:
            best_loss = current_loss
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= early_stopping_patience:
            print(f"Model converged at epoch {epoch + 1} with loss {best_loss:.6f}")
            break

        if (epoch + 1) % 100 == 0:
            lr = optimizer.param_groups[0]["lr"]
            print(f"Epoch [{epoch + 1}/{epochs}], Loss: {current_loss:.6f}, LR: {lr:.8f}")

    wrapper = NeuralNetworkWrapper(model, scaler_X, scaler_y_lat, scaler_y_lon, device)

    if output_path:
        torch.save({
            "model_state_dict": model.cpu().state_dict(),
            "scaler_X": scaler_X,
            "scaler_y_lat": scaler_y_lat,
            "scaler_y_lon": scaler_y_lon,
            "hidden_sizes": hidden_sizes,
            "dropout_rate": dropout_rate,
            "weight_decay": weight_decay,
            "device": device.type,
            "feature_cols": feature_cols,
        }, f"{output_path}_neural_network_model.pkl")

        if filtering_info and output_path:
            with open(f"{output_path}_confident_learning_info.json", "w") as f:
                json.dump(filtering_info, f, indent=2)

        model.to(device)

    if use_confident_learning:
        return wrapper, filtering_info
    return wrapper


def fit_polynomial_model(
    df, ptolemy_lat_col, ptolemy_lon_col, modern_lat_col, modern_lon_col,
    degree=2, output_path=None, use_confident_learning=False,
    outlier_method="iqr", city_col=None, feature_cols=None,
    regularization=None, alpha=1.0,
    **confident_learning_kwargs,
):
    """Fit polynomial regression model for coordinate transformation."""
    training_df = df.copy()
    filtering_info = None

    if regularization == "ridge":
        Regressor = Ridge
        reg_params = {"alpha": alpha}
    elif regularization == "lasso":
        Regressor = None
    elif regularization == "elasticnet":
        Regressor = None
    else:
        Regressor = LinearRegression
        reg_params = {}

    if Regressor is None:
        from sklearn.linear_model import Lasso, ElasticNet
        if regularization == "lasso":
            Regressor = Lasso
            reg_params = {"alpha": alpha, "max_iter": 10000}
        elif regularization == "elasticnet":
            Regressor = ElasticNet
            reg_params = {"alpha": alpha, "l1_ratio": 0.5, "max_iter": 10000}

    if use_confident_learning:
        temp_lat_model = make_pipeline(
            StandardScaler(), PolynomialFeatures(degree), Regressor(**reg_params)
        )
        temp_lon_model = make_pipeline(
            StandardScaler(), PolynomialFeatures(degree), Regressor(**reg_params)
        )

        training_df, filtering_info = apply_confident_learning(
            df=df, ptolemy_lat_col=ptolemy_lat_col, ptolemy_lon_col=ptolemy_lon_col,
            modern_lat_col=modern_lat_col, modern_lon_col=modern_lon_col,
            lat_model=temp_lat_model, lon_model=temp_lon_model,
            city_col=city_col, outlier_method=outlier_method,
            **confident_learning_kwargs,
        )
        print(f"Confident learning: Removed {filtering_info['total_removed_count']} outliers "
              f"({filtering_info['total_removal_percentage']:.1f}%)")

    if feature_cols is not None:
        X = training_df[feature_cols].values
    else:
        X = training_df[[ptolemy_lat_col, ptolemy_lon_col]].values

    y_lat = training_df[modern_lat_col].values
    y_lon = training_df[modern_lon_col].values

    lat_model = make_pipeline(StandardScaler(), PolynomialFeatures(degree), Regressor(**reg_params))
    lon_model = make_pipeline(StandardScaler(), PolynomialFeatures(degree), Regressor(**reg_params))

    lat_model.fit(X, y_lat)
    lon_model.fit(X, y_lon)

    if output_path:
        joblib.dump(lat_model, f"{output_path}_lat_model.pkl")
        joblib.dump(lon_model, f"{output_path}_lon_model.pkl")

        if filtering_info:
            with open(f"{output_path}_confident_learning_info.json", "w") as f:
                json.dump(filtering_info, f, indent=2)

    if use_confident_learning:
        return lat_model, lon_model, filtering_info
    return lat_model, lon_model


def fit_random_forest_model(
    df, ptolemy_lat_col, ptolemy_lon_col, modern_lat_col, modern_lon_col,
    n_estimators=100, random_state=42, output_path=None,
    use_confident_learning=False, outlier_method="iqr", city_col=None,
    feature_cols=None, **confident_learning_kwargs,
):
    """Fit Random Forest model for coordinate transformation."""
    training_df = df.copy()
    filtering_info = None

    if use_confident_learning:
        temp_lat_model = make_pipeline(
            StandardScaler(), RandomForestRegressor(n_estimators=50, random_state=random_state)
        )
        temp_lon_model = make_pipeline(
            StandardScaler(), RandomForestRegressor(n_estimators=50, random_state=random_state)
        )

        training_df, filtering_info = apply_confident_learning(
            df=df, ptolemy_lat_col=ptolemy_lat_col, ptolemy_lon_col=ptolemy_lon_col,
            modern_lat_col=modern_lat_col, modern_lon_col=modern_lon_col,
            lat_model=temp_lat_model, lon_model=temp_lon_model,
            city_col=city_col, outlier_method=outlier_method,
            **confident_learning_kwargs,
        )
        print(f"Confident learning: Removed {filtering_info['total_removed_count']} outliers "
              f"({filtering_info['total_removal_percentage']:.1f}%)")

    if feature_cols is not None:
        X = training_df[feature_cols].values
    else:
        X = training_df[[ptolemy_lat_col, ptolemy_lon_col]].values

    y_lat = training_df[modern_lat_col].values
    y_lon = training_df[modern_lon_col].values

    lat_model = make_pipeline(
        StandardScaler(),
        RandomForestRegressor(n_estimators=n_estimators, random_state=random_state),
    )
    lon_model = make_pipeline(
        StandardScaler(),
        RandomForestRegressor(n_estimators=n_estimators, random_state=random_state),
    )

    lat_model.fit(X, y_lat)
    lon_model.fit(X, y_lon)

    if output_path:
        joblib.dump(lat_model, f"{output_path}_lat_model.pkl")
        joblib.dump(lon_model, f"{output_path}_lon_model.pkl")

        if filtering_info:
            with open(f"{output_path}_confident_learning_info.json", "w") as f:
                json.dump(filtering_info, f, indent=2)

    if use_confident_learning:
        return lat_model, lon_model, filtering_info
    return lat_model, lon_model


def fit_xgboost_model(
    df, ptolemy_lat_col, ptolemy_lon_col, modern_lat_col, modern_lon_col,
    n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42,
    output_path=None, use_confident_learning=False, outlier_method="iqr",
    city_col=None, feature_cols=None, **confident_learning_kwargs,
):
    """Fit XGBoost model for coordinate transformation."""
    training_df = df.copy()
    filtering_info = None

    if use_confident_learning:
        temp_lat_model = make_pipeline(
            StandardScaler(), XGBRegressor(
                n_estimators=50, learning_rate=learning_rate, max_depth=max_depth,
                random_state=random_state,
            )
        )
        temp_lon_model = make_pipeline(
            StandardScaler(), XGBRegressor(
                n_estimators=50, learning_rate=learning_rate, max_depth=max_depth,
                random_state=random_state,
            )
        )

        training_df, filtering_info = apply_confident_learning(
            df=df, ptolemy_lat_col=ptolemy_lat_col, ptolemy_lon_col=ptolemy_lon_col,
            modern_lat_col=modern_lat_col, modern_lon_col=modern_lon_col,
            lat_model=temp_lat_model, lon_model=temp_lon_model,
            city_col=city_col, outlier_method=outlier_method,
            **confident_learning_kwargs,
        )
        print(f"Confident learning: Removed {filtering_info['total_removed_count']} outliers "
              f"({filtering_info['total_removal_percentage']:.1f}%)")

    if feature_cols is not None:
        X = training_df[feature_cols].values
    else:
        X = training_df[[ptolemy_lat_col, ptolemy_lon_col]].values

    y_lat = training_df[modern_lat_col].values
    y_lon = training_df[modern_lon_col].values

    lat_model = make_pipeline(
        StandardScaler(),
        XGBRegressor(
            n_estimators=n_estimators, learning_rate=learning_rate,
            max_depth=max_depth, random_state=random_state,
        ),
    )
    lon_model = make_pipeline(
        StandardScaler(),
        XGBRegressor(
            n_estimators=n_estimators, learning_rate=learning_rate,
            max_depth=max_depth, random_state=random_state,
        ),
    )

    lat_model.fit(X, y_lat)
    lon_model.fit(X, y_lon)

    if output_path:
        joblib.dump(lat_model, f"{output_path}_lat_model.pkl")
        joblib.dump(lon_model, f"{output_path}_lon_model.pkl")

        if filtering_info:
            with open(f"{output_path}_confident_learning_info.json", "w") as f:
                json.dump(filtering_info, f, indent=2)

    if use_confident_learning:
        return lat_model, lon_model, filtering_info
    return lat_model, lon_model


def fit_spline_model(
    df, ptolemy_lat_col, ptolemy_lon_col, modern_lat_col, modern_lon_col,
    n_knots=5, degree=3, output_path=None, use_confident_learning=False,
    outlier_method="iqr", city_col=None, feature_cols=None,
    regularization=None, alpha=1.0,
    **confident_learning_kwargs,
):
    """Fit spline regression model for coordinate transformation."""
    training_df = df.copy()
    filtering_info = None

    if regularization == "ridge":
        Regressor = Ridge
        reg_params = {"alpha": alpha}
    elif regularization == "lasso":
        from sklearn.linear_model import Lasso
        Regressor = Lasso
        reg_params = {"alpha": alpha, "max_iter": 10000}
    elif regularization == "elasticnet":
        from sklearn.linear_model import ElasticNet
        Regressor = ElasticNet
        reg_params = {"alpha": alpha, "l1_ratio": 0.5, "max_iter": 10000}
    else:
        Regressor = LinearRegression
        reg_params = {}

    if use_confident_learning:
        temp_lat_model = make_pipeline(
            StandardScaler(),
            SplineTransformer(n_knots=n_knots, degree=degree, include_bias=False),
            Regressor(**reg_params),
        )
        temp_lon_model = make_pipeline(
            StandardScaler(),
            SplineTransformer(n_knots=n_knots, degree=degree, include_bias=False),
            Regressor(**reg_params),
        )

        training_df, filtering_info = apply_confident_learning(
            df=df, ptolemy_lat_col=ptolemy_lat_col, ptolemy_lon_col=ptolemy_lon_col,
            modern_lat_col=modern_lat_col, modern_lon_col=modern_lon_col,
            lat_model=temp_lat_model, lon_model=temp_lon_model,
            city_col=city_col, outlier_method=outlier_method,
            **confident_learning_kwargs,
        )
        print(f"Confident learning: Removed {filtering_info['total_removed_count']} outliers "
              f"({filtering_info['total_removal_percentage']:.1f}%)")

    if feature_cols is not None:
        X = training_df[feature_cols].values
    else:
        X = training_df[[ptolemy_lat_col, ptolemy_lon_col]].values

    y_lat = training_df[modern_lat_col].values
    y_lon = training_df[modern_lon_col].values

    lat_model = make_pipeline(
        StandardScaler(),
        SplineTransformer(n_knots=n_knots, degree=degree, include_bias=False),
        Regressor(**reg_params),
    )
    lon_model = make_pipeline(
        StandardScaler(),
        SplineTransformer(n_knots=n_knots, degree=degree, include_bias=False),
        Regressor(**reg_params),
    )

    lat_model.fit(X, y_lat)
    lon_model.fit(X, y_lon)

    if output_path:
        joblib.dump(lat_model, f"{output_path}_lat_model.pkl")
        joblib.dump(lon_model, f"{output_path}_lon_model.pkl")

        if filtering_info:
            with open(f"{output_path}_confident_learning_info.json", "w") as f:
                json.dump(filtering_info, f, indent=2)

    if use_confident_learning:
        return lat_model, lon_model, filtering_info
    return lat_model, lon_model


def fit_ptolemaic_affine(
    df, ptolemy_lat_col, ptolemy_lon_col, modern_lat_col, modern_lon_col,
    output_path=None, feature_cols=None,
):
    """Fit Ptolemaic affine correction model."""
    X = df[[ptolemy_lat_col, ptolemy_lon_col]].values
    y_lat = df[modern_lat_col].values
    y_lon = df[modern_lon_col].values

    model = PtolemaicAffineCorrection()
    model.fit(X, y_lat, y_lon)

    if output_path:
        params = model.get_correction_parameters()
        with open(f"{output_path}_correction_params.json", "w") as f:
            json.dump(params, f, indent=2)

    return model


def fit_gaussian_process(
    df, ptolemy_lat_col, ptolemy_lon_col, modern_lat_col, modern_lon_col,
    kernel_type="rbf_matern", n_restarts_optimizer=10, random_state=42,
    output_path=None, feature_cols=None,
):
    """Fit Gaussian Process Regression model."""
    wrapper = fit_gpr_model(
        df=df, ptolemy_lat_col=ptolemy_lat_col, ptolemy_lon_col=ptolemy_lon_col,
        modern_lat_col=modern_lat_col, modern_lon_col=modern_lon_col,
        kernel_type=kernel_type, n_restarts_optimizer=n_restarts_optimizer,
        random_state=random_state, feature_cols=feature_cols,
    )

    if output_path:
        kernel_info = wrapper.get_kernel_info()
        with open(f"{output_path}_gpr_info.json", "w") as f:
            json.dump(kernel_info, f, indent=2, default=str)

    return wrapper


def fit_ensemble_stack(
    df, ptolemy_lat_col, ptolemy_lon_col, modern_lat_col, modern_lon_col,
    base_models=None, meta_model="ridge", random_state=42,
    output_path=None, feature_cols=None,
):
    """Fit stacked ensemble of base models."""
    if base_models is None:
        base_models = {}

    wrappers = []
    names = []

    for name, model_result in base_models.items():
        if isinstance(model_result, tuple):
            wrapper = model_result
            if len(model_result) == 3:
                wrapper = (model_result[0], model_result[1])
        else:
            wrapper = model_result

        wrappers.append(wrapper)
        names.append(name)

    ensemble = StackedEnsemble(
        base_models=dict(zip(names, wrappers)),
        meta_model=meta_model,
        random_state=random_state,
    )

    if feature_cols is not None:
        X = df[feature_cols].values
    else:
        X = df[[ptolemy_lat_col, ptolemy_lon_col]].values

    y_lat = df[modern_lat_col].values
    y_lon = df[modern_lon_col].values

    ensemble.fit_meta(X, y_lat, y_lon)

    if output_path:
        weights = ensemble.get_weights()
        with open(f"{output_path}_ensemble_weights.json", "w") as f:
            json.dump(weights, f, indent=2)

    return ensemble


def add_corrected_coordinates_and_plot(
    df, ptolemy_lat_col, ptolemy_lon_col, modern_lat_col, modern_lon_col,
    model_wrapper, corrected_lat_col="Corrected_Lat", corrected_lon_col="Corrected_Lon",
    model_name="Model", output_path=None, test_spatial_autocorr=True,
    spatial_weights_type="knn", spatial_k=8, feature_cols=None,
):
    """
    Add corrected coordinates and generate regression/residual plots.
    Reports both degree-based and km-based error metrics.
    """
    if feature_cols is not None:
        X = df[feature_cols].values
    else:
        X = df[[ptolemy_lat_col, ptolemy_lon_col]].values

    if model_wrapper is not None:
        if hasattr(model_wrapper, "predict") and hasattr(model_wrapper, "model"):
            lat_pred, lon_pred = model_wrapper.predict(X)
        elif isinstance(model_wrapper, tuple) and len(model_wrapper) == 2:
            lat_model, lon_model = model_wrapper
            lat_pred = lat_model.predict(X) if lat_model is not None else df[ptolemy_lat_col].values
            lon_pred = lon_model.predict(X) if lon_model is not None else df[ptolemy_lon_col].values
        elif hasattr(model_wrapper, "predict"):
            lat_pred, lon_pred = model_wrapper.predict(X)
        else:
            lat_pred = df[ptolemy_lat_col].values
            lon_pred = df[ptolemy_lon_col].values

        df[corrected_lat_col] = lat_pred
        df[corrected_lon_col] = lon_pred
    else:
        df[corrected_lat_col] = df[ptolemy_lat_col]
        df[corrected_lon_col] = df[ptolemy_lon_col]

    df["Residual_Lat"] = df[modern_lat_col] - df[corrected_lat_col]
    df["Residual_Lon"] = df[modern_lon_col] - df[corrected_lon_col]

    r2_lat = r2_score(df[modern_lat_col], df[corrected_lat_col])
    r2_lon = r2_score(df[modern_lon_col], df[corrected_lon_col])
    mae_lat = mean_absolute_error(df[modern_lat_col], df[corrected_lat_col])
    mae_lon = mean_absolute_error(df[modern_lon_col], df[corrected_lon_col])

    geo_metrics = geographic_error_metrics(
        df[corrected_lat_col], df[corrected_lon_col],
        df[modern_lat_col], df[modern_lon_col],
    )

    spatial_results = {}
    if test_spatial_autocorr and HAS_SPATIAL and len(df) > spatial_k:
        print(f"\n=== Spatial Autocorrelation Analysis for {model_name} ===")

        moran_lat = calculate_morans_i(
            df, "Residual_Lat", modern_lat_col, modern_lon_col,
            weights_type=spatial_weights_type, k=spatial_k,
        )
        if moran_lat:
            spatial_results["latitude"] = moran_lat
            print(f"Latitude residuals: {moran_lat['interpretation']}")

        moran_lon = calculate_morans_i(
            df, "Residual_Lon", modern_lat_col, modern_lon_col,
            weights_type=spatial_weights_type, k=spatial_k,
        )
        if moran_lon:
            spatial_results["longitude"] = moran_lon
            print(f"Longitude residuals: {moran_lon['interpretation']}")

    fig, axes = plt.subplots(2, 2, figsize=(12, 12))

    axes[0, 0].scatter(df[modern_lat_col], df[corrected_lat_col], alpha=0.7, color="blue")
    axes[0, 0].plot(
        [df[modern_lat_col].min(), df[modern_lat_col].max()],
        [df[modern_lat_col].min(), df[modern_lat_col].max()],
        color="red", linestyle="--",
    )
    axes[0, 0].set_title(
        f"{model_name} Latitude (R2={r2_lat:.2f}, MAE={mae_lat:.2f}, MAE_km={geo_metrics['MAE_km']:.1f})"
    )
    axes[0, 0].set_xlabel("Actual Modern Latitude")
    axes[0, 0].set_ylabel("Predicted Modern Latitude")

    axes[0, 1].scatter(df[modern_lon_col], df[corrected_lon_col], alpha=0.7, color="green")
    axes[0, 1].plot(
        [df[modern_lon_col].min(), df[modern_lon_col].max()],
        [df[modern_lon_col].min(), df[modern_lon_col].max()],
        color="red", linestyle="--",
    )
    axes[0, 1].set_title(
        f"{model_name} Longitude (R2={r2_lon:.2f}, MAE={mae_lon:.2f}, MAE_km={geo_metrics['MAE_km']:.1f})"
    )
    axes[0, 1].set_xlabel("Actual Modern Longitude")
    axes[0, 1].set_ylabel("Predicted Modern Longitude")

    axes[1, 0].scatter(df[modern_lat_col], df["Residual_Lat"], alpha=0.7, color="purple")
    axes[1, 0].axhline(0, color="red", linestyle="--")
    axes[1, 0].set_title(f"{model_name} Latitude Residuals")
    axes[1, 0].set_xlabel("Actual Modern Latitude")
    axes[1, 0].set_ylabel("Residuals")

    axes[1, 1].scatter(df[modern_lon_col], df["Residual_Lon"], alpha=0.7, color="orange")
    axes[1, 1].axhline(0, color="red", linestyle="--")
    axes[1, 1].set_title(f"{model_name} Longitude Residuals")
    axes[1, 1].set_xlabel("Actual Modern Longitude")
    axes[1, 1].set_ylabel("Residuals")

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()
    plt.close()

    results = {
        "MAE_Lat": mae_lat,
        "R2_Lat": r2_lat,
        "MAE_Lon": mae_lon,
        "R2_Lon": r2_lon,
        "MAE_km": geo_metrics["MAE_km"],
        "MedianAE_km": geo_metrics["MedianAE_km"],
        "MaxAE_km": geo_metrics["MaxAE_km"],
        "spatial_autocorr": spatial_results,
    }

    return df, results
