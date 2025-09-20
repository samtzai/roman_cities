import joblib  # Import joblib for saving models
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error  # Import MAE calculation
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (PolynomialFeatures, SplineTransformer,
                                   StandardScaler)
from xgboost import XGBRegressor  # Import XGBoost Regressor


class SimpleNeuralNetwork(nn.Module):
    """Simple neural network with dense layers and dropout for coordinate transformation."""
    
    def __init__(self, input_size=2, hidden_sizes=[64, 32, 16], output_size=1, dropout_rate=0.2):
        super(SimpleNeuralNetwork, self).__init__()
        
        layers = []
        prev_size = input_size
        
        # Hidden layers with dropout
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(prev_size, output_size))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.network(x)


class NeuralNetworkWrapper:
    """Wrapper class to make PyTorch model compatible with sklearn-like interface."""
    
    def __init__(self, model, scaler_X=None, scaler_y=None):
        self.model = model
        self.scaler_X = scaler_X
        self.scaler_y = scaler_y
    
    def predict(self, X):
        """Predict using the neural network model."""
        self.model.eval()
        
        # Scale input if scaler is available
        if self.scaler_X is not None:
            X = self.scaler_X.transform(X)
        
        # Convert to tensor
        X_tensor = torch.FloatTensor(X)
        
        with torch.no_grad():
            predictions = self.model(X_tensor).numpy()
        
        # Inverse scale predictions if scaler is available
        if self.scaler_y is not None:
            predictions = self.scaler_y.inverse_transform(predictions.reshape(-1, 1)).flatten()
        
        return predictions


def fit_neural_network_model(
    df,
    ptolemy_lat_col,
    ptolemy_lon_col,
    modern_lat_col,
    modern_lon_col,
    hidden_sizes=[64, 32, 16],
    dropout_rate=0.2,
    learning_rate=0.001,
    epochs=1000,
    batch_size=32,
    early_stopping_patience=50,
    random_state=42,
    output_path=None,
):
    """
    Fits a neural network model to transform Ptolemaic coordinates into modern coordinates.

    Args:
        df (pd.DataFrame): DataFrame containing the data.
        ptolemy_lat_col (str): Column name for Ptolemaic latitude.
        ptolemy_lon_col (str): Column name for Ptolemaic longitude.
        modern_lat_col (str): Column name for modern latitude.
        modern_lon_col (str): Column name for modern longitude.
        hidden_sizes (list): List of hidden layer sizes. Default is [64, 32, 16].
        dropout_rate (float): Dropout rate for regularization. Default is 0.2.
        learning_rate (float): Learning rate for optimization. Default is 0.001.
        epochs (int): Maximum number of training epochs. Default is 1000.
        batch_size (int): Batch size for training. Default is 32.
        early_stopping_patience (int): Patience for early stopping. Default is 50.
        random_state (int): Random seed for reproducibility. Default is 42.
        output_path (str): Path to save the fitted models. If None, models are not saved.

    Returns:
        tuple: Two neural network wrapper objects, one for latitude and one for longitude.
    """
    # Set random seed for reproducibility
    torch.manual_seed(random_state)
    np.random.seed(random_state)
    
    # Extract Ptolemaic and modern coordinates
    X = df[[ptolemy_lat_col, ptolemy_lon_col]].values
    y_lat = df[modern_lat_col].values.reshape(-1, 1)
    y_lon = df[modern_lon_col].values.reshape(-1, 1)
    
    # Scale the data
    scaler_X = StandardScaler()
    scaler_y_lat = StandardScaler()
    scaler_y_lon = StandardScaler()
    
    X_scaled = scaler_X.fit_transform(X)
    y_lat_scaled = scaler_y_lat.fit_transform(y_lat)
    y_lon_scaled = scaler_y_lon.fit_transform(y_lon)
    
    # Convert to tensors
    X_tensor = torch.FloatTensor(X_scaled)
    y_lat_tensor = torch.FloatTensor(y_lat_scaled)
    y_lon_tensor = torch.FloatTensor(y_lon_scaled)
    
    # Create models
    lat_model = SimpleNeuralNetwork(
        input_size=2, 
        hidden_sizes=hidden_sizes, 
        output_size=1, 
        dropout_rate=dropout_rate
    )
    lon_model = SimpleNeuralNetwork(
        input_size=2, 
        hidden_sizes=hidden_sizes, 
        output_size=1, 
        dropout_rate=dropout_rate
    )
    
    # Define loss function and optimizers
    criterion = nn.MSELoss()
    lat_optimizer = optim.Adam(lat_model.parameters(), lr=learning_rate)
    lon_optimizer = optim.Adam(lon_model.parameters(), lr=learning_rate)
    
    # Training function
    def train_model(model, optimizer, X_train, y_train, model_name):
        model.train()
        best_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            # Forward pass
            outputs = model(X_train)
            loss = criterion(outputs, y_train)
            
            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            current_loss = loss.item()
            
            # Early stopping
            if current_loss < best_loss:
                best_loss = current_loss
                patience_counter = 0
            else:
                patience_counter += 1
                
            if patience_counter >= early_stopping_patience:
                print(f"{model_name} converged at epoch {epoch+1} with loss {best_loss:.6f}")
                break
                
            # Print progress every 100 epochs
            if (epoch + 1) % 100 == 0:
                print(f"{model_name} Epoch [{epoch+1}/{epochs}], Loss: {current_loss:.6f}")
    
    # Train latitude model
    print("Training latitude model...")
    train_model(lat_model, lat_optimizer, X_tensor, y_lat_tensor, "Latitude")
    
    # Train longitude model
    print("Training longitude model...")
    train_model(lon_model, lon_optimizer, X_tensor, y_lon_tensor, "Longitude")
    
    # Create wrapper objects
    lat_wrapper = NeuralNetworkWrapper(lat_model, scaler_X, scaler_y_lat)
    lon_wrapper = NeuralNetworkWrapper(lon_model, scaler_X, scaler_y_lon)
    
    # Save the models if output_path is provided
    if output_path:
        torch.save({
            'model_state_dict': lat_model.state_dict(),
            'scaler_X': scaler_X,
            'scaler_y': scaler_y_lat,
            'hidden_sizes': hidden_sizes,
            'dropout_rate': dropout_rate
        }, f"{output_path}_lat_model.pkl")
        
        torch.save({
            'model_state_dict': lon_model.state_dict(),
            'scaler_X': scaler_X,
            'scaler_y': scaler_y_lon,
            'hidden_sizes': hidden_sizes,
            'dropout_rate': dropout_rate
        }, f"{output_path}_lon_model.pkl")
    
    return lat_wrapper, lon_wrapper


def add_corrected_coordinates_and_plot(
    df,
    ptolemy_lat_col,
    ptolemy_lon_col,
    modern_lat_col,
    modern_lon_col,
    model_tuple,
    corrected_lat_col="Corrected_Lat",
    corrected_lon_col="Corrected_Lon",
    model_name="Model",
    output_path=None,
):
    """
    Adds corrected coordinates to the DataFrame and plots regression and residual plots.

    Args:
        filename (str): Path to the Excel file containing the data.
        ptolemy_lat_col (str): Column name for Ptolemaic latitude.
        ptolemy_lon_col (str): Column name for Ptolemaic longitude.
        modern_lat_col (str): Column name for modern latitude.
        modern_lon_col (str): Column name for modern longitude.
        model_tuple (tuple): Tuple containing the latitude and longitude models.
        corrected_lat_col (str): Column name for corrected latitude. Default is "Corrected_Lat".
        corrected_lon_col (str): Column name for corrected longitude. Default is "Corrected_Lon".
        model_name (str): Name of the model used for the transformation. Default is "Model".
        output_path (str): Path to save the regression plot. If None, the plot is shown.

    Returns:
        tuple: Updated DataFrame, MAE and R² scores for latitude and longitude.
    """
    # Load the data
    lat_model, lon_model = model_tuple

    # Extract Ptolemaic coordinates
    X = df[[ptolemy_lat_col, ptolemy_lon_col]].values

    # Predict corrected coordinates
    if lat_model is not None and lon_model is not None:
        df[corrected_lat_col] = lat_model.predict(X)
        df[corrected_lon_col] = lon_model.predict(X)
    else:
        df[corrected_lat_col] = df[ptolemy_lat_col]
        df[corrected_lon_col] = df[ptolemy_lon_col]

    # Calculate residuals
    df["Residual_Lat"] = df[modern_lat_col] - df[corrected_lat_col]
    df["Residual_Lon"] = df[modern_lon_col] - df[corrected_lon_col]

    # Calculate R² scores
    r2_lat = r2_score(df[modern_lat_col], df[corrected_lat_col])
    r2_lon = r2_score(df[modern_lon_col], df[corrected_lon_col])

    # Calculate MAE
    mae_lat = mean_absolute_error(df[modern_lat_col], df[corrected_lat_col])
    mae_lon = mean_absolute_error(df[modern_lon_col], df[corrected_lon_col])

    # Plot regression and residual plots
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))

    # Latitude regression plot
    axes[0, 0].scatter(df[modern_lat_col], df[corrected_lat_col], alpha=0.7, color="blue")
    axes[0, 0].plot(
        [df[modern_lat_col].min(), df[modern_lat_col].max()],
        [df[modern_lat_col].min(), df[modern_lat_col].max()],
        color="red",
        linestyle="--",
    )
    axes[0, 0].set_title(f"{model_name} Latitude Regression (R²={r2_lat:.2f}, MAE={mae_lat:.2f})")
    axes[0, 0].set_xlabel("Actual Modern Latitude")
    axes[0, 0].set_ylabel("Predicted Modern Latitude")

    # Longitude regression plot
    axes[0, 1].scatter(df[modern_lon_col], df[corrected_lon_col], alpha=0.7, color="green")
    axes[0, 1].plot(
        [df[modern_lon_col].min(), df[modern_lon_col].max()],
        [df[modern_lon_col].min(), df[modern_lon_col].max()],
        color="red",
        linestyle="--",
    )
    axes[0, 1].set_title(f"{model_name} Longitude Regression (R²={r2_lon:.2f}, MAE={mae_lon:.2f})")
    axes[0, 1].set_xlabel("Actual Modern Longitude")
    axes[0, 1].set_ylabel("Predicted Modern Longitude")

    # Latitude residual plot
    axes[1, 0].scatter(df[modern_lat_col], df["Residual_Lat"], alpha=0.7, color="purple")
    axes[1, 0].axhline(0, color="red", linestyle="--")
    axes[1, 0].set_title(f"{model_name} Latitude Residuals")
    axes[1, 0].set_xlabel("Actual Modern Latitude")
    axes[1, 0].set_ylabel("Residuals (Modern - Predicted)")

    # Longitude residual plot
    axes[1, 1].scatter(df[modern_lon_col], df["Residual_Lon"], alpha=0.7, color="orange")
    axes[1, 1].axhline(0, color="red", linestyle="--")
    axes[1, 1].set_title(f"{model_name} Longitude Residuals")
    axes[1, 1].set_xlabel("Actual Modern Longitude")
    axes[1, 1].set_ylabel("Residuals (Modern - Predicted)")

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()

    return df, {"MAE_Lat": mae_lat, "R2_Lat": r2_lat, "MAE_Lon": mae_lon, "R2_Lon": r2_lon}


def fit_polynomial_model(
    df,
    ptolemy_lat_col,
    ptolemy_lon_col,
    modern_lat_col,
    modern_lon_col,
    degree=2,
    output_path=None,
):
    """
    Fits a polynomial regression model to transform Ptolemaic coordinates into modern coordinates.

    Args:
        filename (str): Path to the Excel file containing the data.
        ptolemy_lat_col (str): Column name for Ptolemaic latitude.
        ptolemy_lon_col (str): Column name for Ptolemaic longitude.
        modern_lat_col (str): Column name for modern latitude.
        modern_lon_col (str): Column name for modern longitude.
        degree (int): Degree of the polynomial to fit. Default is 2.
        output_path (str): Path to save the fitted models. If None, models are not saved.

    Returns:
        tuple: Two scikit-learn pipelines, one for latitude and one for longitude.
    """
    # Load the data
    # df = pd.read_excel(filename)

    # Extract Ptolemaic and modern coordinates
    X = df[[ptolemy_lat_col, ptolemy_lon_col]].values
    y_lat = df[modern_lat_col].values
    y_lon = df[modern_lon_col].values

    # Create polynomial regression pipelines
    lat_model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
    lon_model = make_pipeline(PolynomialFeatures(degree), LinearRegression())

    # Fit the models
    lat_model.fit(X, y_lat)
    lon_model.fit(X, y_lon)

    # Save the models if output_path is provided
    if output_path:
        joblib.dump(lat_model, f"{output_path}_lat_model.pkl")
        joblib.dump(lon_model, f"{output_path}_lon_model.pkl")

    return lat_model, lon_model


def fit_random_forest_model(
    df,
    ptolemy_lat_col,
    ptolemy_lon_col,
    modern_lat_col,
    modern_lon_col,
    n_estimators=100,
    random_state=42,
    output_path=None,
):
    """
    Fits a Random Forest model to transform Ptolemaic coordinates into modern coordinates.

    Args:
        filename (str): Path to the Excel file containing the data.
        ptolemy_lat_col (str): Column name for Ptolemaic latitude.
        ptolemy_lon_col (str): Column name for Ptolemaic longitude.
        modern_lat_col (str): Column name for modern latitude.
        modern_lon_col (str): Column name for modern longitude.
        n_estimators (int): Number of trees in the random forest. Default is 100.
        random_state (int): Random seed for reproducibility. Default is 42.
        output_path (str): Path to save the fitted models. If None, models are not saved.

    Returns:
        tuple: Two Random Forest models, one for latitude and one for longitude.
    """
    # Load the data
    # df = pd.read_excel(filename)

    # Extract Ptolemaic and modern coordinates
    X = df[[ptolemy_lat_col, ptolemy_lon_col]].values
    y_lat = df[modern_lat_col].values
    y_lon = df[modern_lon_col].values

    # Create and fit Random Forest models
    lat_model = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state)
    lon_model = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state)

    lat_model.fit(X, y_lat)
    lon_model.fit(X, y_lon)

    # Save the models if output_path is provided
    if output_path:
        joblib.dump(lat_model, f"{output_path}_lat_model.pkl")
        joblib.dump(lon_model, f"{output_path}_lon_model.pkl")

    return lat_model, lon_model


def fit_xgboost_model(
    df,
    ptolemy_lat_col,
    ptolemy_lon_col,
    modern_lat_col,
    modern_lon_col,
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42,
    output_path=None,
):
    """
    Fits an XGBoost model to transform Ptolemaic coordinates into modern coordinates.

    Args:
        filename (str): Path to the Excel file containing the data.
        ptolemy_lat_col (str): Column name for Ptolemaic latitude.
        ptolemy_lon_col (str): Column name for Ptolemaic longitude.
        modern_lat_col (str): Column name for modern latitude.
        modern_lon_col (str): Column name for modern longitude.
        n_estimators (int): Number of boosting rounds. Default is 100.
        learning_rate (float): Learning rate for the model. Default is 0.1.
        max_depth (int): Maximum depth of the trees. Default is 3.
        random_state (int): Random seed for reproducibility. Default is 42.
        output_path (str): Path to save the fitted models. If None, models are not saved.

    Returns:
        tuple: Two XGBoost models, one for latitude and one for longitude.
    """
    # Load the data
    # df = pd.read_excel(filename)

    # Extract Ptolemaic and modern coordinates
    X = df[[ptolemy_lat_col, ptolemy_lon_col]].values
    y_lat = df[modern_lat_col].values
    y_lon = df[modern_lon_col].values

    # Create and fit XGBoost models
    lat_model = XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        random_state=random_state,
    )
    lon_model = XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        random_state=random_state,
    )

    lat_model.fit(X, y_lat)
    lon_model.fit(X, y_lon)

    # Save the models if output_path is provided
    if output_path:
        joblib.dump(lat_model, f"{output_path}_lat_model.pkl")
        joblib.dump(lon_model, f"{output_path}_lon_model.pkl")

    return lat_model, lon_model


def fit_spline_model(
    df,
    ptolemy_lat_col,
    ptolemy_lon_col,
    modern_lat_col,
    modern_lon_col,
    n_knots=5,
    degree=3,
    output_path=None,
):
    """
    Fits a spline regression model to transform Ptolemaic coordinates into modern coordinates.

    Args:
        df (pd.DataFrame): DataFrame containing the data.
        ptolemy_lat_col (str): Column name for Ptolemaic latitude.
        ptolemy_lon_col (str): Column name for Ptolemaic longitude.
        modern_lat_col (str): Column name for modern latitude.
        modern_lon_col (str): Column name for modern longitude.
        n_knots (int): Number of knots for the spline transformer. Default is 5.
        degree (int): Degree of the spline. Default is 3 (cubic).
        output_path (str): Path to save the fitted models. If None, models are not saved.

    Returns:
        tuple: Two scikit-learn pipelines, one for latitude and one for longitude.
    """
    X = df[[ptolemy_lat_col, ptolemy_lon_col]].values
    y_lat = df[modern_lat_col].values
    y_lon = df[modern_lon_col].values

    # Create spline regression pipelines
    lat_model = make_pipeline(
        SplineTransformer(n_knots=n_knots, degree=degree, include_bias=False),
        LinearRegression(),
    )
    lon_model = make_pipeline(
        SplineTransformer(n_knots=n_knots, degree=degree, include_bias=False),
        LinearRegression(),
    )

    # Fit the models
    lat_model.fit(X, y_lat)
    lon_model.fit(X, y_lon)

    # Save the models if output_path is provided
    if output_path:
        joblib.dump(lat_model, f"{output_path}_lat_model.pkl")
        joblib.dump(lon_model, f"{output_path}_lon_model.pkl")

    return lat_model, lon_model
