# GPU Support for Neural Network Training

The neural network model in this project now supports GPU acceleration for faster training when CUDA-compatible hardware is available.

## Features

- **Automatic GPU Detection**: The system automatically detects if CUDA is available and uses it by default
- **Fallback to CPU**: If GPU is not available or disabled, training falls back to CPU
- **Device-aware Model Loading**: Saved models can be loaded to either GPU or CPU
- **Memory Management**: Models are properly moved between devices for saving and loading

## Usage

### Training with GPU Support

```python
from models import fit_neural_network_model

# GPU will be used automatically if available
lat_model, lon_model = fit_neural_network_model(
    df=your_dataframe,
    ptolemy_lat_col='Ptolemy_Lat',
    ptolemy_lon_col='Ptolemy_Lon',
    modern_lat_col='Modern_Lat', 
    modern_lon_col='Modern_Lon',
    use_gpu=True,  # Default: True
    epochs=1000,
    output_path="models/neural_net"
)
```

### Force CPU Training

```python
# Disable GPU usage
lat_model, lon_model = fit_neural_network_model(
    df=your_dataframe,
    ptolemy_lat_col='Ptolemy_Lat',
    ptolemy_lon_col='Ptolemy_Lon',
    modern_lat_col='Modern_Lat',
    modern_lon_col='Modern_Lon', 
    use_gpu=False,  # Force CPU usage
    epochs=1000
)
```

### Loading Saved Models

```python
from models import load_neural_network_models

# Load models with GPU support
lat_model, lon_model = load_neural_network_models(
    lat_model_path="models/neural_net_lat_model.pkl",
    lon_model_path="models/neural_net_lon_model.pkl",
    use_gpu=True  # Use GPU if available
)
```

## Performance Benefits

- **Training Speed**: GPU training can be significantly faster, especially for larger datasets
- **Memory Efficiency**: Proper device management ensures efficient memory usage
- **Compatibility**: Models trained on GPU can be used on CPU and vice versa

## Requirements

- PyTorch with CUDA support
- NVIDIA GPU with CUDA drivers installed
- Sufficient GPU memory for model and data

## Device Information

The system will automatically display which device is being used:

```
Using GPU: NVIDIA T1200 Laptop GPU
```

or

```
Using CPU for training
```