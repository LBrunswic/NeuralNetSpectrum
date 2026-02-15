"""
Computation graph extraction from PyTorch models.

This module extracts the computation graph from a PyTorch nn.Module,
identifying layers and their connections for spectral analysis.
"""

import torch
import torch.nn as nn
from typing import Tuple, List, Optional
from dataclasses import dataclass


@dataclass
class LayerInfo:
    """
    Information about a single layer in the computation graph.

    Attributes:
        module: The PyTorch module (nn.Linear, nn.Conv2d, etc.)
        layer_type: String identifier ('linear', 'conv2d', 'relu', etc.)
        input_shape: Shape of input tensor to this layer
        output_shape: Shape of output tensor from this layer
        has_weights: Whether the layer has trainable weights
        has_bias: Whether the layer has a bias term
        index: Position in the sequential computation
    """
    module: nn.Module
    layer_type: str
    input_shape: Tuple[int, ...]
    output_shape: Tuple[int, ...]
    has_weights: bool
    has_bias: bool
    index: int


@dataclass
class ComputationGraph:
    """
    Represents the extracted computation graph of a neural network.

    Attributes:
        layers: List of LayerInfo objects in forward pass order
        connections: Adjacency information (for residual connections)
        input_shape: Input shape to the network
        output_shape: Output shape from the network
    """
    layers: List[LayerInfo]
    connections: List[Tuple[int, int]]  # (from_layer_idx, to_layer_idx)
    input_shape: Tuple[int, ...]
    output_shape: Tuple[int, ...]


def extract_computation_graph(
    model: nn.Module,
    input_shape: Tuple[int, ...],
    device: torch.device = torch.device('cpu'),
    dtype: torch.dtype = torch.float32
) -> ComputationGraph:
    """
    Extract computation graph from a PyTorch model.

    Args:
        model: PyTorch nn.Module to analyze
        input_shape: Shape of input tensor (excluding batch dimension)
        device: Device for computation
        dtype: Data type for tensors

    Returns:
        ComputationGraph object representing the model structure

    Implementation Strategy:
    1. For nn.Sequential models: Direct layer extraction
    2. For general models: Use forward hooks to trace execution
    3. Track shape changes through each layer
    4. Identify skip connections and branching

    TODO (Phase 1 - MVP):
    - Implement Sequential model extraction
    - Support basic layers: Linear, Conv2d, ReLU, Tanh, Sigmoid
    - Shape inference through layers

    TODO (Phase 2):
    - General model graph extraction using hooks
    - Residual connection detection
    - Parallel branch handling

    TODO (Phase 3):
    - Attention mechanism decomposition
    - Dynamic control flow handling
    - Submodule recursion

    Example:
        >>> import torch.nn as nn
        >>> model = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 5))
        >>> graph = extract_computation_graph(model, input_shape=(10,))
        >>> print(f"Found {len(graph.layers)} layers")
        Found 3 layers
    """
    # Phase 1 MVP: Handle Sequential models
    if isinstance(model, nn.Sequential):
        return _extract_sequential(model, input_shape, device, dtype)

    # Phase 2: Handle general models
    # TODO: Implement hook-based extraction
    raise NotImplementedError(
        "Only nn.Sequential models are currently supported. "
        "General model support coming in Phase 2."
    )


def _extract_sequential(
    model: nn.Sequential,
    input_shape: Tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype
) -> ComputationGraph:
    """
    Extract computation graph from nn.Sequential model.

    Algorithm:
    1. Create dummy input tensor
    2. Forward pass, tracking shapes after each layer
    3. Extract layer information (type, dimensions, parameters)
    4. Build ComputationGraph object

    Implementation Notes:
    - Use model.eval() to ensure deterministic behavior
    - Track both module and its output shape
    - Identify which layers have parameters vs. are activations
    """
    layers = []
    connections = []  # Sequential models have linear connections

    # Create dummy input for shape inference
    batch_size = 1
    x = torch.zeros(batch_size, *input_shape, device=device, dtype=dtype)

    current_shape = input_shape

    # Iterate through sequential layers
    for idx, module in enumerate(model):
        layer_type = _identify_layer_type(module)

        # Forward pass to get output shape
        with torch.no_grad():
            x = module(x)

        output_shape = tuple(x.shape[1:])  # Exclude batch dimension

        # Check for weights and biases
        has_weights = _has_parameters(module, 'weight')
        has_bias = _has_parameters(module, 'bias')

        layer_info = LayerInfo(
            module=module,
            layer_type=layer_type,
            input_shape=current_shape,
            output_shape=output_shape,
            has_weights=has_weights,
            has_bias=has_bias,
            index=idx
        )

        layers.append(layer_info)

        # Update current shape for next layer
        current_shape = output_shape

        # Add connection from previous layer (if not first layer)
        if idx > 0:
            connections.append((idx - 1, idx))

    return ComputationGraph(
        layers=layers,
        connections=connections,
        input_shape=input_shape,
        output_shape=current_shape
    )


def _identify_layer_type(module: nn.Module) -> str:
    """
    Identify the type of a PyTorch module.

    Args:
        module: PyTorch module

    Returns:
        String identifier for the layer type

    Supported Types (Phase 1):
    - 'linear': nn.Linear
    - 'conv2d': nn.Conv2d
    - 'relu': nn.ReLU
    - 'tanh': nn.Tanh
    - 'sigmoid': nn.Sigmoid

    TODO (Phase 2):
    - 'batch_norm': nn.BatchNorm1d, nn.BatchNorm2d
    - 'layer_norm': nn.LayerNorm
    - 'dropout': nn.Dropout
    - 'maxpool': nn.MaxPool2d
    - 'avgpool': nn.AvgPool2d

    TODO (Phase 3):
    - 'attention': nn.MultiheadAttention
    - 'lstm': nn.LSTM
    - 'gru': nn.GRU
    """
    module_type = type(module).__name__.lower()

    # Map PyTorch module names to our identifiers
    type_mapping = {
        'linear': 'linear',
        'conv2d': 'conv2d',
        'relu': 'relu',
        'tanh': 'tanh',
        'sigmoid': 'sigmoid',
        # Phase 2 additions:
        'batchnorm1d': 'batch_norm',
        'batchnorm2d': 'batch_norm',
        'layernorm': 'layer_norm',
        'dropout': 'dropout',
        'maxpool2d': 'maxpool',
        'avgpool2d': 'avgpool',
    }

    return type_mapping.get(module_type, 'unknown')


def _has_parameters(module: nn.Module, param_name: str) -> bool:
    """
    Check if a module has a specific parameter.

    Args:
        module: PyTorch module
        param_name: Name of parameter to check ('weight', 'bias', etc.)

    Returns:
        True if the parameter exists and is not None
    """
    return hasattr(module, param_name) and getattr(module, param_name) is not None
