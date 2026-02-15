"""
NeuralNetSpectrum: Spectral Analysis of Neural Networks via Free Probability

This library provides tools for analyzing the spectral properties of neural network
architectures using free probability theory, random matrix theory, and mean field theory.

Main Features:
- Pre-training spectral analysis of PyTorch models
- Dynamical isometry score computation
- Edge of chaos metrics
- Initialization recommendations
- Trainability predictions

Basic Usage:
    >>> from neural_spectrum import SpectralAnalyzer
    >>> import torch.nn as nn
    >>>
    >>> model = nn.Sequential(
    ...     nn.Linear(784, 512), nn.Tanh(),
    ...     nn.Linear(512, 10)
    ... )
    >>>
    >>> analyzer = SpectralAnalyzer(model, input_shape=(784,))
    >>> report = analyzer.analyze()
    >>> print(report)
"""

from .version import __version__
from .core.analyzer import SpectralAnalyzer
from .core.report import AnalysisReport

# Convenience function
def analyze(model, input_shape, method='free_probability', **kwargs):
    """
    Quick analysis function for common use cases.

    Args:
        model: PyTorch nn.Module
        input_shape: Tuple specifying input dimensions (excluding batch)
        method: 'free_probability' (fast) or 'empirical' (accurate but slow)
        **kwargs: Additional arguments passed to SpectralAnalyzer.analyze()

    Returns:
        AnalysisReport object with spectral properties

    Example:
        >>> import torch.nn as nn
        >>> from neural_spectrum import analyze
        >>>
        >>> model = nn.Sequential(nn.Linear(100, 50), nn.ReLU(), nn.Linear(50, 10))
        >>> report = analyze(model, input_shape=(100,))
        >>> print(f"Isometry Score: {report.isometry_score:.2f}")
    """
    analyzer = SpectralAnalyzer(model, input_shape)
    return analyzer.analyze(method=method, **kwargs)


__all__ = [
    '__version__',
    'SpectralAnalyzer',
    'AnalysisReport',
    'analyze',
]
