"""
Free probability theory implementation for neural network spectral analysis.

This module implements the mathematical machinery of free probability calculus:
- S-transforms and R-transforms
- Free additive and multiplicative convolution
- Spectral density recovery
- Standard distributions (Marchenko-Pastur, Wigner semicircle, etc.)

Mathematical Background:
Free probability theory extends classical probability to non-commuting random
variables (matrices). When random matrices are "freely independent" (a technical
condition satisfied by wide neural network layers), their spectral densities
combine via free convolution operations.

For neural networks, layer Jacobians J_1, J_2, ..., J_L are approximately
freely independent, allowing us to compute the spectral density of the full
Jacobian J = J_L · ... · J_1 analytically.

Key References:
- Mingo & Speicher (2017): "Free Probability and Random Matrices"
- Pennington et al. (2017): "Resurrecting the sigmoid in deep learning"
- Nica & Speicher (2006): "Lectures on the Combinatorics of Free Probability"
"""

from .engine import FreeConvolutionEngine
from .transforms import STransform, RTransform
from .distributions import (
    marchenko_pastur_density,
    wigner_semicircle_density,
    orthogonal_s_transform
)

__all__ = [
    'FreeConvolutionEngine',
    'STransform',
    'RTransform',
    'marchenko_pastur_density',
    'wigner_semicircle_density',
    'orthogonal_s_transform',
]
