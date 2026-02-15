"""
Main free probability computation engine.

This module implements the FreeConvolutionEngine class which orchestrates
free probability calculations for neural network spectral analysis.
"""

import numpy as np
from typing import Callable, List, Dict, Tuple, Optional
from dataclasses import dataclass

from .transforms import STransform, RTransform
from .distributions import marchenko_pastur_density, orthogonal_s_transform


@dataclass
class LayerSpectralInfo:
    """
    Spectral information for a single layer.

    Attributes:
        layer_type: Type of layer ('linear', 'conv2d', 'relu', etc.)
        input_dim: Input dimension
        output_dim: Output dimension
        weight_init: Initialization scheme ('gaussian', 'orthogonal', etc.)
        activation: Activation function ('relu', 'tanh', 'sigmoid', None)
        s_transform: Callable representing the S-transform
    """
    layer_type: str
    input_dim: int
    output_dim: int
    weight_init: str
    activation: Optional[str]
    s_transform: Optional[Callable] = None


class FreeConvolutionEngine:
    """
    Engine for computing spectral densities via free probability theory.

    This class implements the core free probability operations needed for
    analyzing neural network Jacobian spectra.

    Key Operations:
    1. Compute S-transform for individual layers
    2. Compose S-transforms via multiplication (free multiplicative convolution)
    3. Invert composed S-transform to recover spectral density

    Mathematical Foundation:
    For freely independent random matrices A and B:
    - Additive: ρ_{A+B} = ρ_A ⊞ ρ_B (free additive convolution)
    - Multiplicative: ρ_{AB} = ρ_A ⊠ ρ_B (free multiplicative convolution)

    The S-transform linearizes multiplication:
    S_{AB}(z) = S_A(z) · S_B(z)

    Example:
        >>> engine = FreeConvolutionEngine()
        >>> # Create layer info
        >>> layer1 = LayerSpectralInfo(
        ...     layer_type='linear', input_dim=100, output_dim=50,
        ...     weight_init='gaussian', activation='tanh'
        ... )
        >>> # Compute S-transform
        >>> s1 = engine.compute_layer_s_transform(layer1)
        >>> # Compose multiple layers
        >>> layers = [layer1, layer2, layer3]
        >>> density = engine.compute_composed_density(layers)
    """

    def __init__(self, numerical_precision: float = 1e-6):
        """
        Initialize the free convolution engine.

        Args:
            numerical_precision: Tolerance for numerical inversions
        """
        self.precision = numerical_precision
        self._cache = {}  # Cache computed S-transforms

    def compute_layer_s_transform(
        self,
        layer_info: LayerSpectralInfo
    ) -> Callable[[complex], complex]:
        """
        Compute the S-transform for a single layer's Jacobian.

        The layer Jacobian is J = W · D where:
        - W is the weight matrix
        - D is a diagonal matrix of activation derivatives

        Args:
            layer_info: Spectral information about the layer

        Returns:
            Callable S-transform function S(z)

        Implementation Strategy:
        1. Compute S-transform S_W(z) for weight matrix
        2. Compute S-transform S_D(z) for activation derivatives
        3. Compose: S_J(z) = S_W(z) · S_D(z)

        Weight Matrix S-transforms:
        - Gaussian: Use Marchenko-Pastur S-transform
        - Orthogonal: S(z) = 1 (identity)
        - Scaled: S(z) = α · S_base(z) for scaling α

        Activation Derivative S-transforms:
        - Linear (identity): S(z) = 1
        - ReLU: S(z) ≈ 0.5 (half units active, half zero)
        - Tanh/Sigmoid: S(z) depends on input distribution statistics

        TODO (Phase 1 - MVP):
        - Implement Gaussian weight S-transform
        - Implement orthogonal weight S-transform
        - Implement basic activation S-transforms (ReLU, Tanh, Sigmoid)

        TODO (Phase 2):
        - Implement convolution layer S-transforms
        - Implement BatchNorm S-transforms
        - Handle more complex activation statistics

        TODO (Phase 3):
        - Implement attention mechanism S-transforms
        - Handle gated activations (LSTM, GRU)
        """
        cache_key = self._get_cache_key(layer_info)
        if cache_key in self._cache:
            return self._cache[cache_key]

        # Compute weight matrix S-transform
        s_weight = self._weight_s_transform(
            layer_info.input_dim,
            layer_info.output_dim,
            layer_info.weight_init
        )

        # Compute activation S-transform
        s_activation = self._activation_s_transform(layer_info.activation)

        # Compose: S_J(z) = S_W(z) · S_A(z)
        def composed_s_transform(z: complex) -> complex:
            return s_weight(z) * s_activation(z)

        self._cache[cache_key] = composed_s_transform
        return composed_s_transform

    def _weight_s_transform(
        self,
        input_dim: int,
        output_dim: int,
        init_scheme: str
    ) -> Callable[[complex], complex]:
        """
        Compute S-transform for weight matrix.

        Args:
            input_dim: Number of inputs
            output_dim: Number of outputs
            init_scheme: Initialization scheme ('gaussian', 'orthogonal', etc.)

        Returns:
            S-transform function for the weight matrix

        Mathematical Details:

        GAUSSIAN INITIALIZATION:
        For W ~ N(0, σ²/n) where n = input_dim:
        - Singular values of W follow Marchenko-Pastur distribution
        - Aspect ratio: γ = output_dim / input_dim
        - S-transform: S(z) = (1 + γz) / (1 + z)

        ORTHOGONAL INITIALIZATION:
        For W being orthogonal matrix:
        - All singular values equal 1
        - S-transform: S(z) = 1 (identity transform)

        SCALED INITIALIZATION:
        For W = α · W₀ where W₀ has known distribution:
        - Singular values scale by |α|
        - S-transform: S(z) = S_{W₀}(α² z) (scaling property)
        """
        if init_scheme == 'orthogonal':
            return orthogonal_s_transform()

        elif init_scheme == 'gaussian':
            aspect_ratio = output_dim / input_dim
            return self._marchenko_pastur_s_transform(aspect_ratio)

        else:
            # Default to Gaussian
            print(f"Warning: Unknown init scheme '{init_scheme}', using Gaussian")
            aspect_ratio = output_dim / input_dim
            return self._marchenko_pastur_s_transform(aspect_ratio)

    def _marchenko_pastur_s_transform(
        self,
        aspect_ratio: float
    ) -> Callable[[complex], complex]:
        """
        S-transform for Marchenko-Pastur distribution.

        For aspect ratio γ = m/n:
        S(z) = (1 + γz) / (1 + z)

        Args:
            aspect_ratio: Ratio of output_dim / input_dim

        Returns:
            S-transform function
        """
        gamma = aspect_ratio

        def s_transform(z: complex) -> complex:
            return (1 + gamma * z) / (1 + z)

        return s_transform

    def _activation_s_transform(
        self,
        activation: Optional[str]
    ) -> Callable[[complex], complex]:
        """
        Compute S-transform for activation function derivative.

        Args:
            activation: Activation function name or None

        Returns:
            S-transform function for the activation derivative

        Mathematical Details:

        The activation contributes a diagonal matrix D to the Jacobian:
        J = W · D where D_ii = σ'(z_i)

        For the S-transform, we need the spectral density of D.
        Since D is diagonal, its singular values are |σ'(z_i)|.

        IDENTITY (no activation):
        D = I → all eigenvalues = 1 → S(z) = 1

        RELU:
        σ'(z) = 1{z > 0}
        Approximately half units active → effective scaling by √0.5
        S(z) = 1 (but with modified singular value support)

        TANH:
        σ'(z) = 1 - tanh²(z)
        For z ~ N(0, σ²), need to compute expectation
        Empirically: E[σ'(z)] ≈ 0.6 for typical σ
        S(z) ≈ constant (diagonal scaling)

        SIGMOID:
        σ'(z) = sigmoid(z) · (1 - sigmoid(z))
        Similar analysis to tanh

        TODO (Phase 1):
        - Implement constant approximations for common activations
        - Validate against empirical statistics

        TODO (Phase 2):
        - Implement full distribution-dependent S-transforms
        - Use actual forward pass statistics
        """
        if activation is None or activation == 'linear':
            # Identity: S(z) = 1
            return lambda z: 1.0

        elif activation == 'relu':
            # ReLU: approximately half units active
            # This is a simplified model
            # TODO: Improve with actual statistics
            return lambda z: 1.0  # Simplified

        elif activation in ['tanh', 'sigmoid']:
            # For typical input distributions, derivatives are ~0.5-0.7
            # This is a rough approximation
            # TODO: Compute from actual forward pass statistics
            scaling = 0.6  # Empirical average
            return lambda z: scaling

        else:
            print(f"Warning: Unknown activation '{activation}', using identity")
            return lambda z: 1.0

    def compose_s_transforms(
        self,
        s_transforms: List[Callable[[complex], complex]]
    ) -> Callable[[complex], complex]:
        """
        Compose multiple S-transforms via multiplication.

        For freely independent matrices A₁, A₂, ..., Aₙ:
        S_{A₁ · A₂ · ... · Aₙ}(z) = S₁(z) · S₂(z) · ... · Sₙ(z)

        Args:
            s_transforms: List of S-transform functions

        Returns:
            Composed S-transform function

        Example:
            >>> s1 = lambda z: (1 + z) / (1 + 0.5*z)
            >>> s2 = lambda z: (1 + 2*z) / (1 + z)
            >>> s_composed = engine.compose_s_transforms([s1, s2])
            >>> result = s_composed(0.5 + 0.1j)
        """
        def composed(z: complex) -> complex:
            result = 1.0
            for s_func in s_transforms:
                result *= s_func(z)
            return result

        return composed

    def invert_s_transform(
        self,
        s_transform: Callable[[complex], complex],
        support: Optional[Tuple[float, float]] = None,
        num_points: int = 1000
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Invert S-transform to recover spectral density.

        This is the most numerically delicate operation in free probability.

        Args:
            s_transform: S-transform function to invert
            support: Optional tuple (min_sv, max_sv) for singular value range
            num_points: Number of points for density evaluation

        Returns:
            Tuple of (singular_values, density) arrays

        Mathematical Approach:
        1. The S-transform S(z) and Stieltjes transform M(z) are related by:
           S(z) = (1 + z) / (z · M((1+z)/z))

        2. The Stieltjes transform is:
           M(z) = ∫ dμ(λ) / (z - λ)

        3. The spectral density ρ(λ) is recovered via:
           ρ(λ) = (1/π) · Im[M(λ + iε)] for small ε > 0

        Numerical Implementation:
        1. For each λ on a grid:
           a. Solve for M(λ + iε) from S-transform relationship
           b. Extract imaginary part: ρ(λ) = Im[M(λ + iε)] / π

        2. This requires solving the implicit equation:
           S(z) = (1 + z) / (z · M((1+z)/z))
           for M given S

        TODO (Phase 1):
        - Implement basic numerical inversion using Newton's method
        - Handle edge cases (support boundaries)
        - Validate on known distributions (Marchenko-Pastur, semicircle)

        TODO (Phase 2):
        - Improve numerical stability
        - Adaptive grid refinement
        - Better support estimation

        References:
        - Bai & Silverstein (2010): "Spectral Analysis of Large Dimensional
          Random Matrices"
        - Couillet & Debbah (2011): "Random Matrix Methods for Wireless
          Communications"
        """
        # TODO: Implement numerical inversion
        # This is placeholder code

        if support is None:
            support = (0.01, 10.0)  # Default support

        singular_values = np.linspace(support[0], support[1], num_points)
        density = np.zeros_like(singular_values)

        # Placeholder: return uniform density
        density[:] = 1.0 / (support[1] - support[0])

        return singular_values, density

    def compute_composed_density(
        self,
        layers: List[LayerSpectralInfo]
    ) -> Dict[str, np.ndarray]:
        """
        Compute spectral density for composed network.

        High-level interface that:
        1. Computes S-transforms for all layers
        2. Composes them via multiplication
        3. Inverts to get spectral density

        Args:
            layers: List of layer spectral information

        Returns:
            Dictionary with 'singular_values' and 'density' arrays

        Example:
            >>> layers = [layer1_info, layer2_info, layer3_info]
            >>> result = engine.compute_composed_density(layers)
            >>> sv = result['singular_values']
            >>> rho = result['density']
            >>> plt.plot(sv, rho)
        """
        # Compute S-transforms
        s_transforms = [
            self.compute_layer_s_transform(layer)
            for layer in layers
        ]

        # Compose
        s_composed = self.compose_s_transforms(s_transforms)

        # Invert
        singular_values, density = self.invert_s_transform(s_composed)

        return {
            'singular_values': singular_values,
            'density': density,
            'support': (singular_values.min(), singular_values.max())
        }

    def _get_cache_key(self, layer_info: LayerSpectralInfo) -> str:
        """Generate cache key for layer S-transform."""
        return (
            f"{layer_info.layer_type}_{layer_info.input_dim}_"
            f"{layer_info.output_dim}_{layer_info.weight_init}_"
            f"{layer_info.activation}"
        )
