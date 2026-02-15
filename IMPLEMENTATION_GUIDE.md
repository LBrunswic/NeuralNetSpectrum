# Implementation Guide for Developers

This document provides detailed mathematical and algorithmic guidance for implementing the core components of NeuralNetSpectrum.

---

## Table of Contents

1. [Free Probability S-Transform Inversion](#s-transform-inversion)
2. [Layer Jacobian Computation](#layer-jacobian-computation)
3. [Spectral Metrics](#spectral-metrics)
4. [Numerical Stability](#numerical-stability)
5. [Performance Optimization](#performance-optimization)

---

## Free Probability S-Transform Inversion

### Problem Statement

Given an S-transform function S(z), recover the spectral density ρ(σ).

### Mathematical Background

The S-transform S(z) and Stieltjes transform M(z) are related by:

```
S(z) = (1 + z) / (z · M((1+z)/z))
```

The Stieltjes transform is defined as:

```
M(z) = ∫ dμ(λ) / (z - λ)
```

The spectral density is recovered via:

```
ρ(λ) = (1/π) · lim_{ε→0+} Im[M(λ + iε)]
```

### Algorithm

**Input**: S-transform function S(z)
**Output**: Arrays (σ, ρ) representing spectral density

```python
def invert_s_transform(
    s_transform: Callable[[complex], complex],
    num_points: int = 1000,
    support: Tuple[float, float] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Invert S-transform to recover spectral density.

    Algorithm:
    1. If support not given, estimate from S-transform behavior
    2. Create grid of points in support
    3. For each point σ:
       a. Set z = σ + i·ε for small ε
       b. Solve for M(z) from S-transform relation
       c. Extract density: ρ(σ) = Im[M(z)] / π
    4. Return (σ, ρ) arrays
    """

    # Step 1: Estimate support if needed
    if support is None:
        support = estimate_support(s_transform)

    sigma_min, sigma_max = support
    sigma = np.linspace(sigma_min, sigma_max, num_points)
    rho = np.zeros_like(sigma)

    # Small imaginary part for numerical stability
    epsilon = 1e-4

    # Step 2: Compute density at each point
    for i, s in enumerate(sigma):
        z = s + 1j * epsilon

        # Solve for M(z) from S(z) = (1+z) / (z·M((1+z)/z))
        # This is: M((1+z)/z) = (1+z) / (z·S(z))

        # First evaluate S(z)
        s_val = s_transform(z)

        # Then compute M at the transformed argument
        z_transformed = (1 + z) / z
        m_val = (1 + z) / (z * s_val)

        # Extract imaginary part for density
        rho[i] = np.imag(m_val) / np.pi

    # Ensure density is non-negative (numerical errors can cause small negatives)
    rho = np.maximum(rho, 0)

    # Normalize to integrate to 1
    rho = rho / np.trapz(rho, sigma)

    return sigma, rho


def estimate_support(s_transform: Callable[[complex], complex]) -> Tuple[float, float]:
    """
    Estimate support of spectral density from S-transform.

    The support edges occur where the density goes to zero.
    This can be detected by analyzing the S-transform's behavior.

    For Marchenko-Pastur: support is [λ_-, λ_+] where
    λ_± = (1 ± √γ)² for aspect ratio γ

    General case: use binary search to find where Im[M(σ+iε)] → 0
    """
    # TODO: Implement robust support estimation
    # For now, use conservative default
    return (0.01, 10.0)
```

### Validation Test

Validate on Marchenko-Pastur distribution:

```python
def test_marchenko_pastur_inversion():
    """Test S-transform inversion on known distribution."""
    # Marchenko-Pastur parameters
    gamma = 0.5  # aspect ratio

    # Known support
    lambda_minus = (1 - np.sqrt(gamma))**2
    lambda_plus = (1 + np.sqrt(gamma))**2
    support = (lambda_minus, lambda_plus)

    # S-transform: S(z) = (1 + γz) / (1 + z)
    def mp_s_transform(z):
        return (1 + gamma * z) / (1 + z)

    # Invert
    sigma, rho = invert_s_transform(mp_s_transform, support=support)

    # Known analytical density
    def mp_density(x):
        if lambda_minus <= x <= lambda_plus:
            return (1/(2*np.pi*gamma*x)) * np.sqrt(
                (lambda_plus - x) * (x - lambda_minus)
            )
        return 0

    # Compare
    rho_true = np.array([mp_density(s) for s in sigma])
    error = np.linalg.norm(rho - rho_true) / np.linalg.norm(rho_true)

    assert error < 0.1, f"Inversion error too large: {error}"
```

---

## Layer Jacobian Computation

### Fully Connected Layer

For layer: h_out = σ(W · h_in + b)

**Jacobian**: J = diag(σ'(z)) · W where z = W · h_in + b

#### Implementation

```python
def compute_linear_layer_jacobian_stats(
    layer: nn.Linear,
    input_sample: torch.Tensor
) -> Dict[str, Any]:
    """
    Compute Jacobian statistics for a linear layer.

    Args:
        layer: PyTorch Linear layer
        input_sample: Sample input tensor (for activation statistics)

    Returns:
        Dictionary with:
        - weight_singular_values: SVD of weight matrix
        - activation_derivatives: Statistics of σ'(z)
        - input_dim, output_dim
        - estimated_jacobian_spectrum: Combined effect
    """
    weight = layer.weight.detach()

    # Compute weight matrix singular values
    U, S, Vh = torch.svd(weight)
    weight_singular_values = S.cpu().numpy()

    # If we have activation info, compute derivative statistics
    # (This requires knowing the activation function)
    activation_derivatives = None  # Computed separately

    return {
        'weight_singular_values': weight_singular_values,
        'weight_sv_mean': float(S.mean()),
        'weight_sv_std': float(S.std()),
        'weight_condition_number': float(S.max() / S.min()),
        'input_dim': layer.in_features,
        'output_dim': layer.out_features,
        'aspect_ratio': layer.out_features / layer.in_features,
    }
```

### Activation Functions

For activation σ(·), need statistics of derivative σ'(z).

#### ReLU

```python
def compute_relu_derivative_stats(
    pre_activation: torch.Tensor
) -> Dict[str, float]:
    """
    Compute statistics of ReLU derivative.

    ReLU: σ(z) = max(0, z)
    Derivative: σ'(z) = 1{z > 0}

    Statistics:
    - Fraction of active units: P(z > 0)
    - Effective singular value scaling: √P(z > 0)
    """
    z = pre_activation.detach()
    active_fraction = (z > 0).float().mean().item()

    return {
        'activation': 'relu',
        'active_fraction': active_fraction,
        'derivative_mean': active_fraction,
        'derivative_std': np.sqrt(active_fraction * (1 - active_fraction)),
        'effective_scaling': np.sqrt(active_fraction),
    }
```

#### Tanh

```python
def compute_tanh_derivative_stats(
    pre_activation: torch.Tensor
) -> Dict[str, float]:
    """
    Compute statistics of tanh derivative.

    Tanh: σ(z) = tanh(z)
    Derivative: σ'(z) = 1 - tanh²(z) = sech²(z)

    For z ~ N(0, σ²):
    - E[σ'(z)] ≈ 0.6 for typical σ
    - Var[σ'(z)] depends on σ
    """
    z = pre_activation.detach()

    # Compute tanh(z)
    tanh_z = torch.tanh(z)

    # Derivative is 1 - tanh²(z)
    derivative = 1 - tanh_z**2

    return {
        'activation': 'tanh',
        'derivative_mean': float(derivative.mean()),
        'derivative_std': float(derivative.std()),
        'derivative_min': float(derivative.min()),
        'derivative_max': float(derivative.max()),
        'saturation_fraction': float((derivative < 0.1).float().mean()),
    }
```

### Full Network Jacobian

Two approaches:

#### 1. Empirical (Exact but Slow)

```python
def compute_full_jacobian_empirical(
    model: nn.Module,
    input_shape: Tuple[int, ...]
) -> torch.Tensor:
    """
    Compute full Jacobian via PyTorch autograd.

    Warning: O(n²) memory, O(n³) time for SVD.
    Only practical for small networks (< 10k parameters).
    """
    # Create dummy input
    x = torch.randn(1, *input_shape, requires_grad=True)

    # Forward pass
    y = model(x)

    # Compute Jacobian
    jacobian = torch.autograd.functional.jacobian(
        lambda x: model(x).squeeze(),
        x
    )

    # Reshape to matrix
    jac_matrix = jacobian.view(y.numel(), x.numel())

    return jac_matrix
```

#### 2. Free Probability (Fast Approximation)

```python
def compute_jacobian_spectrum_free_prob(
    layers: List[LayerInfo]
) -> np.ndarray:
    """
    Compute Jacobian spectrum via free probability.

    Fast: O(n) time and space.
    Approximate: assumes free independence.
    """
    engine = FreeConvolutionEngine()

    # Compute S-transform for each layer
    s_transforms = []
    for layer_info in layers:
        s_func = engine.compute_layer_s_transform(layer_info)
        s_transforms.append(s_func)

    # Compose via multiplication
    s_composed = engine.compose_s_transforms(s_transforms)

    # Invert to get spectrum
    sigma, rho = engine.invert_s_transform(s_composed)

    return sigma, rho
```

---

## Spectral Metrics

### Dynamical Isometry Score

**Definition**: Measure of how close singular values are to 1.

```python
def compute_isometry_score(singular_values: np.ndarray) -> float:
    """
    Compute dynamical isometry score.

    DI-Score = 1 - std(log σ) / mean(|log σ|)

    Properties:
    - Score = 1: perfect isometry (all σ = 1)
    - Score = 0: maximally non-isometric
    - Score ∈ [0, 1]

    Args:
        singular_values: Array of singular values

    Returns:
        Isometry score in [0, 1]
    """
    # Remove zeros (can occur at boundaries)
    sv = singular_values[singular_values > 1e-10]

    if len(sv) == 0:
        return 0.0

    # Compute log singular values
    log_sv = np.log(sv)

    # Score based on concentration around 0 (since log(1) = 0)
    std_log_sv = np.std(log_sv)
    mean_abs_log_sv = np.mean(np.abs(log_sv))

    if mean_abs_log_sv < 1e-10:
        # Already perfectly isometric
        return 1.0

    score = 1.0 - std_log_sv / mean_abs_log_sv

    # Clamp to [0, 1]
    return np.clip(score, 0.0, 1.0)
```

### Edge of Chaos Parameter

**Definition**: Lyapunov exponent measuring sensitivity to perturbations.

```python
def compute_chaos_parameter(
    model: nn.Module,
    input_shape: Tuple[int, ...],
    num_samples: int = 100
) -> float:
    """
    Compute edge of chaos parameter (Lyapunov exponent).

    Algorithm:
    1. Sample random inputs x₁, x₂, ..., xₙ
    2. Add small perturbation: x̃ᵢ = xᵢ + ε·δᵢ
    3. Forward pass: yᵢ = f(xᵢ), ỹᵢ = f(x̃ᵢ)
    4. Compute: χ = E[‖ỹ - y‖] / E[‖δ‖]

    Interpretation:
    - χ < 1: Ordered phase (signals decay)
    - χ = 1: Critical point (edge of chaos)
    - χ > 1: Chaotic phase (signals grow)

    Args:
        model: PyTorch model
        input_shape: Input tensor shape
        num_samples: Number of random samples

    Returns:
        Chaos parameter χ
    """
    model.eval()

    epsilon = 1e-3  # Perturbation size

    ratios = []

    for _ in range(num_samples):
        # Random input
        x = torch.randn(1, *input_shape)

        # Random perturbation (same norm as epsilon)
        delta = torch.randn_like(x)
        delta = delta / delta.norm() * epsilon

        # Perturbed input
        x_perturbed = x + delta

        # Forward pass
        with torch.no_grad():
            y = model(x)
            y_perturbed = model(x_perturbed)

        # Compute ratio
        output_diff = (y_perturbed - y).norm()
        input_diff = delta.norm()

        ratio = output_diff / input_diff
        ratios.append(ratio.item())

    # Average ratio is the chaos parameter
    chaos_param = np.mean(ratios)

    return chaos_param
```

### Condition Number

```python
def compute_condition_number(singular_values: np.ndarray) -> float:
    """
    Compute condition number of Jacobian.

    κ = σ_max / σ_min

    Interpretation:
    - κ ≈ 1: Well-conditioned (isometric)
    - κ ≫ 1: Ill-conditioned (gradient pathology)
    """
    sv = singular_values[singular_values > 1e-10]

    if len(sv) == 0:
        return float('inf')

    return sv.max() / sv.min()
```

---

## Numerical Stability

### Handling Small/Large Singular Values

```python
def stable_log_singular_values(sv: np.ndarray, epsilon: float = 1e-10) -> np.ndarray:
    """
    Compute log of singular values with numerical stability.

    Issues:
    - log(0) = -∞
    - Very small sv lead to large negative logs

    Solution: Threshold at epsilon
    """
    sv_clipped = np.maximum(sv, epsilon)
    return np.log(sv_clipped)
```

### Avoiding Overflow in Products

```python
def stable_product_singular_values(svs_list: List[np.ndarray]) -> np.ndarray:
    """
    Compute product of singular values in log space.

    Direct product: ∏ᵢ σᵢ can overflow/underflow
    Log space: exp(∑ᵢ log σᵢ) is stable
    """
    log_sv = np.zeros_like(svs_list[0])

    for svs in svs_list:
        log_sv += np.log(np.maximum(svs, 1e-10))

    return np.exp(log_sv)
```

---

## Performance Optimization

### Caching

```python
class CachedSpectralAnalyzer:
    """
    Analyzer with caching of expensive computations.
    """

    def __init__(self):
        self._cache = {}

    def _cache_key(self, layer: nn.Module) -> str:
        """Generate cache key for layer."""
        # Use parameter hash
        param_data = torch.cat([p.flatten() for p in layer.parameters()])
        return hashlib.sha256(param_data.cpu().numpy().tobytes()).hexdigest()

    def get_layer_stats(self, layer: nn.Module) -> Dict:
        """Get layer stats with caching."""
        key = self._cache_key(layer)

        if key not in self._cache:
            self._cache[key] = compute_layer_stats(layer)

        return self._cache[key]
```

### Batch Processing

```python
def compute_jacobian_batch(
    model: nn.Module,
    inputs: torch.Tensor
) -> torch.Tensor:
    """
    Compute Jacobians for batch of inputs efficiently.

    Uses vmap for vectorization.
    """
    # PyTorch 2.0+ has functorch.vmap
    from torch.func import vmap, jacrev

    # Vectorize Jacobian computation
    jacobian_fn = vmap(jacrev(model))

    return jacobian_fn(inputs)
```

### GPU Acceleration

```python
def analyze_on_gpu(
    model: nn.Module,
    input_shape: Tuple[int, ...],
    device: str = 'cuda'
) -> AnalysisReport:
    """
    Perform analysis on GPU for speed.

    GPU benefits:
    - Faster forward passes
    - Parallel Jacobian computation
    - Faster SVD (cuSOLVER)
    """
    model = model.to(device)

    # Use GPU-accelerated operations
    x = torch.randn(1, *input_shape, device=device)

    # ... analysis code ...

    return report
```

---

## Testing Strategy

### Unit Tests

```python
def test_s_transform_inversion():
    """Test S-transform inversion on known distributions."""
    # Test Marchenko-Pastur
    # Test Wigner semicircle
    # Test composition of simple transforms

def test_layer_jacobian():
    """Test layer Jacobian computation."""
    # Test on Linear layer with known weights
    # Test activation derivative statistics
    # Compare empirical vs analytical

def test_metrics():
    """Test metric computations."""
    # Test isometry score on identity
    # Test on random matrices
    # Test on known non-isometric cases
```

### Integration Tests

```python
def test_end_to_end():
    """Test full pipeline on simple network."""
    model = nn.Sequential(
        nn.Linear(10, 20),
        nn.Tanh(),
        nn.Linear(20, 5)
    )

    analyzer = SpectralAnalyzer(model, input_shape=(10,))
    report = analyzer.analyze()

    # Verify report structure
    assert 0 <= report.isometry_score <= 1
    assert report.condition_number > 0
```

### Validation Tests

```python
def test_free_prob_vs_empirical():
    """Compare free probability and empirical methods."""
    # Small network where both methods work
    model = small_network()

    # Both methods
    report_fp = analyzer.analyze(method='free_probability')
    report_emp = analyzer.analyze(method='empirical')

    # Should be close
    assert np.abs(report_fp.isometry_score - report_emp.isometry_score) < 0.1
```

---

## Common Pitfalls

1. **Assuming infinite width**: Real networks have finite width, theory is approximate

2. **Ignoring correlations**: Layers aren't truly freely independent

3. **Numerical precision**: S-transform inversion is sensitive to precision

4. **Activation statistics**: Need representative input distribution

5. **Batch effects**: BatchNorm changes Jacobian statistics during training

---

## References for Implementers

### Papers with Algorithms

1. **Bai & Silverstein (2010)**: "Spectral Analysis of Large Dimensional Random Matrices"
   - Chapter 4: Stieltjes transform inversion

2. **Couillet & Debbah (2011)**: "Random Matrix Methods for Wireless Communications"
   - Section 2.4: Numerical methods

3. **Pennington et al. (2017)**: "Resurrecting the sigmoid"
   - Appendix: Implementation details

### Code References

- MATLAB Random Matrix Toolbox: spectral density computation
- Julia FreeAlgebra.jl: Free probability operations
- R RMTstat package: Random matrix distributions

---

*This guide is a living document. Update as you implement and discover better methods.*
