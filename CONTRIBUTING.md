## Contributing to NeuralNetSpectrum

Thank you for your interest in contributing to NeuralNetSpectrum! This document provides guidelines and instructions for contributing.

---

## Table of Contents

1. [Getting Started](#getting-started)
2. [Development Setup](#development-setup)
3. [Code Organization](#code-organization)
4. [Contribution Workflow](#contribution-workflow)
5. [Coding Standards](#coding-standards)
6. [Testing](#testing)
7. [Documentation](#documentation)
8. [Areas for Contribution](#areas-for-contribution)

---

## Getting Started

### Prerequisites

- Python 3.8 or higher
- PyTorch 2.0 or higher
- Git
- Basic understanding of neural networks
- (Optional) Background in random matrix theory or free probability

### Types of Contributions

We welcome:
- **Bug fixes**: Fix issues in existing code
- **New features**: Implement items from [ROADMAP.md](ROADMAP.md)
- **Documentation**: Improve or expand documentation
- **Examples**: Add tutorial notebooks or example scripts
- **Tests**: Add or improve test coverage
- **Theory**: Expand theoretical documentation

---

## Development Setup

### 1. Fork and Clone

```bash
# Fork the repository on GitHub first, then:
git clone https://github.com/YOUR_USERNAME/NeuralNetSpectrum.git
cd NeuralNetSpectrum
```

### 2. Create Virtual Environment

```bash
# Using venv
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Or using conda
conda create -n neuralspectrum python=3.10
conda activate neuralspectrum
```

### 3. Install Development Dependencies

```bash
pip install -e ".[all]"  # Editable install with all extras
# Or just development dependencies:
pip install -r requirements-dev.txt
```

### 4. Verify Installation

```bash
python -c "import neural_spectrum; print(neural_spectrum.__version__)"
pytest tests/  # Run test suite
```

---

## Code Organization

### Directory Structure

```
neural_spectrum/
├── core/              # Core analysis engine
│   ├── analyzer.py    # Main SpectralAnalyzer class
│   ├── graph_extractor.py  # Model graph extraction
│   └── report.py      # Analysis report generation
│
├── free_probability/  # Free probability computations
│   ├── engine.py      # Main computation engine
│   ├── transforms.py  # S-transform, R-transform
│   └── distributions.py  # Standard distributions
│
├── layers/            # Layer-specific analysis
│   ├── linear.py      # Fully connected layers
│   ├── conv.py        # Convolutional layers
│   └── activation.py  # Activation functions
│
├── metrics/           # Spectral metrics
│   ├── isometry.py    # Dynamical isometry score
│   └── chaos.py       # Edge of chaos metrics
│
└── utils/             # Utility functions
```

### Module Responsibilities

- **core/**: High-level API and orchestration
- **free_probability/**: Mathematical implementation of free probability
- **layers/**: Layer-specific Jacobian computation
- **metrics/**: Spectral metric calculations
- **utils/**: Helper functions (numerical methods, caching, etc.)

---

## Contribution Workflow

### 1. Create a Feature Branch

```bash
git checkout -b feature/your-feature-name
# Or for bug fixes:
git checkout -b fix/issue-description
```

### 2. Make Your Changes

- Write clear, documented code
- Follow coding standards (see below)
- Add tests for new functionality
- Update documentation as needed

### 3. Test Your Changes

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_core/test_analyzer.py

# Run with coverage
pytest --cov=neural_spectrum tests/

# Type checking
mypy neural_spectrum/

# Code formatting
black neural_spectrum/
isort neural_spectrum/

# Linting
flake8 neural_spectrum/
```

### 4. Commit Your Changes

```bash
git add .
git commit -m "Brief description of changes"
```

**Commit Message Guidelines**:
- Use present tense ("Add feature" not "Added feature")
- First line: brief summary (50 chars or less)
- Blank line, then detailed description if needed
- Reference issues: "Fixes #123" or "Relates to #456"

Examples:
```
Add S-transform for orthogonal initialization

Implements the S-transform computation for orthogonally initialized
weight matrices, which always returns 1 (identity transform).

Relates to #15
```

### 5. Push and Create Pull Request

```bash
git push origin feature/your-feature-name
```

Then create a Pull Request on GitHub with:
- Clear title describing the change
- Description of what was changed and why
- Reference to related issues
- Screenshots/plots if relevant

---

## Coding Standards

### Python Style

We follow [PEP 8](https://pep8.org/) with some modifications:

- **Line length**: 88 characters (Black default)
- **Imports**: Organized with `isort`
- **Type hints**: Use for function signatures
- **Docstrings**: Google style

### Code Formatting

We use automated formatters:

```bash
# Auto-format code
black neural_spectrum/
isort neural_spectrum/

# Check without modifying
black --check neural_spectrum/
```

### Docstring Style

Use Google-style docstrings:

```python
def compute_spectrum(matrix: np.ndarray, method: str = 'svd') -> np.ndarray:
    """
    Compute spectral density of a matrix.

    Args:
        matrix: Input matrix to analyze
        method: Method for computation ('svd', 'eigenvalue')

    Returns:
        Array of singular values or eigenvalues

    Raises:
        ValueError: If matrix is not 2-dimensional

    Example:
        >>> matrix = np.random.randn(100, 100)
        >>> spectrum = compute_spectrum(matrix)
        >>> print(spectrum.shape)
        (100,)

    Notes:
        For large matrices (n > 1000), consider using iterative methods.
    """
    if matrix.ndim != 2:
        raise ValueError("Matrix must be 2-dimensional")

    if method == 'svd':
        return np.linalg.svd(matrix, compute_uv=False)
    elif method == 'eigenvalue':
        return np.linalg.eigvalsh(matrix @ matrix.T)
    else:
        raise ValueError(f"Unknown method: {method}")
```

### Type Hints

Use type hints for better code clarity:

```python
from typing import Tuple, Optional, Union, List
import torch

def analyze_layer(
    layer: torch.nn.Module,
    input_shape: Tuple[int, ...],
    device: Optional[torch.device] = None
) -> Dict[str, float]:
    """Analyze spectral properties of a layer."""
    ...
```

---

## Testing

### Test Organization

```
tests/
├── test_core/
│   ├── test_analyzer.py
│   └── test_graph_extractor.py
├── test_free_probability/
│   ├── test_transforms.py
│   └── test_distributions.py
└── test_integration/
    └── test_end_to_end.py
```

### Writing Tests

Use `pytest` conventions:

```python
import pytest
import torch
import torch.nn as nn
from neural_spectrum import SpectralAnalyzer


class TestSpectralAnalyzer:
    """Test suite for SpectralAnalyzer class."""

    def test_simple_mlp(self):
        """Test analysis of a simple MLP."""
        model = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 5)
        )

        analyzer = SpectralAnalyzer(model, input_shape=(10,))
        report = analyzer.analyze(method='free_probability')

        assert report is not None
        assert 0 <= report.isometry_score <= 1
        assert report.metrics['condition_number'] > 0

    def test_invalid_input(self):
        """Test that invalid inputs raise appropriate errors."""
        model = nn.Linear(10, 5)

        with pytest.raises(ValueError):
            analyzer = SpectralAnalyzer(model, input_shape=(-1,))

    @pytest.mark.parametrize("activation", ['relu', 'tanh', 'sigmoid'])
    def test_different_activations(self, activation):
        """Test analysis with different activation functions."""
        # Test implementation...
        pass
```

### Running Tests

```bash
# All tests
pytest

# Specific test file
pytest tests/test_core/test_analyzer.py

# Specific test function
pytest tests/test_core/test_analyzer.py::TestSpectralAnalyzer::test_simple_mlp

# With coverage
pytest --cov=neural_spectrum --cov-report=html tests/

# Verbose output
pytest -v tests/

# Fast parallel execution
pytest -n auto tests/
```

---

## Documentation

### Code Documentation

- **Modules**: Docstring at top explaining purpose
- **Classes**: Docstring with attributes and example usage
- **Functions**: Google-style docstring with Args, Returns, Raises
- **Inline comments**: For complex logic, explain *why* not *what*

### Theory Documentation

Located in `docs/theory/`, using Markdown with LaTeX math:

```markdown
## Free Probability Theory

The **S-transform** of a random matrix $X$ is defined as:

$$S_X(z) = \frac{1 + z}{z \cdot M_X(\frac{1+z}{z})}$$

where $M_X(z)$ is the Stieltjes transform.
```

### Tutorial Notebooks

Located in `docs/tutorials/`, using Jupyter notebooks:

- Clear cell-by-cell explanations
- Visualizations using matplotlib
- Runnable examples
- Include outputs in committed notebooks

### Building Documentation

```bash
cd docs
make html
# Open _build/html/index.html in browser
```

---

## Areas for Contribution

### High Priority (Phase 1 - MVP)

1. **Free Probability Numerical Inversion**
   - File: `neural_spectrum/free_probability/engine.py`
   - Implement `invert_s_transform()` method
   - References: Bai & Silverstein (2010)

2. **Layer Jacobian Statistics**
   - Files: `neural_spectrum/layers/*.py`
   - Implement per-layer Jacobian computation
   - Start with Linear and basic activations

3. **Dynamical Isometry Metric**
   - File: `neural_spectrum/metrics/isometry.py`
   - Implement isometry score calculation
   - Validate against known cases

4. **Basic Visualization**
   - File: `neural_spectrum/visualization/spectral_plots.py`
   - Spectral density plots
   - Layer-wise diagnostics

### Medium Priority (Phase 2)

5. **Convolutional Layer Support**
   - File: `neural_spectrum/layers/conv.py`
   - Delta-orthogonal initialization theory
   - Circulant matrix methods

6. **Normalization Layers**
   - File: `neural_spectrum/layers/normalization.py`
   - BatchNorm and LayerNorm Jacobians
   - Interaction with other layers

7. **Enhanced Metrics**
   - Files: `neural_spectrum/metrics/*.py`
   - Edge of chaos parameter
   - NTK computation
   - Trainability predictions

### Research Contributions

8. **Transformer Support**
   - Attention mechanism spectral analysis
   - New theoretical developments may be needed

9. **Novel Metrics**
   - New spectral metrics for architecture quality
   - Connections to generalization

10. **Theoretical Extensions**
    - Expand theory documentation
    - Prove new results about specific architectures

---

## Code Review Process

### What Reviewers Look For

- **Correctness**: Does the code work as intended?
- **Tests**: Are there adequate tests with good coverage?
- **Documentation**: Is the code well-documented?
- **Style**: Does it follow coding standards?
- **Performance**: Are there obvious inefficiencies?
- **Theory**: Is the mathematical implementation correct?

### Responding to Reviews

- Be receptive to feedback
- Ask for clarification if needed
- Make requested changes promptly
- Explain your reasoning if you disagree

---

## Getting Help

- **Questions**: Open a [Discussion](https://github.com/yourusername/NeuralNetSpectrum/discussions)
- **Bugs**: Open an [Issue](https://github.com/yourusername/NeuralNetSpectrum/issues)
- **Theory**: See `docs/theory/` or ask in Discussions
- **Implementation**: Check existing code and docstrings

---

## Recognition

Contributors will be:
- Listed in `CONTRIBUTORS.md`
- Acknowledged in papers using the library
- Credited in release notes

Significant contributions may lead to co-authorship on academic papers.

---

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

---

Thank you for contributing to NeuralNetSpectrum! 🎉
