# Quick Start for Developers

**Goal**: Get from repository clone to making your first contribution in < 30 minutes.

---

## Prerequisites

- Python 3.8+
- Git
- 30 minutes of time

---

## Setup (5 minutes)

```bash
# 1. Clone repository
git clone https://github.com/yourusername/NeuralNetSpectrum.git
cd NeuralNetSpectrum

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install in development mode
pip install -e ".[dev]"

# 4. Verify installation
python -c "import neural_spectrum; print('Success!')"
```

---

## Project Structure (5 minutes)

Read these in order:

1. **README.md** (3 min) - What is this project?
2. **PROJECT_SUMMARY.md** (2 min) - What's implemented?

Key directories:
```
neural_spectrum/         # Main package code
├── core/               # Core analysis engine
├── free_probability/   # Free probability math
└── layers/            # Layer-specific analysis

docs/theory/            # Mathematical background
examples/               # Usage examples
tests/                  # Test suite
```

---

## Understanding the Code (10 minutes)

### Start here:

1. **Read**: `neural_spectrum/__init__.py`
   - See the main API

2. **Read**: `neural_spectrum/core/analyzer.py`
   - Main `SpectralAnalyzer` class
   - Look for `TODO` comments - these are implementation tasks

3. **Read**: `neural_spectrum/free_probability/engine.py`
   - Core mathematical engine
   - Heavy TODO comments with implementation guidance

### Key concepts:

- **S-transform**: Mathematical tool from free probability
- **Jacobian**: Derivative matrix of neural network
- **Dynamical isometry**: When Jacobian has all singular values ≈ 1

---

## Pick Your First Task (5 minutes)

Choose based on your background:

### For Math/Theory People

**Task**: Implement S-transform inversion
- **File**: `neural_spectrum/free_probability/engine.py`
- **Function**: `invert_s_transform()`
- **Guide**: `IMPLEMENTATION_GUIDE.md` section "S-Transform Inversion"
- **Difficulty**: Hard (core algorithm)
- **Impact**: Critical - enables everything else

**Why this matters**: This is THE bottleneck. Once this works, rest is easier.

### For PyTorch People

**Task**: Implement empirical Jacobian computation
- **File**: Create `neural_spectrum/core/jacobian.py`
- **What**: Use `torch.autograd.functional.jacobian()` to compute Jacobian
- **Guide**: `IMPLEMENTATION_GUIDE.md` section "Layer Jacobian Computation"
- **Difficulty**: Medium
- **Impact**: High - provides ground truth

**Why this matters**: We need this to validate the free probability method.

### For ML Engineering People

**Task**: Implement basic visualization
- **File**: Create `neural_spectrum/visualization/spectral_plots.py`
- **What**: Plot spectral density using matplotlib
- **Difficulty**: Easy
- **Impact**: Medium - makes results interpretable

**Why this matters**: People need to see the results visually.

### For Testing People

**Task**: Write validation tests
- **File**: `tests/test_free_probability/test_distributions.py`
- **What**: Test Marchenko-Pastur distribution
- **Guide**: `IMPLEMENTATION_GUIDE.md` section "Validation Test"
- **Difficulty**: Easy-Medium
- **Impact**: High - ensures correctness

**Why this matters**: Theory is complex, tests prevent bugs.

---

## Development Workflow (5 minutes)

### 1. Create branch

```bash
git checkout -b feature/your-feature-name
```

### 2. Make changes

```bash
# Edit files
code neural_spectrum/free_probability/engine.py
```

### 3. Test your changes

```bash
# Run relevant tests
pytest tests/test_free_probability/

# Check code style
black neural_spectrum/
isort neural_spectrum/

# Type checking
mypy neural_spectrum/
```

### 4. Commit

```bash
git add .
git commit -m "Implement S-transform inversion

- Numerical algorithm using Newton's method
- Validated on Marchenko-Pastur distribution
- Tests included

Fixes #1"
```

### 5. Push and create PR

```bash
git push origin feature/your-feature-name
# Then create Pull Request on GitHub
```

---

## Immediate Next Steps

### Week 1 Goals

**Goal**: Get empirical method working end-to-end

Tasks:
1. [ ] Implement `compute_full_jacobian_empirical()` in `core/jacobian.py`
2. [ ] Implement `compute_isometry_score()` in `metrics/isometry.py`
3. [ ] Write tests for both
4. [ ] Run on simple 3-layer MLP

**Success criteria**: Can compute isometry score for a simple MLP using empirical method.

### Week 2 Goals

**Goal**: Get free probability method working

Tasks:
1. [ ] Implement `invert_s_transform()` in `free_probability/engine.py`
2. [ ] Validate on Marchenko-Pastur
3. [ ] Compare free probability vs empirical on simple network
4. [ ] Document results

**Success criteria**: Free probability method matches empirical (within 10%) on simple networks.

---

## Getting Help

### Where to look first:

1. **Code comments**: Extensive TODO comments with guidance
2. **IMPLEMENTATION_GUIDE.md**: Detailed algorithms
3. **docs/theory/**: Mathematical background
4. **CONTRIBUTING.md**: Development guidelines

### Where to ask:

- **GitHub Issues**: For bugs or feature requests
- **GitHub Discussions**: For questions or design discussions
- **Code comments**: Leave comments in your PR for specific questions

---

## Tips for Success

### 1. Start Small
Don't try to implement everything. Pick ONE function and get it working.

### 2. Write Tests First
Test-driven development works great here. Write the test, then make it pass.

### 3. Validate Against Known Cases
- Marchenko-Pastur distribution
- Identity matrices
- Orthogonal matrices

These have known spectral properties - use them to validate.

### 4. Ask for Help Early
Complex math. If stuck for > 30 minutes, ask in Discussions.

### 5. Document As You Go
Future you (and others) will thank you.

---

## Example: Implementing Your First Function

Let's implement something simple to get started:

### Task: Implement `compute_condition_number()`

**File**: Create `neural_spectrum/metrics/condition.py`

```python
"""Condition number computation for Jacobian matrices."""

import numpy as np


def compute_condition_number(singular_values: np.ndarray) -> float:
    """
    Compute condition number of Jacobian.

    The condition number measures how well-conditioned the matrix is:
    κ = σ_max / σ_min

    Args:
        singular_values: Array of singular values (sorted or unsorted)

    Returns:
        Condition number κ ≥ 1

    Example:
        >>> sv = np.array([2.0, 1.5, 1.0, 0.5])
        >>> kappa = compute_condition_number(sv)
        >>> print(f"Condition number: {kappa:.2f}")
        Condition number: 4.00
    """
    # Remove near-zero singular values (numerical noise)
    sv = singular_values[singular_values > 1e-10]

    if len(sv) == 0:
        return float('inf')

    return float(sv.max() / sv.min())
```

**Test**: Create `tests/test_metrics/test_condition.py`

```python
"""Tests for condition number computation."""

import pytest
import numpy as np
from neural_spectrum.metrics.condition import compute_condition_number


class TestConditionNumber:
    """Test suite for condition number computation."""

    def test_identity_matrix(self):
        """Identity matrix should have condition number 1."""
        sv = np.ones(10)
        kappa = compute_condition_number(sv)
        assert abs(kappa - 1.0) < 1e-10

    def test_scaled_identity(self):
        """Scaled identity should have condition number 1."""
        sv = np.ones(10) * 5.0
        kappa = compute_condition_number(sv)
        assert abs(kappa - 1.0) < 1e-10

    def test_known_condition_number(self):
        """Test on known condition number."""
        sv = np.array([10.0, 5.0, 2.0, 1.0])
        kappa = compute_condition_number(sv)
        assert abs(kappa - 10.0) < 1e-10

    def test_empty_array(self):
        """Empty array should return inf."""
        sv = np.array([])
        kappa = compute_condition_number(sv)
        assert np.isinf(kappa)

    def test_near_zero_values(self):
        """Should ignore near-zero singular values."""
        sv = np.array([10.0, 5.0, 1e-12, 1e-15])
        kappa = compute_condition_number(sv)
        # Should be 10.0 / 5.0 = 2.0, ignoring tiny values
        assert abs(kappa - 2.0) < 1e-10
```

**Run tests**:
```bash
pytest tests/test_metrics/test_condition.py -v
```

**That's it!** You've implemented and tested a function. Repeat for more functions.

---

## Recommended Learning Path

### Day 1: Setup + Understanding
- Set up environment
- Read README, PROJECT_SUMMARY
- Understand project structure
- Read example code

### Day 2-3: Easy Task
- Pick visualization or simple metric
- Implement with tests
- Create PR

### Week 2: Medium Task
- Empirical Jacobian computation
- Or layer-specific analysis
- Build on Day 1-3 work

### Week 3+: Hard Task
- S-transform inversion
- Or new theory development
- Now you understand the codebase

---

## Common Issues

### Issue: "Import neural_spectrum not found"
**Solution**: Did you install with `pip install -e .`?

### Issue: "Tests failing"
**Solution**: Most tests don't exist yet! Write them as you go.

### Issue: "Don't understand the math"
**Solution**: Start with `docs/theory/00_overview.md`, it's written for accessibility.

### Issue: "Don't know where to start"
**Solution**: Implement the condition number example above. Guaranteed success.

---

## Success Checklist

After your first session, you should have:

- [ ] Repository cloned and setup working
- [ ] Read README and PROJECT_SUMMARY
- [ ] Understood basic project structure
- [ ] Picked a task from ROADMAP.md Phase 1
- [ ] Read relevant section of IMPLEMENTATION_GUIDE.md
- [ ] (Optional) Made first small contribution

---

## Remember

- **This is a research project**: Some things aren't figured out yet. That's okay!
- **Start small**: One function at a time
- **Ask questions**: Better to ask than struggle for hours
- **Have fun**: You're building something genuinely useful and novel!

---

## Next Documents to Read

After this quick start:

1. **IMPLEMENTATION_GUIDE.md** - Deep dive into algorithms
2. **docs/theory/01_dynamical_isometry.md** - Mathematical background
3. **CONTRIBUTING.md** - Full contribution guidelines

---

**Ready to start? Pick a task above and go! Good luck! 🚀**
