"""
Simple example: Analyzing a basic multi-layer perceptron.

This example demonstrates the basic usage of NeuralNetSpectrum on a simple
fully-connected network.
"""

import torch
import torch.nn as nn
from neural_spectrum import SpectralAnalyzer


def main():
    """Run basic spectral analysis on a simple MLP."""

    print("=" * 60)
    print("NeuralNetSpectrum Example: Simple MLP")
    print("=" * 60)
    print()

    # Define a simple MLP
    print("Creating model...")
    model = nn.Sequential(
        nn.Linear(784, 512),
        nn.Tanh(),
        nn.Linear(512, 256),
        nn.Tanh(),
        nn.Linear(256, 10)
    )

    print(f"Model has {sum(p.numel() for p in model.parameters()):,} parameters")
    print()

    # Create analyzer
    print("Initializing spectral analyzer...")
    analyzer = SpectralAnalyzer(model, input_shape=(784,))
    print()

    # Perform analysis
    print("Analyzing network (this may take a few seconds)...")
    report = analyzer.analyze(method='free_probability', verbose=True)
    print()

    # Print results
    print(report)
    print()

    # Access specific metrics
    print("Key Metrics:")
    print(f"  Isometry Score: {report.isometry_score:.3f}")
    print(f"  Condition Number: {report.condition_number:.2f}")
    print(f"  Chaos Parameter: {report.chaos_parameter:.3f}")
    print()

    # Interpretation
    print("Interpretation:")
    if report.isometry_score > 0.7:
        print("  ✓ Good gradient flow expected - network should train well")
    elif report.isometry_score > 0.4:
        print("  ⚠ Moderate gradient flow - may face some training issues")
    else:
        print("  ✗ Poor gradient flow - likely to encounter gradient problems")

    print()
    print("For more detailed analysis, use report.plot() to visualize spectra")
    print()


if __name__ == "__main__":
    main()
