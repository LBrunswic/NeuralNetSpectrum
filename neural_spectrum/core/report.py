"""
Analysis report generation and formatting.

This module defines the AnalysisReport class which contains the results
of spectral analysis and provides methods for display and visualization.
"""

from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field
import numpy as np


@dataclass
class AnalysisReport:
    """
    Contains results of neural network spectral analysis.

    Attributes:
        method: Analysis method used ('free_probability' or 'empirical')
        spectral_density: Dictionary with singular value distribution info
        layer_stats: List of per-layer statistics
        metrics: Dictionary of computed metrics
        recommendations: List of recommendation strings
        model_summary: Model metadata

    Methods:
        __str__: Formatted text report
        plot: Generate visualization plots
        save: Save report to file
        to_dict: Convert to dictionary for serialization
    """

    method: str
    spectral_density: Dict[str, Any]
    layer_stats: List[Dict[str, Any]]
    metrics: Dict[str, float]
    recommendations: List[str]
    model_summary: Dict[str, Any]

    def __str__(self) -> str:
        """
        Generate formatted text report.

        Returns:
            Multi-line string with analysis results

        Format:
        === Spectral Analysis Report ===
        Architecture: [model info]
        Method: [analysis method]

        Jacobian Spectral Properties:
          • Singular Value Range: [min, max]
          • Condition Number: [value]

        Dynamical Isometry Score: [score] / 1.0 [quality indicator]
        Edge of Chaos Parameter: [value]

        Layer-wise Diagnostics:
          [per-layer summary]

        Recommendations:
          [actionable suggestions]
        """
        lines = []
        lines.append("=" * 60)
        lines.append("  Spectral Analysis Report")
        lines.append("=" * 60)
        lines.append("")

        # Model summary
        lines.append(f"Method: {self.method}")
        lines.append(f"Total Parameters: {self.model_summary.get('total_params', 'N/A'):,}")
        lines.append(f"Number of Layers: {self.model_summary.get('num_layers', 'N/A')}")
        lines.append(f"Input Shape: {self.model_summary.get('input_shape', 'N/A')}")
        lines.append("")

        # Spectral properties
        lines.append("Jacobian Spectral Properties:")
        sv_range = self.metrics.get('sv_range', (0, 1))
        lines.append(f"  • Singular Value Range: [{sv_range[0]:.4f}, {sv_range[1]:.4f}]")
        lines.append(f"  • Condition Number: {self.metrics.get('condition_number', 1.0):.2f}")
        lines.append("")

        # Key metrics
        iso_score = self.metrics.get('isometry_score', 0.0)
        iso_quality = self._quality_indicator(iso_score)
        lines.append(f"Dynamical Isometry Score: {iso_score:.3f} / 1.0 {iso_quality}")

        chaos_param = self.metrics.get('chaos_parameter', 1.0)
        lines.append(f"Edge of Chaos Parameter: {chaos_param:.3f}")
        lines.append("")

        # Layer-wise diagnostics
        if self.layer_stats:
            lines.append("Layer-wise Diagnostics:")
            for i, stats in enumerate(self.layer_stats):
                layer_type = stats.get('layer_type', 'unknown')
                # TODO: Format based on actual stats
                lines.append(f"  Layer {i} ({layer_type}): [placeholder]")
            lines.append("")

        # Recommendations
        if self.recommendations:
            lines.append("Recommendations:")
            for rec in self.recommendations:
                lines.append(f"  • {rec}")
            lines.append("")

        lines.append("=" * 60)

        return "\n".join(lines)

    def _quality_indicator(self, score: float) -> str:
        """
        Convert isometry score to quality indicator.

        Args:
            score: Isometry score in [0, 1]

        Returns:
            Quality indicator string with emoji

        Thresholds:
        - [0.0, 0.3): ✗ CRITICAL
        - [0.3, 0.5): ⚠ POOR
        - [0.5, 0.7): ○ FAIR
        - [0.7, 0.85): ✓ GOOD
        - [0.85, 1.0]: ✓✓ EXCELLENT
        """
        if score < 0.3:
            return "✗ CRITICAL"
        elif score < 0.5:
            return "⚠ POOR"
        elif score < 0.7:
            return "○ FAIR"
        elif score < 0.85:
            return "✓ GOOD"
        else:
            return "✓✓ EXCELLENT"

    def plot(self, save_path: Optional[str] = None) -> None:
        """
        Generate visualization plots of the analysis.

        Creates a multi-panel figure with:
        1. Spectral density plot (histogram of singular values)
        2. Layer-wise condition numbers
        3. Singular value ranges per layer
        4. Comparison to ideal isometry

        Args:
            save_path: Optional path to save figure. If None, displays interactively.

        TODO: Implement using visualization/ module
        """
        # Import here to avoid hard dependency
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not installed. Cannot generate plots.")
            print("Install with: pip install matplotlib")
            return

        # TODO: Implement visualization
        print("Visualization not yet implemented. Coming in Phase 1.")

    def save(self, filepath: str, format: str = 'json') -> None:
        """
        Save report to file.

        Args:
            filepath: Path to save file
            format: File format ('json', 'yaml', 'pickle')

        TODO: Implement serialization
        """
        if format == 'json':
            import json
            with open(filepath, 'w') as f:
                json.dump(self.to_dict(), f, indent=2)
        else:
            raise NotImplementedError(f"Format {format} not yet supported")

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert report to dictionary for serialization.

        Returns:
            Dictionary representation of the report

        Note: Converts numpy arrays to lists for JSON compatibility
        """
        return {
            'method': self.method,
            'spectral_density': self._serialize_spectral_density(),
            'layer_stats': self.layer_stats,
            'metrics': self.metrics,
            'recommendations': self.recommendations,
            'model_summary': self.model_summary
        }

    def _serialize_spectral_density(self) -> Dict[str, Any]:
        """
        Convert spectral density to JSON-serializable format.
        """
        result = {}
        for key, value in self.spectral_density.items():
            if isinstance(value, np.ndarray):
                result[key] = value.tolist()
            else:
                result[key] = value
        return result

    @property
    def isometry_score(self) -> float:
        """Convenience property for isometry score."""
        return self.metrics.get('isometry_score', 0.0)

    @property
    def chaos_parameter(self) -> float:
        """Convenience property for edge of chaos parameter."""
        return self.metrics.get('chaos_parameter', 1.0)

    @property
    def condition_number(self) -> float:
        """Convenience property for condition number."""
        return self.metrics.get('condition_number', 1.0)
