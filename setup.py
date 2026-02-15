"""Setup script for NeuralNetSpectrum."""

from setuptools import setup, find_packages
import os

# Read version from version.py
version = {}
with open("neural_spectrum/version.py") as fp:
    exec(fp.read(), version)

# Read long description from README
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Core dependencies
install_requires = [
    "torch>=2.0.0",
    "numpy>=1.20.0",
    "scipy>=1.7.0",
]

# Optional dependencies
extras_require = {
    "viz": [
        "matplotlib>=3.3.0",
        "seaborn>=0.11.0",
    ],
    "dev": [
        "pytest>=7.0.0",
        "pytest-cov>=3.0.0",
        "black>=22.0.0",
        "isort>=5.10.0",
        "flake8>=4.0.0",
        "mypy>=0.950",
    ],
    "docs": [
        "sphinx>=4.0.0",
        "sphinx-rtd-theme>=1.0.0",
        "nbsphinx>=0.8.0",
        "jupyter>=1.0.0",
    ],
}

# All extras
extras_require["all"] = sum(extras_require.values(), [])

setup(
    name="neural-spectrum",
    version=version["__version__"],
    author="Your Name",
    author_email="your.email@example.com",
    description="Spectral analysis of neural networks via free probability theory",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/NeuralNetSpectrum",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Mathematics",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=install_requires,
    extras_require=extras_require,
    include_package_data=True,
    zip_safe=False,
)
