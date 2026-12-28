# Montecarlo — Ease-of-use Uncertainty Propagation

A lightweight, class-based Python package for Monte Carlo uncertainty propagation built for the DatF Mandatory Project (Part 3).

## Why this exists
Traditional error propagation formulas break down for nonlinear functions, discrete distributions, or complex simulations. Earlier versions of this package also required editing the core propagation code whenever a new probability distribution was needed, and could only be imported from the same local folder.

This package solves both problems:
- **Installable anywhere:** Structured with a `src/` layout and `pyproject.toml`, so it can be installed into any conda environment and imported from any project.
- **Flexible and extensible:** Uses a class-based design where every random input provides a `.sample(rng)` method. This lets users combine constants, empirical datasets, standard distributions, and completely custom models without ever touching the core `propagate()` function.

## Installation
Clone the repository, activate your conda environment, and install the package in editable mode:

```bash
git clone https://github.com/Lilleskid/Montecarlo.git
cd Montecarlo
conda activate datf
pip install -e .
```

## Main API

### `RandomInput` (`montecarlo.kinds`)
The base blueprint class for all random inputs. Any object that inherits from `RandomInput` and implements a `.sample(rng)` method can be passed to `propagate()`.

### Basic Input Kinds (`montecarlo.kinds`)
- `Constant(value)`: Always returns the fixed value `value`.
- `Empirical(data)`: Resamples randomly (with replacement) from a sequence or array of observed values.
- `Model(model)`: Wraps any custom callable `model(rng)` that takes a NumPy `Generator` and returns a single sampled value.

### Standard Distributions (`montecarlo.standards`)
Convenience classes built on top of `RandomInput`:
- `Normal(mean, std)`: Draws from a normal distribution $\mathcal{N}(\mu, \sigma)$.
- `Uniform(low, high)`: Draws from a uniform distribution $\mathcal{U}(\text{low}, \text{high})$.
- `Poisson(lam)`: Draws integer counts from a Poisson distribution $\text{Pois}(\lambda)$.

### Core Propagation Function (`montecarlo.propagation`)
- `propagate(rng, inputs, func, n_samples=10000) -> np.ndarray`: Runs `n_samples` Monte Carlo iterations. In each iteration, it calls `.sample(rng)` on every object in `inputs`, passes the sampled values into `func`, and returns a NumPy array containing all propagated outputs.

## Minimal Example
```python
import numpy as np
from montecarlo import propagate, Normal, Constant, Model

rng = np.random.default_rng(42)

# Define the physical model (e.g., projectile range)
def cannon_range(v: float, theta_deg: float, g: float) -> float:
    theta_rad = np.deg2rad(theta_deg)
    return (v**2 * np.sin(2 * theta_rad)) / g

# Specify inputs using classes
inputs = [
    Normal(mean=10.0, std=0.5),                  # Launch speed [m/s]
    Model(lambda r: r.uniform(30.0, 45.0)),      # Custom angle distribution [deg]
    Constant(9.82),                              # Gravitational acceleration [m/s^2]
]

# Run Monte Carlo propagation
ranges = propagate(rng, inputs, cannon_range, n_samples=10000)
print(f"Estimated range: {ranges.mean():.2f} ± {ranges.std():.2f} m")