from collections.abc import Callable
from typing import Any
import numpy as np
from montecarlo.kinds import RandomInput


def propagate(
    rng: np.random.Generator,
    inputs: list[RandomInput],
    func: Callable[..., Any],
    n_samples: int = 10000,
) -> np.ndarray:
    """Propagate input uncertainties through a function using Monte Carlo sampling.

    For each Monte Carlo iteration, draws one sample from every input object
    via its `.sample(rng)` method and evaluates `func` on those values.

    Args:
        rng: NumPy random number generator used for reproducible sampling.
        inputs: List of `RandomInput` objects (e.g., `Normal`, `Uniform`,
            `Constant`, `Empirical`, `Model`).
        func: Callable representing the mathematical/physical model taking one
            argument per entry in `inputs` (in the same order).
        n_samples: Number of Monte Carlo iterations to run. Defaults to 10000.

    Returns:
        np.ndarray: Array of length `n_samples` containing the propagated outputs.
    """
    results = []

    for _ in range(n_samples):
        # Draw one sample from each input object regardless of its specific class
        sampled_values = [inp.sample(rng) for inp in inputs]
        # Unpack the sampled values into the user's function and store the output
        results.append(func(*sampled_values))

    return np.array(results)