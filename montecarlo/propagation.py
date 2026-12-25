from collections.abc import Callable
import numpy as np

def propagate(rng: np.random.Generator, inputs: list[tuple], func: Callable, n_samples: int = 10000) -> np.ndarray:
    """Propagate input uncertainties through a function using Monte Carlo sampling.

    Generates `n_samples` random draws for each input specification, unpacks the
    resulting arrays, and evaluates `func` element-wise across all samples.

    Args:
        rng: NumPy random number generator used for reproducible sampling.
        inputs: List of input specification tuples. Each tuple's first element
            specifies the input type:
            - `("constant", value)`: Fixed numeric value repeated `n_samples` times.
            - `("normal", mean, std)`: Normal distribution with mean and standard deviation.
            - `("poisson", lam)`: Poisson distribution with rate parameter `lam`.
            - `("empirical", data)`: Bootstrap resampling (with replacement) from `data`.
            - `("uniform", low, high)`: Uniform distribution on `[low, high)`.
        func: Callable representing the mathematical/physical model taking one
            argument per entry in `inputs` (in the same order).
        n_samples: Number of Monte Carlo samples to generate. Defaults to 10000.

    Returns:
        np.ndarray: Array of length `n_samples` containing the propagated output values."""
    
    sampled_input = []

    #For each input in the list, it will geneate a random number
    for item in inputs:
        #For the constant
        if item[0] == "constant":
            values = np.full(n_samples, item[1])
            sampled_input.append(values)

        #For the normal-distrubution    
        elif item[0] == "normal":
            values = rng.normal(loc=item[1], scale=item[2], size=n_samples)
            sampled_input.append(values)

        #The poisson-distrubution
        elif item[0] == "poisson":
            values = rng.poisson(lam=item[1], size=n_samples)
            sampled_input.append(values)

        #The empirical
        elif item[0] == "empirical":
            values = rng.choice(item[1], size=n_samples, replace=True)
            sampled_input.append(values)

        #The uniform-distrubution
        elif item[0] == "uniform":
            values = rng.uniform(low=item[1], high=item[2], size=n_samples)
            sampled_input.append(values)

    #Calculation the samples
    return func(*sampled_input)