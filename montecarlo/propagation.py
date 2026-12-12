from collections.abc import Callable
import numpy as np

def propagate(rng: np.random.Generator, inputs: list[tuple], func: Callable, n_samples: int = 10000) -> np.ndarray:
    """Propagate uncertainties through a function using Monte Carlo sampling."""
    #Creating a emty array for the inputs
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