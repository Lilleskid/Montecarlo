import numpy as np
from montecarlo.kinds import RandomInput


class Normal(RandomInput):
    """Represents a Normal (Gaussian) distribution."""

    def __init__(self, mean: float, std: float) -> None:
        """Initialize a Normal distribution input.

        Args:
            mean: Mean (center) of the distribution.
            std: Standard deviation (spread) of the distribution.
        """
        self.mean = mean
        self.std = std

    def sample(self, rng: np.random.Generator) -> float:
        """Draw a single sample from N(mean, std).

        Args:
            rng: NumPy random number generator used for sampling.

        Returns:
            A single float drawn from the normal distribution.
        """
        return rng.normal(self.mean, self.std)


class Uniform(RandomInput):
    """Represents a Uniform distribution on [low, high)."""

    def __init__(self, low: float, high: float) -> None:
        """Initialize a Uniform distribution input.

        Args:
            low: Lower bound of the interval (inclusive).
            high: Upper bound of the interval (exclusive).
        """
        self.low = low
        self.high = high

    def sample(self, rng: np.random.Generator) -> float:
        """Draw a single sample from U(low, high).

        Args:
            rng: NumPy random number generator used for sampling.

        Returns:
            A single float drawn from the uniform distribution.
        """
        return rng.uniform(self.low, self.high)


class Poisson(RandomInput):
    """Represents a Poisson distribution with rate parameter lambda."""

    def __init__(self, lam: float) -> None:
        """Initialize a Poisson distribution input.

        Args:
            lam: Expected number of events (rate parameter lambda).
        """
        self.lam = lam

    def sample(self, rng: np.random.Generator) -> int:
        """Draw a single count from Poisson(lam).

        Args:
            rng: NumPy random number generator used for sampling.

        Returns:
            A single non-negative integer drawn from the Poisson distribution.
        """
        return rng.poisson(self.lam)