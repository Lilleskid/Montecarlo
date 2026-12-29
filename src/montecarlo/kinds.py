from collections.abc import Callable, Sequence
from typing import Any
import numpy as np


class RandomInput:
    """Base blueprint class for representing random input variables.

    Any valid input passed to `propagate` should inherit from this class
    and implement a `.sample(rng)` method.
    """

    def sample(self, rng: np.random.Generator) -> Any:
        """Draw a single random value using the provided random number generator.

        Args:
            rng: NumPy random number generator used for reproducible sampling.

        Returns:
            A single sampled value (type depends on the subclass).
        """
        raise NotImplementedError("Subclasses must implement the sample() method.")


class Constant(RandomInput):
    """Represents a fixed (deterministic) input value that never varies."""

    def __init__(self, value: Any) -> None:
        """Initialize a constant input.

        Args:
            value: The fixed value to return on every sample call.
        """
        self.value = value

    def sample(self, rng: np.random.Generator) -> Any:
        """Return the stored constant value.

        Args:
            rng: NumPy random number generator (unused for constants).

        Returns:
            The fixed value stored in `self.value`.
        """
        return self.value


class Empirical(RandomInput):
    """Draws values randomly (with replacement) from observed data."""

    def __init__(self, data: Sequence[Any] | np.ndarray) -> None:
        """Initialize an empirical input from a collection of observations.

        Args:
            data: Sequence or array of observed values to resample from.
        """
        self.data = np.asarray(data)

    def sample(self, rng: np.random.Generator) -> Any:
        """Pick one random observation from `self.data` with replacement.

        Args:
            rng: NumPy random number generator used for sampling.

        Returns:
            A single randomly chosen element from the stored observations.
        """
        return rng.choice(self.data)


class Model(RandomInput):
    """Wraps any custom callable function as a valid random input."""

    def __init__(self, model: Callable[[np.random.Generator], Any]) -> None:
        """Initialize a model-based random input.

        Args:
            model: A function that accepts a NumPy `Generator` (`rng`) and
                returns a single sampled value.
        """
        self.model = model

    def sample(self, rng: np.random.Generator) -> Any:
        """Evaluate the wrapped model function to produce a random value.

        Args:
            rng: NumPy random number generator passed to `self.model`.

        Returns:
            The value returned by calling `self.model(rng)`.
        """
        return self.model(rng)