"""Sample customer demand, one vectorised draw per distribution."""

import numpy as np
import pandas as pd
from numpy.random import Generator
from scipy import stats


class UnknownDistributionError(ValueError):
    """A scenario names something that is not a continuous scipy distribution."""


# A distribution, the positions of the points that use it, and their location and scale.
Distribution = tuple[stats.rv_continuous, np.ndarray, np.ndarray, np.ndarray]


def get_distributions(data: pd.DataFrame) -> list[Distribution]:
    """
    Group the points by distribution name (columns ``dem_dist``, ``dem_loc`` and
    ``dem_scale``). A point without a name is in no group: it has no customers.
    """
    positions = pd.Series(np.arange(len(data)), index=data.index)
    distributions = []
    for name, group in data.groupby("dem_dist"):
        dist = getattr(stats, str(name), None)
        if not isinstance(dist, stats.rv_continuous):
            raise UnknownDistributionError(f"{name!r} is not a continuous scipy distribution")
        distributions.append(
            (
                dist,
                positions.loc[group.index].to_numpy(),
                group["dem_loc"].to_numpy(dtype=float),
                group["dem_scale"].to_numpy(dtype=float),
            )
        )
    return distributions


def sample_demand(rng: Generator, distributions: list[Distribution], num_points: int) -> np.ndarray:
    """Draw one period's demand for every point. Demand is never negative."""
    demand = np.zeros(num_points)
    for dist, positions, loc, scale in distributions:
        demand[positions] = dist.rvs(loc=loc, scale=scale, size=positions.size, random_state=rng)
    return np.maximum(demand, 0.0)
