import numpy as np

from numpy.random import MT19937
from numpy.random import RandomState, SeedSequence

class SplitNucleus:
    """
    # SplitNucleus
    Splits nucleus into separate nucleons.
    """
    SIGMA_0 = 0.090 # GeV / c

    def __init__(self, A: int, random_seed: int | None = None, adjust_to_motion: bool = False):
        """
        :param A: Total number of nucleons.
        :param random_seed: Random seed for generator.
        """
        self.A = A
        self.adjust_to_motion = adjust_to_motion
        if random_seed:
            self.rs = RandomState(MT19937(SeedSequence(random_seed)))
            self.random_seed = random_seed
        else:
            self.rs = np.random

    def split(self, K: int, p: np.ndarray):
        """
        # Split method
        ## Description
        Get vector of size Sigma of momentums of each nucleons after split.

        :param K: Fragment mass number.
        :param p: Fragment momentum vector.

        :returns: Vector of shape (K, 3) with momentum of each nucleon.
        """

        cov = np.eye(3) * self.SIGMA_0 ** 2 * K * (self.A - K) / (self.A - 1)  # \sigma^2
        if self.adjust_to_motion:
            cov = cov + np.diag(p ** 2 * (K / self.A) ** 2)  # \sigma^2 adjusted to motion
        mean = p

        n_fragments = self.A // K
        nucleons = self.rs.multivariate_normal(
            mean=mean,
            cov=cov,
            size=n_fragments,
        )
        assert nucleons.shape == (n_fragments, 3), "Wrong vector size"
        return nucleons
    
if __name__ == "__main__":
    splitter = SplitNucleus(484)
    momentums = splitter.split(
        48,
        np.array(
            [-0.489176, -0.532025, -28.123833]
        )
    )

    print(momentums)

