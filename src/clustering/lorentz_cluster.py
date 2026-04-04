import sklearn.cluster as sk_cluster
import polars as pl
import numpy as np


class LorentzDBSCAN(sk_cluster.DBSCAN):
    """
    DBSCAN clustering using a Lorentz-boosted distance metric.

    Each nucleon is represented as (Px, Py, Pz, E, X, Y, Z, type).
    The distance between two nucleons is computed after boosting both to their
    pairwise center-of-mass frame, then taking a weighted 2-norm of the
    spatial and momentum separations.
    """

    def __init__(self, w_r: float = 1.0, w_p: float = 1.0, **kwargs) -> None:
        """
        Args:
            w_r: weight applied to the spatial distance after CM boost.
            w_p: weight applied to the momentum distance after CM boost.
            **kwargs: forwarded to sklearn.cluster.DBSCAN (eps, min_samples, …).
                      `metric` is set to this instance's _metric automatically.
        """
        self.w_r = w_r
        self.w_p = w_p
        super().__init__(metric=self._metric, **kwargs)

    def _metric(self, x: np.ndarray, y: np.ndarray) -> float:
        """
        Distance metric with Lorentz boost.

        Metric assumes layout: (Px, Py, Pz, E, X, Y, Z, type).
        Both nucleons are boosted to the CM frame of the pair; the distance is
            sqrt( (w_r * |Δr'|)² + (w_p * |Δp'|)² )
        """
        p_i = x[0:3]
        E_i = x[3]
        r_i = x[4:7]

        p_j = y[0:3]
        E_j = y[3]
        r_j = y[4:7]

        E_sum = max(E_i + E_j, 1e-8)

        # CM-frame velocity
        beta_vec = (p_i + p_j) / E_sum
        beta_sq = min(np.dot(beta_vec, beta_vec), 1.0 - 1e-8)
        beta = np.sqrt(beta_sq)
        beta_hat = beta_vec / max(beta, 1e-10)
        gamma = 1.0 / np.sqrt(1.0 - beta_sq)

        # Boost nucleon i momentum
        p_i_par = np.dot(p_i, beta_hat)
        p_i_prime = (p_i - p_i_par * beta_hat) + gamma * (p_i_par - beta * E_i) * beta_hat

        # Boost nucleon j momentum
        p_j_par = np.dot(p_j, beta_hat)
        p_j_prime = (p_j - p_j_par * beta_hat) + gamma * (p_j_par - beta * E_j) * beta_hat

        # Boost nucleon i coordinates
        r_i_par = np.dot(r_i, beta_hat)
        r_i_prime = (r_i - r_i_par * beta_hat) + gamma * r_i_par * beta_hat

        # Boost nucleon j coordinates
        r_j_par = np.dot(r_j, beta_hat)
        r_j_prime = (r_j - r_j_par * beta_hat) + gamma * r_j_par * beta_hat

        dr = np.linalg.norm(r_i_prime - r_j_prime)
        dp = np.linalg.norm(p_i_prime - p_j_prime)

        return float(np.sqrt((self.w_r * dr) ** 2 + (self.w_p * dp) ** 2))
