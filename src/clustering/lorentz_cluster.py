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


class ClusterDecay:
    def __init__(
        self,
        existing_nuclei_df_path: str,
        w_r: float = 1.0,
        w_p: float = 1.0,
        K: int = 10,
        M: int = 3,
    ) -> None:
        self.existing_nuclei_df = pl.read_csv(existing_nuclei_df_path)
        self.w_r = w_r
        self.w_p = w_p
        self.K = K
        self.M = M

    def _combined_distances(
        self,
        cluster_p: np.ndarray,  # (N, 3)
        cluster_r: np.ndarray,  # (N, 3)
    ) -> np.ndarray:
        """Euclidean distance of each nucleon from the cluster centroid in weighted (r, p) space."""
        center_r = cluster_r.mean(axis=0)
        center_p = cluster_p.mean(axis=0)
        dr = np.linalg.norm(cluster_r - center_r, axis=-1)
        dp = np.linalg.norm(cluster_p - center_p, axis=-1)
        return np.sqrt((self.w_r * dr) ** 2 + (self.w_p * dp) ** 2)

    def _select_nucleons(
        self,
        cluster_p: np.ndarray,
        cluster_r: np.ndarray,
        cluster_type: np.ndarray,
        target_Z: int,
        target_N: int,
    ) -> np.ndarray:
        """
        Select target_Z protons and target_N neutrons closest to the cluster centroid
        using the combined spatial+momentum distance metric.
        Returns global indices of selected nucleons within the cluster arrays.
        """
        dist = self._combined_distances(cluster_p, cluster_r)

        proton_idx = np.where(cluster_type == 1)[0]
        neutron_idx = np.where(cluster_type == -1)[0]

        selected_protons = proton_idx[np.argsort(dist[proton_idx])[:target_Z]]
        selected_neutrons = neutron_idx[np.argsort(dist[neutron_idx])[:target_N]]

        return np.concatenate([selected_protons, selected_neutrons])

    def top_k_nuclei(self, A: int, Z: int) -> list[tuple[int, int]]:
        """
        Return up to K candidate nuclei (A', Z') reachable from cluster (A, Z),
        sorted by Weizsäcker binding energy descending.
        """
        from physics import weizsacker_formula

        N = A - Z
        candidates = self.existing_nuclei_df.filter(
            (pl.col("A") <= A) & (pl.col("Z") <= Z) & ((pl.col("A") - pl.col("Z")) <= N)
        )
        if candidates.is_empty():
            return []

        rows = candidates.to_dicts()
        rows.sort(key=lambda r: weizsacker_formula(r["A"], r["Z"]), reverse=True)
        return [(r["A"], r["Z"]) for r in rows[: self.K]]

    def decay_cluster_top_m(
        self,
        cluster_p: np.ndarray,    # (N, 3)
        cluster_r: np.ndarray,    # (N, 3)
        cluster_E: np.ndarray,    # (N,)
        cluster_type: np.ndarray, # (N,)
    ) -> list[tuple[np.ndarray, int, int]]:
        """
        Return up to M labellings of the cluster's nucleons, each corresponding to
        one candidate nucleus ranked by combined stability score.

        Ranking uses per-nucleon Weizsäcker binding energy and QMD potential energy:
        the higher Weizsäcker binding and the lower (more negative) potential, the
        better the candidate.

        :return: list of (labels, nucleus_A, nucleus_Z) sorted best-first, where
                 labels is a (N,) int array with 0 = nucleus nucleon, 1 = noise.
        """
        from physics import weizsacker_formula, binding_energy

        cluster_A = len(cluster_type)
        cluster_Z = int((cluster_type == 1).sum())

        candidates = self.top_k_nuclei(cluster_A, cluster_Z)
        if not candidates:
            return []

        scored = []
        for cand_A, cand_Z in candidates:
            cand_N = cand_A - cand_Z
            nucleus_idx = self._select_nucleons(
                cluster_p, cluster_r, cluster_type, cand_Z, cand_N
            )

            weiz_per_nucleon = weizsacker_formula(cand_A, cand_Z) / cand_A
            pot_per_nucleon = binding_energy(
                cluster_p[nucleus_idx],
                cluster_r[nucleus_idx],
                cluster_E[nucleus_idx],
                cluster_type[nucleus_idx],
            ) / cand_A

            # Higher score = more stable candidate
            score = weiz_per_nucleon - pot_per_nucleon

            labels = np.ones(cluster_A, dtype=np.int64)
            labels[nucleus_idx] = 0

            scored.append((score, labels, cand_A, cand_Z))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [(labels, A, Z) for _, labels, A, Z in scored[: self.M]]

    def closest_nuclei(self, A, Z) -> tuple[int, int]:
        """
        Find the largest existing nucleus obtainable by removing nucleons from (A, Z).
        """
        N = A - Z
        candidates = self.existing_nuclei_df.filter(
            (pl.col("A") <= A) & (pl.col("Z") <= Z) & ((pl.col("A") - pl.col("Z")) <= N)
        )
        if candidates.is_empty():
            raise ValueError(f"No existing nucleus reachable from A={A}, Z={Z}")

        best = candidates.sort(["A", "Z"], descending=True).row(0, named=True)
        return best["A"], best["Z"]

