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
    def __init__(self, existing_nuclei_df_path: str) -> None:
        self.existing_nuclei_df = pl.read_csv(existing_nuclei_df_path)
        return
    
    def process_event(self, event_p, event_r, event_type, cluster_labels):
        cluster_ids = np.unique(cluster_labels[cluster_labels != -1])

        nuclei_p = []
        nuclei_r = []
        nuclei_A = []
        nuclei_Z = []

        event_noise_p = event_p[cluster_labels == -1]
        event_noise_r = event_r[cluster_labels == -1]
        event_noise_type = event_type[cluster_labels == -1]

        for cluster_id in cluster_ids:
            (
                (
                    nucleus_p,
                    nucleus_r,
                    nucleus_A,
                    nucleus_Z,
                ),
                noise_p,
                noise_r,
                noise_type
            ) = self.decay_cluster(
                cluster_p=event_p[cluster_labels == cluster_id],
                cluster_r=event_r[cluster_labels == cluster_id],
                cluster_type=event_type[cluster_labels == cluster_id],
            )

            if nucleus_A > 0:
                nuclei_p.append(nucleus_p)
                nuclei_r.append(nucleus_r)
                nuclei_A.append(nucleus_A)
                nuclei_Z.append(nucleus_Z)

            event_noise_p = np.concatenate(
                [event_noise_p, noise_p]
            )
            event_noise_r = np.concatenate(
                [event_noise_r, noise_r]
            )
            event_noise_type = np.concatenate(
                [event_noise_type, noise_type]
            )

        return (
            (nuclei_p, nuclei_r, nuclei_A, nuclei_Z),
            (event_noise_p, event_noise_r, event_noise_type)
        )


    def decay_cluster(self, cluster_p, cluster_r, cluster_type):
        """
        :param cluster_p: np.array of each nucleon's momenta (|C|, 3)
        :param cluster_r: np.array of each nucleon's coordinate (|C|, 3)
        :param cluster_type: np.array of each nucleon's coordinate (|C|, 1)
        
        :returns: (nucleus_p, nucleus_r, nucleus_A, nucleus_Z), noise_p, noise_r, noise_type
        """
        center_r = np.mean(cluster_r, axis=0)
        cluster_A = len(cluster_type)
        cluster_Z = (cluster_type == 1).sum()

        try:
            closest_nucleus_A, closest_nucleus_Z = self.closest_nuclei(cluster_A, cluster_Z)
        except ValueError:
            return (
                np.zeros((0, 3)),
                np.zeros((0, 3)),
                0, 0,
            ), cluster_p, cluster_r, cluster_type

        n_nucleus_protons = closest_nucleus_Z
        n_nucleus_neutrons = closest_nucleus_A - closest_nucleus_Z

        dist_r = np.linalg.norm(cluster_r - center_r, axis=-1)

        proton_global_idx = np.where(cluster_type == 1)[0]
        neutron_global_idx = np.where(cluster_type == -1)[0]

        nucleus_proton_idx = proton_global_idx[np.argsort(dist_r[proton_global_idx])[:n_nucleus_protons]]
        nucleus_neutron_idx = neutron_global_idx[np.argsort(dist_r[neutron_global_idx])[:n_nucleus_neutrons]]

        nucleus_global_idx = np.concatenate([nucleus_proton_idx, nucleus_neutron_idx])

        nucleus_r = cluster_r[nucleus_global_idx].mean(axis=0)
        nucleus_p = cluster_p[nucleus_global_idx].sum(axis=0)

        noise_mask = np.ones(len(cluster_type), dtype=bool)
        noise_mask[nucleus_global_idx] = False

        noise_r = cluster_r[noise_mask]
        noise_p = cluster_p[noise_mask]
        noise_type = cluster_type[noise_mask]

        return (nucleus_p, nucleus_r, closest_nucleus_A, closest_nucleus_Z), noise_p, noise_r, noise_type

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

