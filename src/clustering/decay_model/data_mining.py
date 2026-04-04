"""
Package for data mining.
"""

import os
import torch
import numpy as np
import polars as pl
from lorentz_cluster import LorentzDBSCAN

_DATA_DIR = os.path.join(
    os.path.dirname(__file__), "data"
)
DEFAULT_DATASET_PATH = os.path.join(_DATA_DIR, "cluster_decay_v2_dataset.parquet")

_NUCLEON_COLS = ["Px", "Py", "Pz", "E", "X", "Y", "Z", "type"]


class DatasetCreator:
    """
    Model receives 1 event, performs baseline work:
        - Preclusters nucleons into smaller clusters via their kinematic properties;
        - Performs cluster decay:
            - Choose top-K (if exist) stable nuclei that can be formed with given nucleons
            - Out of these top-K nuclei it ranks top-M (if exist) most stable nuclei. Metrics:
                - Weizsäcker energy improvement from the cluster state
                - Potential energy within cluster.

    For each found cluster C_i it returns a list of M (if exist) potential nuclei N_1, N_2, N_3.
    All are put into a dataset where "X" is the cluster's nucleon features and "Y" is a per-nucleon
    label array (0 = nucleus, 1 = noise) for one of the potential nuclei.
    If more than one potential nucleus is found, "X" is repeated with a different "Y" for each.
    """

    def __init__(
            self,
            existing_nuclei_df_path: str,
            clusterer,
            w_r: float = 1.0,
            w_p: float = 1.0,
            K: int = 10,
            M: int = 3,
    ) -> None:
        self.clustering = clusterer
        self.decay = ClusterDecay(
            existing_nuclei_df_path=existing_nuclei_df_path,
            w_r=w_r,
            w_p=w_p,
            K=K,
            M=M,
        )

    def cluster_events(
            self,
            nucleons,  # (N, 8): Px, Py, Pz, E, X, Y, Z, type
    ) -> list[tuple[np.ndarray, np.ndarray, int, int, int, int]]:
        """
        Process one event and return a list of dataset entries with full metadata.

        :param nucleons: (N, 8) array with layout (Px, Py, Pz, E, X, Y, Z, type)
        :return: list of (cluster_nucleons, labels, cluster_id, candidate_idx, nucleus_A, nucleus_Z)
                 where cluster_nucleons is (|C|, 8) and labels is (|C|,) with 0=nucleus / 1=noise.
        """
        cluster_labels = self.clustering.fit_predict(nucleons)
        nucleons = nucleons.cpu().numpy()

        entries = []
        cluster_ids, cluster_ids_count = np.unique(cluster_labels[cluster_labels != -1], return_counts=True)
        for cluster_id in cluster_ids[cluster_ids_count > 0]:
            mask = cluster_labels == cluster_id
            cluster_nucleons = nucleons[mask]  # (|C|, 8)

            cluster_p = cluster_nucleons[:, 0:3]
            cluster_E = cluster_nucleons[:, 3]
            cluster_r = cluster_nucleons[:, 4:7]
            cluster_type = cluster_nucleons[:, 7]

            candidates = self.decay.decay_cluster_top_m(
                cluster_p=cluster_p,
                cluster_r=cluster_r,
                cluster_E=cluster_E,
                cluster_type=cluster_type,
            )

            for candidate_idx, (labels, nucleus_A, nucleus_Z) in enumerate(candidates):
                entries.append((cluster_nucleons, labels, int(cluster_id), candidate_idx, nucleus_A, nucleus_Z))

        return entries


def save_dataset(
        entries_by_event: list[tuple[int, list[tuple[np.ndarray, np.ndarray, int, int, int, int]]]],
        output_path: str = DEFAULT_DATASET_PATH,
) -> None:
    """
    Persist mined dataset entries to a flat Parquet file.

    Schema (one row per nucleon):
        event_id      int32   — source event index
        cluster_id    int32   — DBSCAN cluster index within the event
        candidate_idx int32   — rank of the candidate nucleus (0 = best)
        nucleus_A     int32   — mass number of the candidate nucleus
        nucleus_Z     int32   — atomic number of the candidate nucleus
        Px … type     float32 — nucleon kinematics / type (from input layout)
        label         int8    — 0 = selected into nucleus, 1 = noise

    :param entries_by_event: list of (event_id, entries) where entries come from
                             DatasetCreator.cluster_events().
    :param output_path: destination .parquet file path.
    """
    rows: dict[str, list] = {
        "event_id": [],
        "cluster_id": [],
        "candidate_idx": [],
        "nucleus_A": [],
        "nucleus_Z": [],
        **{col: [] for col in _NUCLEON_COLS},
        "label": [],
    }

    for event_id, entries in entries_by_event:
        for cluster_nucleons, labels, cluster_id, candidate_idx, nucleus_A, nucleus_Z in entries:
            n = len(labels)
            rows["event_id"].extend([event_id] * n)
            rows["cluster_id"].extend([cluster_id] * n)
            rows["candidate_idx"].extend([candidate_idx] * n)
            rows["nucleus_A"].extend([nucleus_A] * n)
            rows["nucleus_Z"].extend([nucleus_Z] * n)
            for i, col in enumerate(_NUCLEON_COLS):
                rows[col].extend(cluster_nucleons[:, i].tolist())
            rows["label"].extend(labels.tolist())

    df = pl.DataFrame(rows).with_columns([
        pl.col("event_id").cast(pl.Int32),
        pl.col("cluster_id").cast(pl.Int32),
        pl.col("candidate_idx").cast(pl.Int32),
        pl.col("nucleus_A").cast(pl.Int32),
        pl.col("nucleus_Z").cast(pl.Int32),
        pl.col("label").cast(pl.Int8),
    ])
    df.write_parquet(output_path)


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


