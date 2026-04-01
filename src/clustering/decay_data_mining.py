"""
Package for data mining.
"""

import os
import torch
import numpy as np
import polars as pl
from lorentz_cluster import LorentzDBSCAN, ClusterDecay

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


