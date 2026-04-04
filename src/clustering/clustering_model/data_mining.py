import os

from lorentz_cluster import LorentzDBSCAN
import numpy as np
import polars as pl

_DATA_DIR = os.path.join(
    os.path.dirname(__file__), "data"
)
DEFAULT_DATASET_PATH = os.path.join(_DATA_DIR, "cluster_dataset.parquet")

_NUCLEON_COLS = ["Px", "Py", "Pz", "E", "X", "Y", "Z", "type"]

class DatasetCreator:
    def __init__(
            self,
            w_r: float = 1.0,
            w_p: float = 1.0,
            eps: float = 1.0,
            min_samples: int = 2,
    ) -> None:
        self.clustering = LorentzDBSCAN(w_r, w_p, eps=eps, min_samples=min_samples)
    
    def cluster_events(
            self,
            nucleons: np.ndarray,  # (N, 8): Px, Py, Pz, E, X, Y, Z, type
    ) -> tuple[np.ndarray, np.ndarray]:
        cluster_labels = self.clustering.fit_predict(nucleons[..., :7])    
        return (nucleons,  cluster_labels)


def save_dataset(
        entries_by_event: list[tuple[int, tuple[np.ndarray, np.ndarray]]],
        output_path: str = DEFAULT_DATASET_PATH,
) -> None:
    """
    Persist mined dataset entries to a flat Parquet file.

    Schema (one row per nucleon):
        event_id      int32   — source event index
        Px … type     float32 — nucleon kinematics / type (from input layout)
        cluster_id    int32   — DBSCAN cluster index within the event

    :param entries_by_event: list of (event_id, entries) where entries come from
                             DatasetCreator.cluster_events().
    :param output_path: destination .parquet file path.
    """
    rows: dict[str, list] = {
        "event_id": [],
        **{col: [] for col in _NUCLEON_COLS},
        "cluster_id": [],
    }

    for event_id, (nucleons, labels) in entries_by_event:
        n = len(labels)
        rows["event_id"].extend([event_id] * n)
        for i, col in enumerate(_NUCLEON_COLS):
            rows[col].extend(nucleons[:, i].tolist())
        rows["cluster_id"].extend(labels.tolist())

    df = pl.DataFrame(rows).with_columns([
        pl.col("event_id").cast(pl.Int32),
        pl.col("cluster_id").cast(pl.Int32),
    ])
    df.write_parquet(output_path)



