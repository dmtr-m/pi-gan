import uproot
import polars as pl
import numpy as np


class EventExtractor:
    def __init__(self, events_file_path: str) -> None:
        self.events = uproot.open(events_file_path + ":events")
        self.n_events = len(
            self.events["event/fParticles"].arrays())  # type: ignore

    def __getitem__(self, index):
        return self._extract_event_from_uproot(index)

    def _extract_event_from_uproot(
        self,
        event_index: int,
    ) -> pl.DataFrame:
        event = dict()
        for key in self.events.keys():
            event[key] = np.array(self.events[key].array()[event_index])  # type: ignore
        return pl.from_dict(event)


class FlattenEventExtractor:
    """Reads particle data from ROOT files into flat DataFrames."""

    PARTICLE_BRANCHES = [
        'fParticles.fUniqueID',
        'fParticles.fBits',
        'fParticles.fIndex',
        'fParticles.fPdg',
        'fParticles.fStatus',
        'fParticles.fParent',
        'fParticles.fParentDecay',
        'fParticles.fMate',
        'fParticles.fDecay',
        'fParticles.fPx',
        'fParticles.fPy',
        'fParticles.fPz',
        'fParticles.fE',
        'fParticles.fX',
        'fParticles.fY',
        'fParticles.fZ',
        'fParticles.fT',
        'fParticles.fWeight',
    ]

    def __init__(self, root_file_path: str, tree_name: str) -> None:
        self.root_file_path = root_file_path
        self.tree_name = tree_name
        self._tree = None

    def read_events(self) -> pl.DataFrame:
        """Reads ROOT file and returns a flattened DataFrame of particle data."""
        with uproot.open(self.root_file_path) as file:  # type: ignore
            self._tree = file[self.tree_name]
            arrays = self._read_particle_arrays()
            df = self._create_dataframe(arrays)
            return self._explode_particle_data(df)

    def _read_particle_arrays(self) -> dict:
        """Reads particle branch arrays from the ROOT tree."""
        return self._tree.arrays(self.PARTICLE_BRANCHES, library="np")  # type: ignore

    def _create_dataframe(self, arrays: dict) -> pl.DataFrame:
        """Converts numpy arrays to a Polars DataFrame."""
        data = {}
        for branch in self.PARTICLE_BRANCHES:
            data[branch] = [list(arr) for arr in arrays[branch]]
        return pl.DataFrame(data)

    def _explode_particle_data(self, df: pl.DataFrame) -> pl.DataFrame:
        """Adds event indices and explodes nested particle data."""
        df = df.with_row_index(name="event_id")
        return df.explode(self.PARTICLE_BRANCHES)
