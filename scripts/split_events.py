from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import awkward as ak
import numpy as np
import uproot
from uproot.source.file import MemmapSource


HIT_BRANCHES = ("hit_x", "hit_y", "hit_z", "hit_layer", "hit_energy")
SPLIT_NAMES = ("train", "val", "test")


def split_events(input_file, min_hits=7):
    with uproot.open(input_file, handler=MemmapSource) as source:
        source_file = str(source["source_file"])
        events = source["events"].arrays(["entry", "fhi_layer", *HIT_BRANCHES])

    labels = ak.to_numpy(events.fhi_layer)
    counts = ak.to_numpy(ak.num(events.hit_x))
    labeled = (0 <= labels) & (labels < 60)
    eligible = labeled & (counts >= min_hits)
    event_indices = np.flatnonzero(eligible)
    n_events = len(event_indices)
    if n_events < 4:
        raise ValueError(f"At least four events with valid FHI labels and {min_hits} or more hits are needed")

    order = np.random.default_rng(23).permutation(event_indices)
    split_offsets = (0, round(0.6 * n_events), round(0.8 * n_events), n_events)
    print(f"Skipped {(~labeled).sum():,} events without a valid FHI label")
    print(f"Among labeled events, {(labeled & ~eligible).sum():,} had fewer than {min_hits} hits")
    return source_file, events[order], counts[order], split_offsets


@contextmanager
def stage_splits(output_dir):
    # Finish writing all split files before replacing the previous caches.
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as directory:
        staged = Path(directory) / "splits"
        staged.mkdir()
        yield staged
        if output_dir.exists():
            for name in SPLIT_NAMES:
                split_file = f"{name}.npz"
                (staged / split_file).replace(output_dir / split_file)
        else:
            staged.rename(output_dir)
