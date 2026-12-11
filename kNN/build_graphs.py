r"""Build six-neighbor graphs and write a 60/20/20 event split.

python kNN/build_graphs.py \
  kNN/datasets/hits_4GeV.root \
  kNN/datasets/4GeV
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import awkward as ak
import numpy as np
import uproot
from uproot.source.file import MemmapSource


K = 6
HIT_BRANCHES = ("hit_x", "hit_y", "hit_z", "hit_layer", "hit_energy")


def build_graphs(input_file, output_dir):
    # Read the hit arrays and FHI labels from the event export.
    with uproot.open(input_file, handler=MemmapSource) as source:
        source_file = str(source["source_file"])
        events = source["events"].arrays(["entry", "fhi_layer", *HIT_BRANCHES])

    # Keep events with a valid FHI label and enough hits for six neighbors.
    labels = ak.to_numpy(events.fhi_layer)
    counts = ak.to_numpy(ak.num(events.hit_x))
    labeled = (0 <= labels) & (labels < 60)
    eligible = labeled & (counts > K)
    event_indices = np.flatnonzero(eligible)
    n_graphs = len(event_indices)
    if n_graphs < 4:
        raise ValueError("At least four events with valid FHI labels and seven or more hits are needed")

    # Shuffle eligible events into training, validation, and test order.
    order = np.random.default_rng(23).permutation(event_indices)
    events = events[order]
    split_offsets = (0, round(0.6 * n_graphs), round(0.8 * n_graphs), n_graphs)

    # Pack node features and physical positions in event order.
    counts = counts[order]
    node_offsets = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
    hit_x, hit_y, hit_z, hit_layer, hit_energy = (
        ak.to_numpy(ak.flatten(events[branch])) for branch in HIT_BRANCHES
    )
    x = np.column_stack((hit_x, hit_y, hit_layer, hit_energy)).astype(np.float32)
    positions = np.column_stack((hit_x, hit_y, hit_z)).astype(np.float64)
    edge_index = np.empty((2, K * len(x)), dtype=np.int32)

    # Loop over events to build each graph separately.
    for start, stop in zip(node_offsets[:-1], node_offsets[1:]):
        points = positions[start:stop]

        # Loop over groups of receiving hits.
        for first in range(0, len(points), 256):

            # Find the nearest hits in physical space and exclude self-loops.
            receivers = np.arange(first, min(first + 256, len(points)))
            delta = points[receivers, None, :] - points[None, :, :]
            squared_distance = np.einsum("ijk,ijk->ij", delta, delta)
            squared_distance[np.arange(len(receivers)), receivers] = np.inf
            neighbors = np.argpartition(squared_distance, K - 1, axis=1)[:, :K]

            # Store edges from neighbors to receivers using event-local indices.
            edges = slice(K * (start + first), K * (start + receivers[-1] + 1))
            edge_index[0, edges] = neighbors.ravel()
            edge_index[1, edges] = np.repeat(receivers, K)

    names = ("train", "val", "test")
    entries = ak.to_numpy(events.entry)
    with TemporaryDirectory(dir=output_dir.parent) as directory:
        staged = Path(directory) / "splits"
        staged.mkdir()

        # Loop over splits and save each file with its own node offsets.
        for name, first, last in zip(names, split_offsets[:-1], split_offsets[1:]):
            start, stop = node_offsets[first], node_offsets[last]
            np.savez(
                staged / f"{name}.npz",
                x=x[start:stop],
                edge_index=edge_index[:, K * start:K * stop],
                node_offsets=node_offsets[first:last + 1] - start,
                y=labels[order[first:last]].astype(np.int64),
                entry=entries[first:last],
                source_file=source_file,
                k=K,
            )
        if output_dir.exists():
            for split_file in staged.iterdir():
                split_file.replace(output_dir / split_file.name)
        else:
            staged.rename(output_dir)

    print(f"Saved {n_graphs:,} graphs to {output_dir}")
    print("Train / validation / test: " + " / ".join(f"{count:,}" for count in np.diff(split_offsets)))
    print(f"Skipped {(~labeled).sum():,} events without a valid FHI label")
    print(f"Among labeled events, {(labeled & ~eligible).sum():,} had fewer than seven hits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Event export ROOT file")
    parser.add_argument("output_dir", type=Path, help="Directory for train.npz, val.npz, and test.npz")
    args = parser.parse_args()
    build_graphs(args.input, args.output_dir)
