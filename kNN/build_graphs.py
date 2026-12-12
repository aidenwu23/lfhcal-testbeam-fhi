r"""Build six-neighbor graphs and write a 60/20/20 event split.

python kNN/build_graphs.py \
  data/hits_4GeV.root \
  kNN/datasets/4GeV
"""

import argparse
import sys
from pathlib import Path

import awkward as ak
import numpy as np

# Make shared preprocessing available when running this file directly.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.split_events import HIT_BRANCHES, SPLIT_NAMES, split_events, stage_splits


K = 6


def build_graphs(input_file, output_dir):
    source_file, events, counts, split_offsets = split_events(input_file, min_hits=K + 1)

    # Pack node features and physical positions in event order.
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

    labels = ak.to_numpy(events.fhi_layer).astype(np.int64)
    entries = ak.to_numpy(events.entry)
    with stage_splits(output_dir) as staged:
        # Loop over splits and save each file with its own node offsets.
        for name, first, last in zip(SPLIT_NAMES, split_offsets[:-1], split_offsets[1:]):
            start, stop = node_offsets[first], node_offsets[last]
            np.savez(
                staged / f"{name}.npz",
                x=x[start:stop],
                edge_index=edge_index[:, K * start:K * stop],
                node_offsets=node_offsets[first:last + 1] - start,
                y=labels[first:last],
                entry=entries[first:last],
                source_file=source_file,
                k=K,
            )

    print(f"Saved {len(events):,} graphs to {output_dir}")
    print("Train / validation / test: " + " / ".join(f"{count:,}" for count in np.diff(split_offsets)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Event export ROOT file")
    parser.add_argument("output_dir", type=Path, help="Directory for train.npz, val.npz, and test.npz")
    args = parser.parse_args()
    build_graphs(args.input, args.output_dir)
