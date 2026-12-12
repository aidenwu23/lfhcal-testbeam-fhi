r"""Build longitudinal profiles and write a 60/20/20 event split.

python CNN/build_profiles.py \
  data/hits_4GeV.root \
  CNN/datasets/4GeV
"""

import argparse
import sys
from pathlib import Path

import awkward as ak
import numpy as np

# Make shared preprocessing available when running this file directly.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.split_events import SPLIT_NAMES, split_events, stage_splits


N_LAYERS = 60


def layer_profile(hits):

    # Use in-stack hits with energy in MeV and transverse positions in cm.
    layer = hits[:, 2].astype(np.int64)
    in_stack = (0 <= layer) & (layer < N_LAYERS)
    layer = layer[in_stack]
    x, y, _, energy = hits[in_stack].astype(np.float64).T
    x /= 10.0
    y /= 10.0
    energy *= 1000.0

    # Count hits and sum deposited energy in each layer.
    count = np.bincount(layer, minlength=N_LAYERS)
    total_energy = np.bincount(layer, weights=energy, minlength=N_LAYERS)
    denominator = np.where(total_energy > 0, total_energy, 1.0)

    # Measure the energy-weighted RMS radius about each layer's hit centroid.
    center_x = np.bincount(layer, weights=energy * x, minlength=N_LAYERS) / denominator
    center_y = np.bincount(layer, weights=energy * y, minlength=N_LAYERS) / denominator
    radius_squared = (x - center_x[layer]) ** 2 + (y - center_y[layer]) ** 2
    width = np.sqrt(np.bincount(layer, weights=energy * radius_squared, minlength=N_LAYERS) / denominator)

    # Stack log-transformed energy and count with the transverse width.
    return np.stack((np.log1p(total_energy), np.log1p(count), width)).astype(np.float32)


def build_profiles(input_file, output_dir):

    source_file, events, counts, split_offsets = split_events(input_file)

    # Pack hits in event order and track each event's hit range.
    hit_offsets = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
    hits = np.column_stack([
        ak.to_numpy(ak.flatten(events[branch]))
        for branch in ("hit_x", "hit_y", "hit_layer", "hit_energy")
    ]).astype(np.float32)
    labels = ak.to_numpy(events.fhi_layer).astype(np.int64)
    entries = ak.to_numpy(events.entry)

    with stage_splits(output_dir) as staged:

        # Loop over dataset splits.
        for name, first, last in zip(SPLIT_NAMES, split_offsets[:-1], split_offsets[1:]):

            # Build one depth profile per event in the split.
            profiles = np.stack([
                layer_profile(hits[start:stop])
                for start, stop in zip(hit_offsets[first:last], hit_offsets[first + 1:last + 1])
            ])

            # Save profiles with their truth layers and original event IDs.
            np.savez(
                staged / f"{name}.npz",
                profiles=profiles,
                y=labels[first:last],
                entry=entries[first:last],
                source_file=source_file,
            )

    print(f"Saved {len(events):,} profiles to {output_dir}")
    print("Train / validation / test: " + " / ".join(f"{count:,}" for count in np.diff(split_offsets)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Event export ROOT file")
    parser.add_argument("output_dir", type=Path, help="Directory for train.npz, val.npz, and test.npz")
    args = parser.parse_args()
    build_profiles(args.input, args.output_dir)
