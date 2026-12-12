r"""Score a saved FHI layer classifier on held-out events using CUDA.

python kNN/evaluate.py \
  kNN/datasets/4GeV/test.npz \
  kNN/checkpoints/4GeV/fhi.pt
"""

import argparse
from pathlib import Path

import torch

if __package__:
    from .train import FHIClassifier, load_graphs, score_batches
else:
    from train import FHIClassifier, load_graphs, score_batches


def evaluate_checkpoint(test_file, checkpoint):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for evaluation.")
    device = torch.device("cuda")

    # Load the saved weights and score the held-out events.
    loader = load_graphs(test_file, device)
    model = FHIClassifier().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    loss, absolute_layer_errors = score_batches(model, loader, device)
    exact_layer_accuracy = (absolute_layer_errors == 0).mean()
    mean_absolute_error = absolute_layer_errors.mean()
    print(
        f"Test loss {loss:.4f} | exact-layer accuracy {exact_layer_accuracy:.2%} "
        f"| MAE {mean_absolute_error:.2f} layers"
    )

    total_events = len(absolute_layer_errors)
    # Loop over layer tolerances and count events within each one.
    for tolerance in (0, 1, 2, 3, 4, 5, 10):
        within_tolerance = absolute_layer_errors <= tolerance
        matching_events = within_tolerance.sum()
        matching_fraction = matching_events / total_events
        print(f"Within {tolerance:2d} layers | {matching_events}/{total_events} | {matching_fraction:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", type=Path, help="Held-out graph cache (.npz)")
    parser.add_argument("checkpoint", type=Path, help="Saved model weights")
    args = parser.parse_args()
    evaluate_checkpoint(args.test, args.checkpoint)
