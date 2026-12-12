r"""Score a saved longitudinal FHI classifier on held-out events using CUDA.

python CNN/evaluate.py \
  CNN/datasets/4GeV/test.npz \
  CNN/checkpoints/4GeV/fhi.pt
"""

import argparse
from pathlib import Path

import torch

if __package__:
    from .train import FHIConvClassifier, load_profiles, score_batches
else:
    from train import FHIConvClassifier, load_profiles, score_batches


def evaluate_checkpoint(test_file, checkpoint):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for evaluation.")
    device = torch.device("cuda")

    # Load the test profiles and saved weights.
    loader = load_profiles(test_file, device)
    model = FHIConvClassifier().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))

    # Score the held-out events and report the overall metrics.
    loss, absolute_layer_errors = score_batches(model, loader, device)
    exact_layer_accuracy = (absolute_layer_errors == 0).mean()
    mean_absolute_error = absolute_layer_errors.mean()
    print(
        f"Test loss {loss:.4f} | exact-layer accuracy {exact_layer_accuracy:.2%} "
        f"| MAE {mean_absolute_error:.2f} layers"
    )

    total_events = len(absolute_layer_errors)

    # Loop over layer tolerances.
    for tolerance in (0, 1, 2, 3, 4, 5, 10):
        within_tolerance = absolute_layer_errors <= tolerance
        matching_events = within_tolerance.sum()
        matching_fraction = matching_events / total_events
        print(f"Within {tolerance:2d} layers | {matching_events}/{total_events} | {matching_fraction:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", type=Path, help="Held-out profile cache (.npz)")
    parser.add_argument("checkpoint", type=Path, help="Saved model weights")
    args = parser.parse_args()
    evaluate_checkpoint(args.test, args.checkpoint)
