r"""Score a saved longitudinal FHI classifier on held-out events using CUDA.

python CNN/evaluate.py \
  CNN/datasets/4GeV/test.npz \
  CNN/checkpoints/4GeV/fhi.pt
"""

import argparse
import sys
from pathlib import Path

import torch

if __package__:
    from .train import FHIConvClassifier, load_profiles, score_batches
else:
    from train import FHIConvClassifier, load_profiles, score_batches
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluation import report_results


def evaluate_checkpoint(test_file, checkpoint):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for evaluation.")
    device = torch.device("cuda")

    # Load the test profiles and saved weights.
    loader = load_profiles(test_file, device)
    model = FHIConvClassifier().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))

    # Score the held-out events and report the overall metrics.
    loss, differences = score_batches(model, loader, device, signed=True)
    report_results("CNN", loss, differences)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", type=Path, help="Held-out profile cache (.npz)")
    parser.add_argument("checkpoint", type=Path, help="Saved model weights")
    args = parser.parse_args()
    evaluate_checkpoint(args.test, args.checkpoint)
