r"""Score a saved FHI layer classifier on held-out events using CUDA.

python kNN/evaluate.py \
  kNN/datasets/4GeV/test.npz \
  kNN/checkpoints/4GeV/fhi.pt
"""

import argparse
import sys
from pathlib import Path

import torch

if __package__:
    from .train import FHIClassifier, load_graphs, score_batches
else:
    from train import FHIClassifier, load_graphs, score_batches
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluation import report_results


def evaluate_checkpoint(test_file, checkpoint):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for evaluation.")
    device = torch.device("cuda")

    # Load the saved weights and score the held-out events.
    loader = load_graphs(test_file, device)
    model = FHIClassifier().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    loss, differences = score_batches(model, loader, device, signed=True)
    report_results("kNN", loss, differences)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", type=Path, help="Held-out graph cache (.npz)")
    parser.add_argument("checkpoint", type=Path, help="Saved model weights")
    args = parser.parse_args()
    evaluate_checkpoint(args.test, args.checkpoint)
