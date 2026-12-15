r"""Train the LFHCAL FHI layer classifier on CUDA.

python kNN/train.py \
  --train kNN/datasets/4GeV/train.npz \
  --val kNN/datasets/4GeV/val.npz \
  --checkpoint kNN/checkpoints/4GeV/fhi.pt
"""

import argparse
from copy import deepcopy
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import EdgeConv, global_mean_pool


BATCH_SIZE = 32
MAX_EPOCHS = 100
PATIENCE = 10


class FHIClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        # Build three EdgeConv layers and a classifier with one score per layer.
        widths = (4, 32, 64, 128)
        self.convs = nn.ModuleList(
            EdgeConv(
                nn.Sequential(
                    nn.Linear(2 * in_width, out_width),
                    nn.ReLU(),
                    nn.Linear(out_width, out_width),
                ),
                aggr="mean",
            )
            for in_width, out_width in zip(widths[:-1], widths[1:])
        )
        self.classifier = nn.Linear(widths[-1], 60)

    def forward(self, batch):
        x = batch.x

        # Loop over EdgeConv layers using the same graph edges.
        for conv in self.convs:
            x = F.relu(conv(x, batch.edge_index))

        # Average hit embeddings within each event and predict its layer scores.
        pooled = global_mean_pool(x, batch.batch, size=batch.num_graphs)
        return self.classifier(pooled)


def load_graphs(cache_file, device, shuffle=False):
    # Read the packed graphs for one dataset.
    with np.load(cache_file, allow_pickle=False) as cache:
        if "train" in cache:
            raise ValueError(f"{cache_file} contains multiple splits. Use a separate graph file.")
        x = torch.from_numpy(cache["x"])
        edge_index = torch.from_numpy(cache["edge_index"]).long()
        y = torch.from_numpy(cache["y"])
        offsets = cache["node_offsets"]
        k = int(cache["k"])

    if len(y) == 0:
        raise ValueError(f"No graphs in {cache_file}")
    graphs = []

    # Loop over graph indices and recover each event's hits, edges, and label.
    for i in range(len(y)):
        start, stop = offsets[i:i + 2]
        graphs.append(Data(
            x=x[start:stop],
            edge_index=edge_index[:, k * start:k * stop],
            y=y[i:i + 1],
        ))

    return DataLoader(
        graphs, batch_size=BATCH_SIZE, shuffle=shuffle, pin_memory=(device.type == "cuda")
    )


def train_epoch(model, loader, optimizer, device):
    model.train()
    loss_sum = torch.zeros((), device=device)

    # Loop over training batches and update the weights on CUDA.
    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(batch), batch.y)
        loss.backward()
        optimizer.step()
        loss_sum += loss.detach() * batch.y.numel()
    return loss_sum.item() / len(loader.dataset)


@torch.inference_mode()
def score_batches(model, loader, device, *, signed=False):
    model.eval()
    loss_sum = torch.zeros((), device=device)
    layer_errors = []

    # Loop over evaluation batches to score the model.
    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        logits = model(batch)
        loss_sum += F.cross_entropy(logits, batch.y, reduction="sum")

        # Record each event's reconstructed layer minus its truth layer.
        predicted_layers = logits.argmax(dim=1)
        true_layers = batch.y
        difference = predicted_layers - true_layers
        layer_errors.append(difference if signed else difference.abs())
    return loss_sum.item() / len(loader.dataset), torch.cat(layer_errors).cpu().numpy()


def train(train_file, val_file, checkpoint, smoke):
    if train_file.samefile(val_file):
        raise ValueError("Training and validation require separate dataset files")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training. Run in the ml environment.")

    # Set up the CUDA model and data loaders.
    torch.manual_seed(42)
    device = torch.device("cuda")
    model = FHIClassifier().to(device)
    train_loader = load_graphs(train_file, device, shuffle=True)
    val_loader = load_graphs(val_file, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    epochs = 3 if smoke else MAX_EPOCHS

    best_loss = float("inf")
    best_epoch = 0
    best_state = None

    # Loop over epochs and measure validation loss after each training pass.
    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, device)

        # Score the validation events with the updated model.
        val_loss, val_errors = score_batches(model, val_loader, device)
        val_accuracy = (val_errors == 0).mean()
        val_mae = val_errors.mean()
        if not (isfinite(train_loss) and isfinite(val_loss)):
            raise RuntimeError(f"Training or validation loss became non-finite at epoch {epoch}")
        print(
            f"Epoch {epoch:3d} | train loss {train_loss:.4f} | val loss {val_loss:.4f} "
            f"| val accuracy {val_accuracy:.2%} | val MAE {val_mae:.2f} layers",
            flush=True,
        )

        # Keep the best validation weights and stop when loss stops improving.
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
        elif epoch - best_epoch >= PATIENCE:
            print(f"Early stopping at epoch {epoch}")
            break

    if smoke:
        return

    # Save the weights from the best validation epoch.
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=checkpoint.parent) as directory:
        temporary_file = Path(directory) / "model.pt"
        torch.save({name: value.cpu() for name, value in best_state.items()}, temporary_file)
        temporary_file.replace(checkpoint)
    print(f"Saved the best model from epoch {best_epoch} to {checkpoint}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True, help="Training graph cache (.npz)")
    parser.add_argument("--val", type=Path, required=True, help="Validation graph cache (.npz)")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Best model weights")
    parser.add_argument("--smoke", action="store_true", help="Run three train/validation epochs")
    args = parser.parse_args()
    train(args.train, args.val, args.checkpoint, args.smoke)
