#!/usr/bin/env python
# coding: utf-8

"""Continuous convolutional autoencoder on a scalar field from Smithers.

This script follows ``tutorials/tutorial4/tutorial.py`` and applies the
``ContinuousConvBlock`` encoder/decoder architecture to a field taken from the
Smithers library (https://github.com/mathLab/Smithers). We use the
``AirfoilTransonicDataset``: the pressure field ``p`` of the internal flow
around a NACA 0012 airfoil on an unstructured 2D mesh with 45448 points. The
coordinates are min-max normalised to [0, 1]^2 and the selected snapshot is
min-max normalised to [0, 1] before training the autoencoder.

The Smithers package is used if installed; otherwise the required dataset
files are downloaded from the Smithers GitHub repository and cached locally.
"""

import os
import urllib.request
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from pina import Trainer
from pina.model import FeedForward
from pina.model.block import ContinuousConvBlock
from pina.model.block import BoxSearch, GridSearch, TreeSearch
from pina.problem.zoo import SupervisedProblem
from pina.solver import SupervisedSolver

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 0
SNAPSHOT_IDX = 0  # which Smithers termal snapshot to reconstruct
HIDDEN_DIMENSION = 10
MAX_EPOCHS = 20

torch.manual_seed(SEED)


# ---------------------------------------------------------------------------
# Load a field of interest from Smithers
# ---------------------------------------------------------------------------
SMITHERS_AIRFOIL_URL = (
    "https://raw.githubusercontent.com/mathLab/Smithers/master/"
    "smithers/dataset/datasets/airfoil_transonic"
)
AIRFOIL_FILES = ("coords_internal.npy", "snapshots_p_internal.npy")


def load_airfoil_dataset():
    """Return ``(coords, snapshots)`` for the Smithers AirfoilTransonicDataset.

    Uses the installed ``smithers`` package when available, otherwise
    downloads and caches the required dataset files. ``snapshots`` contains
    the internal pressure field ``p``.
    """
    try:
        from smithers.dataset import AirfoilTransonicDataset

        dataset = AirfoilTransonicDataset()
        coords = np.asarray(dataset.pts_coordinates["internal"])
        snapshots = np.asarray(dataset.snapshots["internal"]["p"])
    except ImportError:
        cache_dir = Path.home() / ".cache" / "smithers" / "airfoil_transonic"
        cache_dir.mkdir(parents=True, exist_ok=True)
        for filename in AIRFOIL_FILES:
            target = cache_dir / filename
            if not target.exists():
                url = f"{SMITHERS_AIRFOIL_URL}/{filename}"
                urllib.request.urlretrieve(url, target)
        coords = np.load(cache_dir / "coords_internal.npy")
        snapshots = np.load(cache_dir / "snapshots_p_internal.npy")

    # Smithers stores coordinates as (2, n_points); convert to (n, 2).
    if coords.shape[0] == 2 and coords.shape[1] != 2:
        coords = coords.T

    return coords, snapshots


def build_input_tensor(coords, field):
    """Build the ``[1, 1, N, 3]`` tensor expected by ContinuousConvBlock."""
    data = torch.empty((1, 1, coords.shape[0], 3), dtype=torch.float32)
    data[0, 0, :, :-1] = torch.as_tensor(coords, dtype=torch.float32)
    data[0, 0, :, -1] = torch.as_tensor(field, dtype=torch.float32)
    return data


coords_raw, snapshots = load_airfoil_dataset()
field_raw = snapshots[SNAPSHOT_IDX].astype(np.float32)

# Min-max normalise the coordinates to [0, 1]^2 so that the filter stride
# domain matches the domain used in tutorial 4.
coords_min = coords_raw.min(axis=0)
coords_max = coords_raw.max(axis=0)
coords = (coords_raw - coords_min) / (coords_max - coords_min)

# Min-max normalise the field to [0, 1] (consistent with the sigmoid decoder).
field_min = field_raw.min()
field_max = field_raw.max()
field = (field_raw - field_min) / (field_max - field_min)

input_data = build_input_tensor(coords, field)
print(f"Smithers field shape: {field.shape}, grid points: {coords.shape[0]}")
print(f"Filter input data has shape: {input_data.shape}")


# ---------------------------------------------------------------------------
# Continuous convolutional autoencoder (from tutorial 4)
# ---------------------------------------------------------------------------
class Encoder(torch.nn.Module):
    def __init__(self, hidden_dimension):
        super().__init__()

        # convolutional block
        self.convolution = ContinuousConvBlock(
            input_numb_field=1,
            output_numb_field=2,
            stride={
                "domain": [1, 1],
                "start": [0, 0],
                "jump": [0.05, 0.05],
                "direction": [1, 1.0],
            },
            filter_dim=[0.15, 0.15],
            optimize=False,
            neighbor_search=TreeSearch(leafsize=5)
            #neighbor_search=BoxSearch()
        )
        # feedforward net
        self.nn = FeedForward(
            input_dimensions=400,
            output_dimensions=hidden_dimension,
            layers=[240, 120],
        )

    def forward(self, x):
        # convolution
        x = self.convolution(x)
        # feed forward pass
        return self.nn(x[..., -1])


class Decoder(torch.nn.Module):
    def __init__(self, hidden_dimension):
        super().__init__()

        # convolutional block
        self.convolution = ContinuousConvBlock(
            input_numb_field=2,
            output_numb_field=1,
            stride={
                "domain": [1, 1],
                "start": [0, 0],
                "jump": [0.05, 0.05],
                "direction": [1, 1.0],
            },
            filter_dim=[0.15, 0.15],
            optimize=True,
            #neighbor_search=BoxSearch()
            neighbor_search=TreeSearch(leafsize=5)
        )
        # feedforward net
        self.nn = FeedForward(
            input_dimensions=hidden_dimension,
            output_dimensions=400,
            layers=[120, 240],
        )

    def forward(self, weights, grid):
        # feed forward pass
        x = self.nn(weights)
        # transpose convolution
        return torch.sigmoid(self.convolution.transpose(x, grid))


class Autoencoder(torch.nn.Module):
    def __init__(self, hidden_dimension=10):
        super().__init__()

        self.encoder = Encoder(hidden_dimension)
        self.decoder = Decoder(hidden_dimension)

    def forward(self, x):
        # saving grid for later upsampling
        grid = x.clone().detach()
        # encoder
        weights = self.encoder(x)
        # decoder
        return self.decoder(weights, grid)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
problem = SupervisedProblem(input_data, input_data)

solver = SupervisedSolver(
    problem=problem,
    model=Autoencoder(hidden_dimension=HIDDEN_DIMENSION),
    loss=torch.nn.MSELoss(),
    use_lt=False,
)

trainer = Trainer(
    solver,
    max_epochs=MAX_EPOCHS,
    accelerator="cpu",
    enable_model_summary=False,
    train_size=1.0,
    val_size=0.0,
    test_size=0.0,
)
import time
tic = time.time()
trainer.train()
print(f"Training time: {time.time() - tic:.2f} seconds")
jjj

# ---------------------------------------------------------------------------
# Evaluation and plotting
# ---------------------------------------------------------------------------
def l2_error(input_, target):
    return torch.linalg.norm(input_ - target, ord=2) / torch.linalg.norm(
        input_, ord=2
    )


solver.eval()
output = solver(input_data).detach()

reconstructed = output[0, 0, :, -1].cpu().numpy()
original = input_data[0, 0, :, -1].cpu().numpy()

print(f"l2 error (normalised field): {l2_error(input_data[0, 0, :, -1], output[0, 0, :, -1]):.2%}")

fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(8, 3))
pic1 = axes[0].scatter(coords[:, 0], coords[:, 1], c=original)
axes[0].set_title(f"Real (snapshot {SNAPSHOT_IDX})")
fig.colorbar(pic1, ax=axes[0])
pic2 = axes[1].scatter(coords[:, 0], coords[:, 1], c=reconstructed)
axes[1].set_title("Autoencoder")
fig.colorbar(pic2, ax=axes[1])
plt.tight_layout()
plt.show()
