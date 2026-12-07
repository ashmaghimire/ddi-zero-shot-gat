"""Central configuration for the zero-shot DDI project.

Every experiment is driven by a Config object so that runs are reproducible and
so that the same code runs unchanged on a CPU laptop (small smoke test) and on a
Colab GPU (full 191k-pair training).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from typing import Literal, Optional

import torch


@dataclass
class Config:
    """Every setting one experiment needs, in one place.

    A run writes its own Config to `config.json`, so a results directory is
    self-describing and `rebuild_report.py` can reconstruct the run months later
    without being told how it was produced.
    """

    # ---------------- data ----------------
    dataset: str = "DrugBank"
    data_dir: str = "data"
    # "cold"   -> strict drug-disjoint split (zero-shot; fracs are over DRUGS)
    # "random" -> random pair split          (fracs are over PAIRS)
    split: Literal["cold", "random"] = "cold"
    seed: int = 42
    frac: tuple = (0.7, 0.1, 0.2)
    # Cap on number of pairs per split (None = use everything).
    # Only for quick smoke tests; the reported runs use None.
    max_pairs: Optional[int] = None

    # ---------------- featurisation ----------------
    max_atoms: int = 100          # molecules larger than this are dropped
    use_edge_attr: bool = True    # feed bond features into GATConv

    # ---------------- model ----------------
    hidden_dim: int = 128
    num_layers: int = 3
    heads: int = 4
    dropout: float = 0.2
    # "concat"  -> [h_a ; h_b]                         (as written in the proposal)
    # "rich"    -> [h_a ; h_b ; h_a*h_b ; |h_a-h_b|]   (stronger interaction fusion)
    fusion: Literal["concat", "rich"] = "concat"
    mlp_hidden: int = 512
    pooling: Literal["mean", "mean_max"] = "mean_max"

    # ---------------- optimisation ----------------
    epochs: int = 40
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-5
    grad_clip: float = 5.0
    patience: int = 8                      # early stopping on val macro-F1
    # Class-imbalance handling across the 86 interaction types.
    class_weighting: Literal["none", "inv_sqrt", "inv"] = "inv_sqrt"
    label_smoothing: float = 0.0
    num_workers: int = 0                   # 2-4 on Colab, 0 on Windows

    # ---------------- baseline ----------------
    fp_bits: int = 2048
    fp_radius: int = 2
    rf_trees: int = 300
    rf_max_depth: Optional[int] = None
    rf_max_train: Optional[int] = 100_000  # RF on 4096-d dense features is heavy

    # ---------------- analysis ----------------
    # Training-frequency tiers used for the rare-interaction-class analysis.
    # (name, lower_bound_inclusive, upper_bound_exclusive) on train-set support.
    rarity_tiers: tuple = (
        ("head", 10_000, None),
        ("common", 1_000, 10_000),
        ("uncommon", 100, 1_000),
        ("rare", 0, 100),
    )
    similarity_bins: int = 4   # Tanimoto-novelty quartiles for unseen drugs

    # ---------------- bookkeeping ----------------
    run_name: str = "gat_cold"
    out_dir: str = "results"
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")

    # ---------------- helpers ----------------
    @property
    def run_dir(self) -> str:
        """Directory this run writes to: `out_dir/run_name`."""
        return os.path.join(self.out_dir, self.run_name)

    def ensure_dirs(self) -> None:
        """Create the run and data directories if they do not exist."""
        os.makedirs(self.run_dir, exist_ok=True)
        os.makedirs(self.data_dir, exist_ok=True)

    def save(self) -> None:
        """Write this config to `config.json` in the run directory."""
        self.ensure_dirs()
        # default=str keeps the dump working for fields json cannot encode, such
        # as the tuple-of-tuples rarity tiers.
        with open(os.path.join(self.run_dir, "config.json"), "w") as fh:
            json.dump(asdict(self), fh, indent=2, default=str)

    def describe(self) -> str:
        """Return a one-line summary of the run, for the training log."""
        return (
            f"[{self.run_name}] split={self.split} device={self.device} "
            f"layers={self.num_layers} hidden={self.hidden_dim} heads={self.heads} "
            f"fusion={self.fusion} weighting={self.class_weighting} "
            f"epochs={self.epochs} bs={self.batch_size}"
        )


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch so a run is repeatable.

    Args:
        seed (int): The seed; the reported runs all use 42.
    """
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
