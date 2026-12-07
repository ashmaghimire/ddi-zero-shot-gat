"""Dataset loading, cold/random splitting and pair batching.

The DrugBank DDI benchmark: 191,808 pairs, 1,706 small molecules, 86
interaction types. `strict_cold_split` holds whole drugs out of training, so the
test set only contains compounds the model has never seen -- the zero-shot
setting this project is about.
"""
from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Batch, Data

from .config import Config
from .featurize import featurize_smiles_dict

# ---------------------------------------------------------------------------
# Raw dataset loading
# ---------------------------------------------------------------------------
# The DrugBank DDI benchmark file, fetched directly from Harvard Dataverse.
DRUGBANK_URL = (
    "https://dataverse.harvard.edu/api/access/datafile/4139573"
)


def read_local_tab(path: str) -> pd.DataFrame:
    """Read the raw drugbank.tab and normalise its column names.

    Args:
        path (str): Path to the tab-separated published file.

    Returns:
        pd.DataFrame: Columns Drug1_ID, Drug2_ID, Drug1, Drug2, Y, with the
            published file's ID1/X1 naming translated so nothing downstream has
            to know the raw format.
    """
    df = pd.read_csv(path, sep="\t")
    # The published file wraps its text columns in literal quote characters, which
    # would otherwise end up inside every drug ID and SMILES string.
    for col in ("ID1", "ID2", "X1", "X2"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip('"')
    return df.rename(columns={"ID1": "Drug1_ID", "ID2": "Drug2_ID",
                              "X1": "Drug1", "X2": "Drug2"})[
        ["Drug1_ID", "Drug2_ID", "Drug1", "Drug2", "Y"]]


def load_raw(cfg: Config) -> pd.DataFrame:
    """Load the raw DDI table: the local file if present, else download it.

    Args:
        cfg (Config): Supplies `data_dir`.

    Returns:
        pd.DataFrame: The full interaction table. Read straight from
            `drugbank.tab`, so no dataset library is needed to run the pipeline.
    """
    os.makedirs(cfg.data_dir, exist_ok=True)
    local = os.path.join(cfg.data_dir, "drugbank.tab")
    if not os.path.exists(local):
        print("  dataset not found locally; downloading (~42 MB)")
        download_drugbank(local)
    print(f"  reading local dataset: {local}")
    return read_local_tab(local)


def download_drugbank(dest: str) -> None:
    """Fetch drugbank.tab from Harvard Dataverse.

    Args:
        dest (str): Where to write the file.

    Dataverse blocks urllib's default user-agent, so a generic one is set.
    Written to a temporary file first, so an interrupted download never
    leaves a truncated drugbank.tab behind.
    """
    import shutil
    import urllib.request

    req = urllib.request.Request(
        DRUGBANK_URL, headers={"User-Agent": "ddi-project/1.0"})
    tmp = dest + ".part"
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as fh:
        shutil.copyfileobj(resp, fh)
    os.replace(tmp, dest)
    print(f"    saved {os.path.getsize(dest) / 1e6:.0f} MB -> {dest}")


def strict_cold_split(
    df: pd.DataFrame, frac: tuple, seed: int
) -> Dict[str, pd.DataFrame]:
    """Partition the drug vocabulary itself -- the genuinely zero-shot setting.

    A column-wise cold split holds a drug out of one identifier column at a time,
    so a "held-out" drug can still appear in the other column of a training pair
    and the split cannot guarantee any unseen compound in a test pair. Here the
    vocabulary is partitioned instead:

        train : both drugs in D_train
        valid : >=1 drug in D_valid, none in D_test
        test  : >=1 drug in D_test

    so every test pair contains at least one compound the model never saw, and
    `n_unseen` cleanly separates new-vs-known from new-vs-new pairs.
    `scripts/leakage_audit.py` verifies this rather than assuming it.

    Args:
        df (pd.DataFrame): The full interaction table.
        frac (tuple): (train, valid, test) fractions of *drugs*, not of pairs.
        seed (int): Seed for the drug shuffle.

    Returns:
        Dict[str, pd.DataFrame]: The three splits. They do not sum to `len(df)`:
            pairs joining a valid drug to a test drug belong to neither.
    """
    rng = np.random.RandomState(seed)
    drugs = np.array(sorted(set(df.Drug1_ID) | set(df.Drug2_ID)))
    rng.shuffle(drugs)

    n = len(drugs)
    n_train = int(round(frac[0] * n))
    n_valid = int(round(frac[1] * n))
    d_train = set(drugs[:n_train])
    d_valid = set(drugs[n_train:n_train + n_valid])
    d_test = set(drugs[n_train + n_valid:])

    in_test = df.Drug1_ID.isin(d_test) | df.Drug2_ID.isin(d_test)
    in_valid = df.Drug1_ID.isin(d_valid) | df.Drug2_ID.isin(d_valid)
    both_train = df.Drug1_ID.isin(d_train) & df.Drug2_ID.isin(d_train)

    return {
        "train": df[both_train].reset_index(drop=True),
        "valid": df[in_valid & ~in_test].reset_index(drop=True),
        "test": df[in_test].reset_index(drop=True),
    }


def random_pair_split(df: pd.DataFrame, frac: tuple, seed: int) -> Dict[str, pd.DataFrame]:
    """Standard random edge split -- the optimistic setting most DDI papers use.

    Args:
        df (pd.DataFrame): The full interaction table.
        frac (tuple): (train, valid, test) fractions of *pairs*.
        seed (int): Seed for the shuffle.

    Returns:
        Dict[str, pd.DataFrame]: The three splits. Almost every test drug also
            appears in training, which is the point: this is the control the cold
            split is measured against.
    """
    shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(shuffled)
    n_train = int(frac[0] * n)
    n_valid = int(frac[1] * n)
    return {
        "train": shuffled.iloc[:n_train].reset_index(drop=True),
        "valid": shuffled.iloc[n_train:n_train + n_valid].reset_index(drop=True),
        "test": shuffled.iloc[n_train + n_valid:].reset_index(drop=True),
    }


def load_splits(cfg: Config) -> Dict[str, pd.DataFrame]:
    """Return {'train','valid','test'} DataFrames for the configured split.

    Args:
        cfg (Config): Chooses the split, the fractions, the seed, and the optional
            `max_pairs` cap used by the smoke test.

    Returns:
        Dict[str, pd.DataFrame]: The three splits, each capped if `max_pairs` is set.
    """
    df = load_raw(cfg)
    splits = (
        strict_cold_split(df, cfg.frac, cfg.seed) if cfg.split == "cold"
        else random_pair_split(df, cfg.frac, cfg.seed)
    )

    out = {}
    for name in ("train", "valid", "test"):
        d = splits[name].reset_index(drop=True)
        if cfg.max_pairs is not None and len(d) > cfg.max_pairs:
            d = d.sample(n=cfg.max_pairs, random_state=cfg.seed).reset_index(drop=True)
        out[name] = d
    return out


@dataclass
class DDIData:
    """Everything downstream code needs, in one object."""
    splits: Dict[str, pd.DataFrame]
    graphs: Dict[str, Data]                 # SMILES -> molecular graph
    inv_label_map: Dict[int, int]
    num_classes: int
    train_drugs: set                        # drug IDs seen during training
    drug_smiles: Dict[str, str]             # drug ID -> SMILES
    class_counts: np.ndarray                # train-set support per class

    @property
    def node_dim(self) -> int:
        """Atom feature width, read off any graph rather than hard-coded."""
        return next(iter(self.graphs.values())).x.shape[1]

    @property
    def edge_dim(self) -> int:
        """Bond feature width, read off any graph rather than hard-coded."""
        return next(iter(self.graphs.values())).edge_attr.shape[1]


def prepare_data(cfg: Config, cache: bool = True) -> DDIData:
    """Load, split and featurise the dataset, caching the result.

    Args:
        cfg (Config): Chooses the split, seed, pair cap and atom cap.
        cache (bool): Read and write the on-disk cache. Pass False to force a
            rebuild.

    Returns:
        DDIData: Splits, molecule graphs, the label map and training class counts.

    The cache key covers every field that changes the output, since reusing a
    cache built for a different split would silently invalidate the whole run.
    """
    key = f"{cfg.dataset}_{cfg.split}_{cfg.seed}_{cfg.max_pairs}_{cfg.max_atoms}"
    cache_path = os.path.join(cfg.data_dir, f"prepared_{key}.pkl")
    if cache and os.path.exists(cache_path):
        print(f"  loading cached dataset: {cache_path}")
        with open(cache_path, "rb") as fh:
            return pickle.load(fh)

    print(f"  loading {cfg.dataset} with '{cfg.split}' split ...")
    splits = load_splits(cfg)
    for k, v in splits.items():
        print(f"    {k:5s}: {len(v):>7,} pairs")

    # Molecules are featurised once across all splits, not per pair: a drug appears
    # in hundreds of pairs, and RDKit parsing dominates preparation time.
    all_smiles: List[str] = []
    drug_smiles: Dict[str, str] = {}
    for df in splits.values():
        for a, b, sa, sb in zip(df.Drug1_ID, df.Drug2_ID, df.Drug1, df.Drug2):
            drug_smiles.setdefault(a, sa)
            drug_smiles.setdefault(b, sb)
            all_smiles.append(sa)
            all_smiles.append(sb)
    graphs = featurize_smiles_dict(all_smiles, max_atoms=cfg.max_atoms)

    # Drop pairs whose molecules failed to featurise.
    for k, df in splits.items():
        ok = df.Drug1.isin(graphs) & df.Drug2.isin(graphs)
        if (~ok).any():
            print(f"    {k}: dropping {int((~ok).sum())} pairs with unusable molecules")
        splits[k] = df[ok].reset_index(drop=True)

    # The raw labels are remapped to 0..C-1 because the loss and the probability
    # matrix are indexed by position; a gap in the raw numbering would leave dead
    # output columns. inv_label_map carries the original ids back for reporting.
    labels = sorted(pd.concat([df.Y for df in splits.values()]).unique())
    label_map = {int(raw): i for i, raw in enumerate(labels)}
    inv_label_map = {i: int(raw) for raw, i in label_map.items()}
    for k, df in splits.items():
        df["y"] = df.Y.map(label_map).astype(int)

    num_classes = len(label_map)
    counts = np.bincount(splits["train"].y.values, minlength=num_classes)
    train_drugs = set(splits["train"].Drug1_ID) | set(splits["train"].Drug2_ID)

    print(f"    {num_classes} interaction classes | {len(drug_smiles)} drugs "
          f"| {len(train_drugs)} seen in training")

    data = DDIData(
        splits=splits, graphs=graphs, inv_label_map=inv_label_map,
        num_classes=num_classes, train_drugs=train_drugs, drug_smiles=drug_smiles,
        class_counts=counts,
    )
    if cache:
        with open(cache_path, "wb") as fh:
            pickle.dump(data, fh)
    return data


# ---------------------------------------------------------------------------
# Pair dataset / batching
# ---------------------------------------------------------------------------
class PairDataset(Dataset):
    """Serve (graph_a, graph_b, label) triples for a split.

    Args:
        df (pd.DataFrame): Pairs with SMILES columns and the mapped label `y`.
        graphs (Dict[str, Data]): SMILES to graph, shared by reference so the
            same molecule is not duplicated once per pair it appears in.
    """

    def __init__(self, df: pd.DataFrame, graphs: Dict[str, Data]):
        self.s1 = df.Drug1.tolist()
        self.s2 = df.Drug2.tolist()
        self.y = df.y.to_numpy()
        self.graphs = graphs

    def __len__(self) -> int:
        """Number of pairs in the split."""
        return len(self.y)

    def __getitem__(self, idx: int):
        """Return the two graphs and the label for one pair."""
        return self.graphs[self.s1[idx]], self.graphs[self.s2[idx]], int(self.y[idx])


def pair_collate(items):
    """Collate one batch of pairs into two PyG batches and a label tensor.

    Args:
        items: Sequence of (graph_a, graph_b, label) from `PairDataset`.

    Returns:
        Tuple[Batch, Batch, torch.Tensor]: The two sides are batched separately
            and stay index-aligned, which is what lets the shared encoder run
            once per side instead of once per molecule.
    """
    g1, g2, y = zip(*items)
    return Batch.from_data_list(list(g1)), Batch.from_data_list(list(g2)), torch.tensor(y)


def make_loader(
    df: pd.DataFrame, graphs: Dict[str, Data], cfg: Config, shuffle: bool
) -> DataLoader:
    """Build a DataLoader over one split's pairs.

    Args:
        df (pd.DataFrame): The split's pairs.
        graphs (Dict[str, Data]): SMILES to graph, shared across all loaders.
        cfg (Config): Supplies batch size, worker count and device.
        shuffle (bool): True for training, False for validation and test, where
            the row order must match the saved probability matrix.

    Returns:
        DataLoader: Yields (batch_a, batch_b, labels).
    """
    return DataLoader(
        PairDataset(df, graphs),
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        collate_fn=pair_collate,
        num_workers=cfg.num_workers,
        # Graph batching is pure Python, so workers keep the GPU fed; keeping them
        # alive avoids re-spawning the pool every epoch.
        persistent_workers=(cfg.num_workers > 0),
        prefetch_factor=(4 if cfg.num_workers > 0 else None),
        pin_memory=(cfg.device == "cuda"),
        # a trailing batch of size 1 would break BatchNorm during training
        drop_last=shuffle,
    )


# ---------------------------------------------------------------------------
# Class weights for the 86-way imbalance
# ---------------------------------------------------------------------------
def class_weights(counts: np.ndarray, scheme: str) -> Optional[torch.Tensor]:
    """Turn training-set class counts into cross-entropy weights.

    Args:
        counts (np.ndarray): Training support per class, length num_classes.
        scheme (str): "none" for unweighted, "inv" for 1/count, or "inv_sqrt" for
            1/sqrt(count). The reported runs use inv_sqrt: the head class has
            roughly 1,800x the support of the rarest, and full inverse weighting
            at that ratio makes the rare classes dominate the gradient.

    Returns:
        Optional[torch.Tensor]: Weights of length num_classes, or None when the
            scheme is "none".
    """
    if scheme == "none":
        return None
    safe = np.maximum(counts, 1).astype(np.float64)
    w = 1.0 / np.sqrt(safe) if scheme == "inv_sqrt" else 1.0 / safe
    w = w / w.mean()                     # keep the loss on a comparable scale
    w[counts == 0] = 0.0                 # classes absent from train contribute nothing
    return torch.tensor(w, dtype=torch.float)


# ---------------------------------------------------------------------------
# Unseen-drug bookkeeping (used by the zero-shot analysis)
# ---------------------------------------------------------------------------
def annotate_unseen(df: pd.DataFrame, train_drugs: set) -> pd.DataFrame:
    """Label each test pair by how many of its drugs the model never trained on.

    Args:
        df (pd.DataFrame): Test pairs with `Drug1_ID` and `Drug2_ID`.
        train_drugs (set): DrugBank ids present anywhere in the training split.

    Returns:
        pd.DataFrame: Copy of `df` with `n_unseen` (0/1/2) and a readable
            `stratum`. This is the zero-shot axis of the results: performance is
            reported per stratum, so a drop from "both seen" to "both unseen"
            measures what the model loses with no interaction history at all.
    """
    df = df.copy()
    u1 = ~df.Drug1_ID.isin(train_drugs)
    u2 = ~df.Drug2_ID.isin(train_drugs)
    df["n_unseen"] = u1.astype(int) + u2.astype(int)
    df["stratum"] = df.n_unseen.map(
        {0: "both seen", 1: "one unseen", 2: "both unseen"}
    )
    return df
