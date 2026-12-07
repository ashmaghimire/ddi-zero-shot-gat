"""Random Forest on Morgan fingerprints -- the non-deep baseline.

Each pair is represented by concatenating the two drugs' 2048-bit Morgan
fingerprints (4096 features). This is the classical, hand-crafted molecular
representation the GAT has to beat in the cold-start setting.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from .config import Config
from .data import DDIData
from .evaluate import compute_metrics, format_metrics
from .featurize import fingerprint_dict


def pair_matrix(df: pd.DataFrame, fps: Dict[str, np.ndarray]) -> np.ndarray:
    """Build the feature matrix for a set of drug pairs.

    Args:
        df (pd.DataFrame): Pairs with `Drug1` and `Drug2` SMILES columns.
        fps (Dict[str, np.ndarray]): SMILES to Morgan fingerprint.

    Returns:
        np.ndarray: uint8 matrix of shape (len(df), 2 * fp_bits), each row holding
            the first drug's fingerprint followed by the second's.
    """
    a = np.stack([fps[s] for s in df.Drug1])
    b = np.stack([fps[s] for s in df.Drug2])
    # Concatenation is order-sensitive, which the task requires: the interaction
    # labels are directional, so (A,B) and (B,A) are genuinely different rows.
    return np.concatenate([a, b], axis=1).astype(np.uint8)


def run_baseline(
    data: DDIData, cfg: Config, verbose: bool = True
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Fit the Random Forest baseline and score it on the test split.

    Args:
        data (DDIData): Prepared dataset for this run's split.
        cfg (Config): Run configuration; supplies the fingerprint, forest and
            subsampling settings, and the output directory.
        verbose (bool): Print progress and the test metrics.

    Returns:
        Tuple[np.ndarray, np.ndarray, Dict[str, float]]: Test labels, predicted
            probabilities over the full label space, and the metrics. The same
            three artefacts the GAT path saves, so both are compared identically.
    """
    cfg.ensure_dirs()
    # Save the config so the run is self-describing, as the GAT runs are.
    cfg.save()
    if verbose:
        print(f"  Morgan fingerprints: {cfg.fp_bits} bits, radius {cfg.fp_radius}")

    all_smiles = sorted({s for df in data.splits.values() for s in (*df.Drug1, *df.Drug2)})
    fps = fingerprint_dict(all_smiles, n_bits=cfg.fp_bits, radius=cfg.fp_radius)

    train_df = data.splits["train"]
    if cfg.rf_max_train is not None and len(train_df) > cfg.rf_max_train:
        # Stratified subsample that keeps every interaction type represented.
        share = cfg.rf_max_train / len(train_df)
        sampled = train_df.groupby("y", group_keys=False).sample(
            frac=share, random_state=cfg.seed)
        missing = set(train_df.y.unique()) - set(sampled.y.unique())
        if missing:   # rare classes rounded away: keep one pair each
            extra = train_df[train_df.y.isin(missing)].groupby("y", group_keys=False).head(1)
            sampled = pd.concat([sampled, extra])
        train_df = sampled.reset_index(drop=True)
        if verbose:
            print(f"  RF trained on a stratified {len(train_df):,}-pair subsample")

    X_train, y_train = pair_matrix(train_df, fps), train_df.y.to_numpy()
    X_test, y_test = pair_matrix(data.splits["test"], fps), data.splits["test"].y.to_numpy()

    rf = RandomForestClassifier(
        n_estimators=cfg.rf_trees,
        max_depth=cfg.rf_max_depth,
        class_weight="balanced_subsample",   # mirrors the GAT's class weighting
        n_jobs=-1,
        random_state=cfg.seed,
        min_samples_leaf=1,
    )
    if verbose:
        print(f"  fitting RandomForest ({cfg.rf_trees} trees) on {X_train.shape} ...")
    rf.fit(X_train, y_train)

    # The forest only knows the classes present in its training subsample, so its
    # probability columns are scattered back into the full label space. Indexing by
    # position instead would silently shift every class after the first gap.
    probs = np.zeros((len(y_test), data.num_classes), dtype=np.float32)
    probs[:, rf.classes_] = rf.predict_proba(X_test)

    metrics = compute_metrics(y_test, probs, data.num_classes)
    if verbose:
        print(format_metrics(metrics, f"TEST ({cfg.run_name})"))

    np.save(os.path.join(cfg.run_dir, "test_probs.npy"), probs)
    np.save(os.path.join(cfg.run_dir, "test_labels.npy"), y_test)
    with open(os.path.join(cfg.run_dir, "test_metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)
    return y_test, probs, metrics
