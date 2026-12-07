"""Training / inference loop for the Siamese GAT."""
from __future__ import annotations

import json
import os
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import Config, set_seed
from .data import DDIData, class_weights, make_loader
from .evaluate import compute_metrics, format_metrics
from .models import SiameseGAT, build_model


@torch.no_grad()
def predict(model: SiameseGAT, loader: DataLoader, cfg: Config) -> Tuple[np.ndarray, np.ndarray]:
    """Score every pair in a loader.

    Args:
        model (SiameseGAT): Model to run, switched to eval mode here.
        loader (DataLoader): Yields (graph_a, graph_b, label) batches.
        cfg (Config): Supplies the device.

    Returns:
        Tuple[np.ndarray, np.ndarray]: True labels and float32 probabilities.
    """
    model.eval()
    ys, ps = [], []
    for ga, gb, y in loader:
        ga, gb = ga.to(cfg.device), gb.to(cfg.device)
        logits = model(ga, gb)
        # Softmax is applied here rather than in the model, because the training
        # loss expects raw logits and would double-normalise otherwise.
        ps.append(torch.softmax(logits, dim=-1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps).astype(np.float32)


def train_model(
    data: DDIData, cfg: Config, verbose: bool = True
) -> Tuple[SiameseGAT, Dict]:
    """Train the Siamese GAT, keeping the best epoch by validation macro F1.

    Args:
        data (DDIData): Prepared dataset for this run's split.
        cfg (Config): Run configuration; supplies the optimiser, schedule, epoch
            budget, patience and output directory.
        verbose (bool): Print per-epoch progress.

    Returns:
        Tuple[SiameseGAT, Dict]: The model with its best checkpoint restored, and
            the training history with the best epoch and its validation macro F1.
    """
    set_seed(cfg.seed)
    cfg.ensure_dirs()
    cfg.save()

    train_loader = make_loader(data.splits["train"], data.graphs, cfg, shuffle=True)
    valid_loader = make_loader(data.splits["valid"], data.graphs, cfg, shuffle=False)

    model = build_model(data.node_dim, data.edge_dim, data.num_classes, cfg)
    weights = class_weights(data.class_counts, cfg.class_weighting)
    criterion = nn.CrossEntropyLoss(
        weight=None if weights is None else weights.to(cfg.device),
        label_smoothing=cfg.label_smoothing,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    # Scheduled on validation macro F1, not loss: with 86 imbalanced classes the
    # loss keeps falling while rare-class performance has already stalled, so mode
    # is "max" and the metric is the one the model is actually selected on.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    ckpt_path = os.path.join(cfg.run_dir, "best_model.pt")
    history, best_f1, best_epoch, since_improve = [], -1.0, -1, 0

    if verbose:
        print(f"  training: {cfg.describe()}")

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0, total_loss, n_seen = time.time(), 0.0, 0
        for ga, gb, y in train_loader:
            ga, gb, y = ga.to(cfg.device), gb.to(cfg.device), y.to(cfg.device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(ga, gb), y)
            loss.backward()
            # Clipping guards the rare classes: their inverse-sqrt weights make the
            # occasional batch produce a gradient large enough to destabilise training.
            if cfg.grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            total_loss += loss.item() * y.size(0)
            n_seen += y.size(0)

        y_val, p_val = predict(model, valid_loader, cfg)
        val = compute_metrics(y_val, p_val, data.num_classes)
        scheduler.step(val["macro_f1"])

        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(n_seen, 1),
            "lr": optimizer.param_groups[0]["lr"],
            "secs": time.time() - t0,
            **{f"val_{k}": v for k, v in val.items()},
        }
        history.append(row)
        if verbose:
            print(
                f"    epoch {epoch:>3d} | loss {row['train_loss']:.4f} | "
                f"val macroF1 {val['macro_f1']:.4f} | val acc {val['accuracy']:.4f} | "
                f"{row['secs']:.0f}s"
            )

        # Selection is on macro F1 so the kept epoch is the one that handled rare
        # types best, not the one with the lowest loss on the head classes.
        if val["macro_f1"] > best_f1:
            best_f1, best_epoch, since_improve = val["macro_f1"], epoch, 0
            torch.save({"state_dict": model.state_dict(), "epoch": epoch}, ckpt_path)
        else:
            since_improve += 1
            if since_improve >= cfg.patience:
                if verbose:
                    print(f"    early stopping at epoch {epoch} (best epoch {best_epoch})")
                break

    # Restore the best epoch, so the reported model is never whatever the final
    # epoch happened to leave behind.
    model.load_state_dict(torch.load(ckpt_path, map_location=cfg.device)["state_dict"])
    with open(os.path.join(cfg.run_dir, "history.json"), "w") as fh:
        json.dump(history, fh, indent=2)
    if verbose:
        print(f"  restored best checkpoint (epoch {best_epoch}, val macro F1 {best_f1:.4f})")
    return model, {"history": history, "best_epoch": best_epoch, "best_val_macro_f1": best_f1}


def evaluate_on_test(
    model: SiameseGAT, data: DDIData, cfg: Config, verbose: bool = True
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Score the test split and save the predictions beside the run.

    Args:
        model (SiameseGAT): Trained model, best checkpoint already restored.
        data (DDIData): Prepared dataset for this run's split.
        cfg (Config): Run configuration, including the output directory.
        verbose (bool): Print the metric block.

    Returns:
        Tuple[np.ndarray, np.ndarray, Dict[str, float]]: Test labels, predicted
            probabilities and the metrics, all three also written to disk so the
            analysis can be rebuilt later without retraining.
    """
    test_loader = make_loader(data.splits["test"], data.graphs, cfg, shuffle=False)
    y, p = predict(model, test_loader, cfg)
    metrics = compute_metrics(y, p, data.num_classes)
    if verbose:
        print(format_metrics(metrics, f"TEST ({cfg.run_name})"))
    np.save(os.path.join(cfg.run_dir, "test_probs.npy"), p)
    np.save(os.path.join(cfg.run_dir, "test_labels.npy"), y)
    with open(os.path.join(cfg.run_dir, "test_metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)
    return y, p, metrics
