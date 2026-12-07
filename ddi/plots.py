"""Figures for the report.

Colour use follows one rule per job: a fixed categorical order for model
identity (never cycled), and a single-hue light->dark ramp for the ordered
rarity tiers, which encode magnitude. No dual axes anywhere; every multi-series
figure carries a legend so identity is never colour-alone.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

# Validated categorical order (light mode) -- assigned in fixed slot order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]

INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"


def _style(ax, title: str = "", xlabel: str = "", ylabel: str = ""):
    """Apply the shared figure styling to one axes.

    Args:
        ax: Matplotlib axes to style in place.
        title (str): Axes title, left-aligned.
        xlabel (str): X-axis label.
        ylabel (str): Y-axis label.

    Returns:
        The same axes, so calls can be chained.
    """
    ax.set_facecolor("white")
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
        ax.spines[side].set_linewidth(1.0)
    if title:
        ax.set_title(title, color=INK, fontsize=12, loc="left", pad=12)
    ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    ax.set_ylabel(ylabel, color=INK2, fontsize=10)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    return ax


def _save(fig, path: str):
    """Write a figure to disk and close it.

    Args:
        fig: The figure to save; closed afterwards so a long report run does not
            accumulate open figures.
        path (str): Destination PNG; parent directories are created.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"    figure -> {path}")


# ---------------------------------------------------------------------------
def plot_training_curves(history: List[dict], path: str):
    """Plot training loss and validation performance over epochs.

    Args:
        history (List[dict]): Per-epoch rows from `train_model`; an empty list
            means the run was a baseline, so nothing is drawn.
        path (str): Destination PNG.
    """
    if not history:
        return
    h = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    _style(axes[0], "Training loss", "epoch", "cross-entropy")
    axes[0].plot(h.epoch, h.train_loss, color=SERIES[0], linewidth=2)
    _style(axes[1], "Validation performance", "epoch", "score")
    axes[1].plot(h.epoch, h.val_macro_f1, color=SERIES[0], linewidth=2, label="macro F1")
    axes[1].plot(h.epoch, h.val_accuracy, color=SERIES[1], linewidth=2, label="accuracy")
    axes[1].legend(frameon=False, labelcolor=INK2, fontsize=9)
    _save(fig, path)


def plot_epoch_budget(histories: Dict[str, List[dict]], path: str):
    """Compare training budgets to show where validation performance stopped rising.

    The convergence claim is otherwise only a pair of numbers in the report: this
    draws the two runs on one pair of axes so the plateau is visible. Training loss
    is shown beside validation macro F1 because the two diverge — the network keeps
    fitting the training set after validation has stalled, which is what rules out
    "undertrained" as the explanation for the gap to the baseline.

    Args:
        histories (Dict[str, List[dict]]): Run label to its per-epoch rows, as
            saved in each run's `history.json`. Drawn in insertion order, so the
            run named first keeps the first series colour.
        path (str): Destination PNG.
    """
    histories = {k: v for k, v in histories.items() if v}
    if not histories:
        return

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    _style(axes[0], "Validation macro F1 by epoch budget", "epoch", "val macro F1")
    _style(axes[1], "Training loss by epoch budget", "epoch", "cross-entropy")

    peaks = []
    for i, (label, rows) in enumerate(histories.items()):
        h = pd.DataFrame(rows)
        colour = SERIES[i % len(SERIES)]
        axes[0].plot(h.epoch, h.val_macro_f1, color=colour, linewidth=2, label=label)
        axes[1].plot(h.epoch, h.train_loss, color=colour, linewidth=2, label=label)

        best = h.loc[h.val_macro_f1.idxmax()]
        peaks.append(int(best.epoch))
        # Mark the epoch whose checkpoint was restored, since that is the model
        # the reported test metrics come from, not the last epoch run.
        axes[0].scatter([best.epoch], [best.val_macro_f1], s=36, color=colour,
                        zorder=3, edgecolor="white", linewidth=1.2)
        # Both runs can peak on the same epoch, so the labels are pushed to
        # opposite sides of the marker rather than written on top of each other.
        dx, dy = (-96, 4) if i % 2 == 0 else (10, -6)
        axes[0].annotate(f"best: epoch {int(best.epoch)}, {best.val_macro_f1:.4f}",
                         (best.epoch, best.val_macro_f1),
                         textcoords="offset points", xytext=(dx, dy),
                         color=colour, fontsize=8)

    # One rule marks the plateau when every run peaked on the same epoch; the
    # shading carries the claim, so the label sits clear of the curves.
    if len(set(peaks)) == 1:
        last = max(max(r["epoch"] for r in rows) for rows in histories.values())
        axes[0].axvline(peaks[0], color=BASELINE, linestyle="--", linewidth=1.2,
                        zorder=1)
        if last > peaks[0]:
            axes[0].axvspan(peaks[0], last, color=GRID, alpha=0.6, zorder=0)
        axes[0].annotate(f"no improvement after epoch {peaks[0]}",
                         xy=(peaks[0], 0.04), xycoords=("data", "axes fraction"),
                         textcoords="offset points", xytext=(6, 0),
                         color=INK2, fontsize=8)

    axes[0].legend(frameon=False, labelcolor=INK2, fontsize=9, loc="lower right",
                   bbox_to_anchor=(1.0, 0.12))
    axes[1].legend(frameon=False, labelcolor=INK2, fontsize=9, loc="upper right")
    _save(fig, path)


def plot_epoch_budget_from_runs(
        reported_dir: str = "results/gat_cold",
        convergence_dir: str = "results_e100/gat_cold",
        path: str = "results/figures/epoch_budget.png") -> str | None:
    """Draw the epoch-budget comparison from two run directories on disk.

    The longer-budget rerun lives outside the main results tree, so this reads
    both runs' saved history rather than taking them from a pipeline in memory:
    the figure can then be rebuilt without retraining either run.

    Args:
        reported_dir (str): Run directory of the budget the report uses.
        convergence_dir (str): Run directory of the longer-budget rerun.
        path (str): Destination PNG.

    Returns:
        str | None: The path written, or None if either run's `history.json` is
            missing, which is the case on a fresh clone.
    """
    def _load(run_dir: str):
        hist = os.path.join(run_dir, "history.json")
        cfg = os.path.join(run_dir, "config.json")
        if not (os.path.exists(hist) and os.path.exists(cfg)):
            return None, None
        with open(hist) as fh:
            rows = json.load(fh)
        with open(cfg) as fh:
            return rows, json.load(fh)["epochs"]

    short_rows, short_cap = _load(reported_dir)
    long_rows, long_cap = _load(convergence_dir)
    if not short_rows or not long_rows:
        print(f"    skipping {path}: need history.json in both "
              f"{reported_dir} and {convergence_dir}")
        return None

    plot_epoch_budget(
        {f"{short_cap}-epoch cap (reported run)": short_rows,
         f"{long_cap}-epoch cap (convergence check)": long_rows},
        path)
    return path


def plot_model_comparison(metrics: Dict[str, Dict[str, float]], path: str,
                          title: str = "Model comparison across runs"):
    """Plot the headline metrics for every run as grouped bars.

    Args:
        metrics (Dict[str, Dict[str, float]]): Run name to its test metrics.
        path (str): Destination PNG.
        title (str): Figure title.

    Note:
        Colours are taken from `SERIES` in insertion order, so a run keeps the
        same colour in every figure of the report.
    """
    keys = ["accuracy", "macro_f1", "macro_precision",
            "macro_recall", "macro_auprc"]
    labels = ["Accuracy", "Macro F1", "Macro P", "Macro R", "Macro AUPRC"]
    models = list(metrics.keys())
    x = np.arange(len(keys))
    width = 0.8 / max(len(models), 1)
    # Four series put bars close together, so value labels need a smaller face.
    fontsize = 7.5 if len(models) <= 3 else 6.4

    fig, ax = plt.subplots(figsize=(10, 4.8))
    _style(ax, title, "", "score")
    for i, m in enumerate(models):
        vals = [metrics[m].get(k, np.nan) for k in keys]
        pos = x - 0.4 + width * (i + 0.5)
        bars = ax.bar(pos, vals, width * 0.88, label=m, color=SERIES[i % len(SERIES)],
                      zorder=3, linewidth=0)
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=fontsize, color=INK2)
    ax.set_xticks(x, labels)
    # Headroom for the value labels, which sit above bars that may reach 1.0.
    top = np.nanmax([metrics[m].get(k, 0) for m in models for k in keys])
    ax.set_ylim(0, max(0.3, top * 1.10))
    # Legend below the axes: inside it covers the tallest bars, above it hits the title.
    ax.legend(frameon=False, labelcolor=INK2, fontsize=9,
              ncol=min(len(models), 4), loc="upper center",
              bbox_to_anchor=(0.5, -0.09), borderaxespad=0)
    _save(fig, path)


def _interp_pr(y_binary: np.ndarray, scores: np.ndarray,
               grid: np.ndarray) -> np.ndarray:
    """Resample one precision-recall curve onto a shared recall grid.

    Args:
        y_binary (np.ndarray): 1 where the class is the true label, else 0.
        scores (np.ndarray): Predicted probability for that class.
        grid (np.ndarray): Ascending recall values to evaluate precision at.

    Returns:
        np.ndarray: Precision at each grid point, same length as `grid`.
    """
    precision, recall, _ = precision_recall_curve(y_binary, scores)
    # precision_recall_curve returns recall descending; np.interp needs it
    # ascending, so both arrays are reversed together.
    return np.interp(grid, recall[::-1], precision[::-1])


def plot_pr_curves(predictions: Dict[str, Tuple[np.ndarray, np.ndarray]],
                   path: str, grid_points: int = 201):
    """Plot the macro-averaged precision-recall curve for every run.

    Args:
        predictions (Dict[str, Tuple[np.ndarray, np.ndarray]]): Run name to its
            `(test_labels, test_probs)` pair, as saved by each run. The label
            space is read from the probability matrix's width.
        path (str): Destination PNG.
        grid_points (int): Recall values the curves are resampled onto, which
            caps the vertex count of a figure built from millions of decisions.

    Note:
        The curve averages the per-class curves, while the macro AUPRC in the
        legend is the mean of the per-class areas that `evaluate.py` reports.
        The two agree closely but are not the same arithmetic, so the legend
        carries the reported metric rather than the drawn curve's area. Classes
        with no test positives are excluded from both, matching `macro_auprc`.
        Micro averaging is not shown: this project dropped micro AUPRC, because
        pooling all 86 decisions lets the 3 head classes carry the score.
    """
    grid = np.linspace(0.0, 1.0, grid_points)
    num_classes = next(iter(predictions.values()))[1].shape[1]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    _style(ax, "Macro AUPRC on held out pairs", "recall", "precision")

    prevalence = []
    for i, (name, (y, probs)) in enumerate(predictions.items()):
        # One curve per class, averaged, so the 30 rare types count as much as
        # the 3 head types that hold 63% of the test pairs.
        curves, areas = [], []
        for c in range(num_classes):
            pos = (y == c)
            if pos.sum() == 0:
                continue
            curves.append(_interp_pr(pos.astype(np.int8), probs[:, c], grid))
            areas.append(average_precision_score(pos.astype(np.int8), probs[:, c]))
            prevalence.append(pos.mean())
        ax.plot(grid, np.mean(curves, axis=0), color=SERIES[i % len(SERIES)],
                linewidth=2, zorder=3,
                label=f"{name}  macro AUPRC {np.mean(areas):.3f}")

    # One shared chance line: the per-class rates differ only by which classes a
    # split contains, so four near-identical lines would add nothing.
    level = float(np.mean(prevalence))
    ax.axhline(level, color=BASELINE, linestyle=(0, (4, 3)), linewidth=1.2,
               zorder=2, label=f"chance ({level:.3f})")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.02, 1.03)
    ax.legend(frameon=False, labelcolor=INK2, fontsize=8.5, loc="lower left")
    _save(fig, path)


def plot_rarity_tiers(tier_dfs: Dict[str, pd.DataFrame], path: str,
                      metric: str = "macro_f1"):
    """Plot performance by interaction-class rarity, one bar group per tier.

    Args:
        tier_dfs (Dict[str, pd.DataFrame]): Run name to its per-tier table from
            `rare_class_analysis`; every run must list the same tiers.
        path (str): Destination PNG.
        metric (str): Column to plot, "macro_f1" in the report.
    """
    models = list(tier_dfs.keys())
    tiers = list(tier_dfs[models[0]].tier)
    x = np.arange(len(tiers))
    width = 0.8 / max(len(models), 1)

    # Read every value up front: the y limit and which labels to draw both
    # depend on the whole grid, not on one series at a time.
    grid = np.vstack([tier_dfs[m].set_index("tier").reindex(tiers)[metric]
                      .to_numpy(dtype=float) for m in models])
    all_zero = np.all(np.nan_to_num(grid) <= 0.005, axis=0)
    top = float(np.nanmax(grid)) if np.isfinite(grid).any() else 1.0

    fig, ax = plt.subplots(figsize=(10, 4.6))
    _style(ax, f"Performance by interaction-class rarity ({metric.replace('_', ' ')})",
           "training support tier", metric.replace("_", " "))
    # Headroom so the value labels clear the tallest bar and the frame.
    ax.set_ylim(0, max(0.2, top * 1.16))

    for i, m in enumerate(models):
        bars = ax.bar(x - 0.4 + width * (i + 0.5), grid[i], width * 0.9,
                      label=m, color=SERIES[i % len(SERIES)], zorder=3, linewidth=0)
        for j, (b, v) in enumerate(zip(bars, grid[i])):
            # A tier where every model scores zero would stack four "0.00"
            # labels on four touching bars; it gets one shared note instead.
            if np.isnan(v) or all_zero[j]:
                continue
            ax.text(b.get_x() + b.get_width() / 2, v + top * 0.022, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=7.5, color=INK2)
    for j in np.flatnonzero(all_zero):
        # Only the cold split has an unseen_in_train tier, and there the zero is
        # a property of the split rather than a score any model could improve.
        # Kept to two short lines so it stays inside its own group's width.
        note = ("zero by\nconstruction"
                if tiers[j] == "unseen_in_train" else "zero for\nevery model")
        ax.text(j, ax.get_ylim()[1] * 0.02, note, ha="center",
                va="bottom", fontsize=8.5, style="italic", color=INK2,
                linespacing=1.3)

    counts = tier_dfs[models[0]].set_index("tier").reindex(tiers)
    ax.set_xticks(x, [f"{t.replace('_', ' ')}\n({int(c)} classes)"
                      for t, c in zip(tiers, counts.n_classes)])
    # Legend below the axis label: inside it covers the tallest bars, above it
    # collides with the title.
    ax.legend(frameon=False, labelcolor=INK2, fontsize=9,
              ncol=min(len(models), 4), loc="upper center",
              bbox_to_anchor=(0.5, -0.22), borderaxespad=0)
    _save(fig, path)


def plot_unseen_strata(stratum_dfs: Dict[str, pd.DataFrame], path: str):
    """Plot accuracy and macro F1 by how many drugs in the pair were never seen.

    Args:
        stratum_dfs (Dict[str, pd.DataFrame]): Run name to its per-stratum table
            from `unseen_drug_analysis`.
        path (str): Destination PNG.

    Note:
        Strata absent from every run are dropped, so the random-split figure
        shows only "both seen" instead of two empty groups.
    """
    models = list(stratum_dfs.keys())
    order = ["both seen", "one unseen", "both unseen"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, name in zip(axes, ["accuracy", "macro_f1"],
                                ["Accuracy", "Macro F1"]):
        _style(ax, name, "", name)
        present = [s for s in order
                   if any(s in set(stratum_dfs[m].stratum) for m in models)]
        x = np.arange(len(present))
        width = 0.8 / max(len(models), 1)
        for i, m in enumerate(models):
            df = stratum_dfs[m].set_index("stratum").reindex(present)
            bars = ax.bar(x - 0.4 + width * (i + 0.5), df[metric], width * 0.92,
                          label=m, color=SERIES[i % len(SERIES)], zorder=3, linewidth=0)
            for b, v in zip(bars, df[metric]):
                if not np.isnan(v):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.2f}",
                            ha="center", va="bottom", fontsize=7.5, color=INK2)
        ax.set_xticks(x, present)
        # Headroom so the value label on the tallest bar clears the frame.
        tallest = np.nanmax([stratum_dfs[m].set_index("stratum")
                             .reindex(present)[metric].max() for m in models])
        ax.set_ylim(0, max(0.2, float(tallest) * 1.12))
    # One legend under both panels: inside the left axes it covered its own
    # tallest bar.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, labelcolor=INK2, fontsize=9,
               ncol=len(models), loc="upper center", bbox_to_anchor=(0.5, 0.04))
    fig.suptitle("Zero-shot difficulty: number of unseen drugs in the pair",
                 color=INK, fontsize=12, x=0.02, ha="left")
    _save(fig, path)


def plot_novelty_bins(novelty_dfs: Dict[str, pd.DataFrame], path: str):
    """Plot accuracy against structural distance from the training set.

    Args:
        novelty_dfs (Dict[str, pd.DataFrame]): Run name to its Tanimoto-novelty
            table; runs with no unseen drugs contribute nothing and the figure is
            skipped entirely when none has any.
        path (str): Destination PNG.
    """
    models = [m for m in novelty_dfs if len(novelty_dfs[m])]
    if not models:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4))
    _style(ax, "Accuracy vs structural similarity of the novel drug to training set",
           "max Tanimoto similarity to any training drug", "Accuracy")
    for i, m in enumerate(models):
        df = novelty_dfs[m].sort_values("mean_similarity")
        ax.plot(df.mean_similarity, df.accuracy, marker="o", markersize=8,
                linewidth=2, color=SERIES[i % len(SERIES)], label=m,
                markeredgecolor="white", markeredgewidth=1.5)
    ax.legend(frameon=False, labelcolor=INK2, fontsize=9)
    _save(fig, path)


if __name__ == "__main__":
    # The epoch-budget figure is the one plot drawn from two separate run
    # directories rather than from a pipeline run, so it is reachable on its own:
    #     python ddi/plots.py
    import argparse

    p = argparse.ArgumentParser(description=plot_epoch_budget_from_runs.__doc__)
    p.add_argument("--reported-dir", default="results/gat_cold")
    p.add_argument("--convergence-dir", default="results_e100/gat_cold")
    p.add_argument("--out", default="results/figures/epoch_budget.png")
    a = p.parse_args()
    plot_epoch_budget_from_runs(a.reported_dir, a.convergence_dir, a.out)


