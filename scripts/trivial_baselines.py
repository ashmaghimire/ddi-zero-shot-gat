"""Trivial reference points, so the reported metrics can be read in scale.

    python scripts/trivial_baselines.py [run_dir]

Two predictors that ignore the molecules entirely:
  * majority class  -- always predict the most frequent TRAINING class
  * uniform random   -- a random score for every class (seeded)

Both are scored with the project's own `compute_metrics`, on the same saved
test labels the model was scored on, so the numbers are directly comparable.
Writes <run_dir>/trivial_baseline_metrics.csv.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from ddi.config import Config              # noqa: E402
from ddi.data import prepare_data          # noqa: E402
from ddi.evaluate import compute_metrics    # noqa: E402

SEED = 42                                   # the project's seed, for the random predictor


def main(run_dir: str = "results/gat_cold") -> None:
    split = "random" if run_dir.rstrip("/").endswith("random") else "cold"
    cfg = Config(split=split)
    data = prepare_data(cfg, cache=True)
    num_classes = data.num_classes

    y_true = np.load(os.path.join(run_dir, "test_labels.npy"))

    # Majority class is taken from TRAINING counts, not from the test set: a
    # predictor is not allowed to look at the labels it is being graded on.
    majority = int(np.argmax(data.class_counts))

    # One-hot "probabilities", so the pipeline's own metric code applies.
    probs_maj = np.zeros((len(y_true), num_classes), dtype=np.float32)
    probs_maj[:, majority] = 1.0

    rng = np.random.RandomState(SEED)
    probs_rand = rng.dirichlet(np.ones(num_classes), size=len(y_true)).astype(np.float32)

    rows = []
    for name, probs in (("majority_class", probs_maj), ("uniform_random", probs_rand)):
        m = compute_metrics(y_true, probs, num_classes)
        m["method"] = name
        rows.append(m)

    table = pd.DataFrame(rows).set_index("method")
    keep = ["n", "accuracy", "macro_f1", "macro_precision",
            "macro_recall", "macro_auprc"]
    print(f"\nrun_dir = {run_dir} | split = {split} | "
          f"majority training class = index {majority} "
          f"({data.class_counts[majority]:,} train pairs)")
    print(table[keep].to_string(float_format=lambda v: f"{v:.4f}"))

    out = os.path.join(run_dir, "trivial_baseline_metrics.csv")
    table.to_csv(out)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/gat_cold")
