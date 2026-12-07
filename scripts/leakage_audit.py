"""Audit both splits for the ways a DDI pipeline can leak.

    python scripts/leakage_audit.py

Reruns the project's own `prepare_data`, so it audits exactly the pairs the
models were trained and scored on -- including the drop of pairs whose
molecules could not be featurised, so the counts match the reported metrics.
Checks drug disjointness, the both-drugs-seen leak that a column-wise cold
split suffers from, identical and mirrored duplicate pairs across splits, and
whether mirrored duplicates carry the same label.
Writes results/leakage_audit.csv and prints the same table.
"""
from __future__ import annotations

import os
import sys

import pandas as pd

# Importable and runnable from anywhere: the project root is this file's parent.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)                       # Config's data_dir/out_dir are relative

from ddi.config import Config        # noqa: E402
from ddi.data import prepare_data    # noqa: E402


def drugs_of(df: pd.DataFrame) -> set:
    return set(df.Drug1_ID) | set(df.Drug2_ID)


def ordered(df: pd.DataFrame) -> set:
    """Each pair as stored, so (A,B) and (B,A) are different."""
    return set(zip(df.Drug1_ID, df.Drug2_ID))


def unordered(df: pd.DataFrame) -> set:
    """Each pair as a frozenset, so (A,B) and (B,A) collide."""
    return {frozenset((a, b)) for a, b in zip(df.Drug1_ID, df.Drug2_ID)}


def labels_by_unordered(df: pd.DataFrame) -> dict:
    """Unordered pair -> the set of interaction labels recorded for it."""
    out: dict = {}
    for a, b, y in zip(df.Drug1_ID, df.Drug2_ID, df.Y):
        out.setdefault(frozenset((a, b)), set()).add(int(y))
    return out


def audit(split: str) -> dict:
    data = prepare_data(Config(split=split), cache=True)
    tr, va, te = (data.splits[k] for k in ("train", "valid", "test"))

    d_tr, d_te = drugs_of(tr), drugs_of(te)

    # The leak a column-wise cold split suffers from: a test pair whose BOTH
    # drugs were already seen in training is not a zero-shot prediction.
    both_seen = sum(1 for a, b in zip(te.Drug1_ID, te.Drug2_ID)
                    if a in d_tr and b in d_tr)

    mirrored = unordered(tr) & unordered(te)
    # A mirrored duplicate only transfers the answer if the label matches too.
    lab_tr, lab_te = labels_by_unordered(tr), labels_by_unordered(te)
    same_label = sum(1 for p in mirrored if lab_tr[p] & lab_te[p])

    # Repeated drug pairs in the source data at all (same two drugs, any order).
    allpairs = pd.concat([tr, va, te])
    repeated = len(allpairs) - len(unordered(allpairs))

    return {
        "split": split,
        "n_train": len(tr), "n_valid": len(va), "n_test": len(te),
        "drugs_seen_in_training": len(d_tr),
        # Every drug occurring in a test pair, and how many of those the model
        # never saw. A cold test pair has >=1 unseen drug, but its partner is
        # usually a training drug, so overlap here is expected, not a leak.
        "drugs_in_test_pairs": len(d_te),
        "of_those_never_seen_in_training": len(d_te - d_tr),
        "test_pairs_both_drugs_seen": both_seen,
        "identical_pairs_train_test": len(ordered(tr) & ordered(te)),
        "mirrored_pairs_train_test": len(mirrored),
        "mirrored_pairs_same_label": same_label,
        "mirrored_pairs_train_valid": len(unordered(tr) & unordered(va)),
        "repeated_pairs_in_source": repeated,
    }


def main() -> None:
    rows = [audit(s) for s in ("cold", "random")]
    table = pd.DataFrame(rows).set_index("split").T
    print("\n" + table.to_string())

    out = os.path.join("results", "leakage_audit.csv")
    os.makedirs("results", exist_ok=True)
    table.to_csv(out)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
