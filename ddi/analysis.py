"""Performance analysis across rare interaction classes and unseen drugs.

Headline metrics hide two failure modes that matter clinically:

1. **Rare interaction types.** 86 classes with a long-tailed distribution: a
   model can look strong on accuracy while never once predicting a rare
   adverse event. Classes are bucketed by *training* support and evaluated per
   bucket, with the frequency/F1 relationship quantified.

2. **Unseen drugs.** Under the strict cold split every test pair has >=1 novel
   compound, but "one novel drug" and "two novel drugs" are very different
   regimes -- and so is a novel drug that closely resembles a training compound
   versus one from an unfamiliar chemical family. Both are measured here, the
   latter via maximum Tanimoto similarity to the training set.

The two axes are then crossed: rare classes *on* novel drugs is the hardest
cell, and the one a trial designer would actually be relying on.
"""
from __future__ import annotations

import os
from typing import Dict

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .config import Config
from .data import DDIData, annotate_unseen
from .evaluate import compute_metrics, per_class_table
from .featurize import fingerprint_dict, tanimoto_matrix


# ---------------------------------------------------------------------------
# 1. Rare interaction classes
# ---------------------------------------------------------------------------
def assign_tiers(train_counts: np.ndarray, tiers) -> pd.Series:
    """Label each class 'head' / 'common' / 'uncommon' / 'rare' by train support.

    Args:
        train_counts (np.ndarray): Training-set pair count per class.
        tiers: Sequence of (name, lo, hi) bands, as held in `Config.rarity_tiers`.
            `hi` of None means unbounded above.

    Returns:
        pd.Series: Tier name per class, in class order.
    """
    names = np.empty(len(train_counts), dtype=object)
    names[:] = "unseen_in_train"
    for name, lo, hi in tiers:
        mask = (train_counts >= lo) & ((train_counts < hi) if hi is not None else True)
        names[mask] = name
    # Re-applied after the loop: a band starting at 0 would otherwise swallow the
    # classes with no training data, which are a different failure from being rare.
    names[train_counts == 0] = "unseen_in_train"
    return pd.Series(names, name="tier")


def rare_class_analysis(
    y_true: np.ndarray, probs: np.ndarray, data: DDIData, cfg: Config
) -> Dict[str, object]:
    """Per-class and per-rarity-tier performance.

    Args:
        y_true (np.ndarray): True class index per test pair.
        probs (np.ndarray): Predicted class probabilities, shape (n, num_classes).
        data (DDIData): Prepared dataset, for class counts and the label map.
        cfg (Config): Supplies the rarity tier bands.

    Returns:
        Dict[str, object]: `per_class` table, `per_tier` table, and a `summary`
            holding the Spearman correlation of training support against F1.
    """
    table = per_class_table(y_true, probs, data.num_classes, data.class_counts)
    table["tier"] = assign_tiers(data.class_counts, cfg.rarity_tiers).values
    table["train_share"] = data.class_counts / max(data.class_counts.sum(), 1)
    table["raw_label"] = [data.inv_label_map[c] for c in table["class"]]

    # A class absent from the test set has no measurable F1, so tier averages are
    # taken over test-present classes only to avoid diluting them with zeros.
    evaluated = table[table.test_support > 0].copy()

    rows = []
    tier_order = [t[0] for t in cfg.rarity_tiers] + ["unseen_in_train"]
    for tier in tier_order:
        sub = evaluated[evaluated.tier == tier]
        if len(sub) == 0:
            continue
        mask = np.isin(y_true, sub["class"].to_numpy())
        rows.append({
            "tier": tier,
            "n_classes": len(sub),
            "train_support_min": int(sub.train_support.min()),
            "train_support_max": int(sub.train_support.max()),
            "test_pairs": int(mask.sum()),
            "macro_f1": sub.f1.mean(),
            "macro_precision": sub.precision.mean(),
            "macro_recall": sub.recall.mean(),
            "macro_auprc": sub.auprc.mean(),
            "classes_never_predicted": int((sub.n_predicted == 0).sum()),
            "classes_f1_zero": int((sub.f1 == 0).sum()),
            # Named recall because it is pair-weighted, unlike the class-averaged
            # columns above: the share of this tier's pairs predicted correctly.
            "recall_on_pairs": float((probs[mask].argmax(1) == y_true[mask]).mean())
            if mask.sum() else np.nan,
        })
    tier_df = pd.DataFrame(rows)

    corr, pval = (np.nan, np.nan)
    # Spearman rather than Pearson: only the ordering of support is meaningful,
    # since class counts span four orders of magnitude.
    if len(evaluated) > 2:
        corr, pval = spearmanr(evaluated.train_support, evaluated.f1)

    summary = {
        "n_classes_total": int(data.num_classes),
        "n_classes_in_test": int(len(evaluated)),
        "n_classes_f1_zero": int((evaluated.f1 == 0).sum()),
        "n_classes_never_predicted": int((evaluated.n_predicted == 0).sum()),
        "spearman_trainsupport_vs_f1": float(corr),
        "spearman_pvalue": float(pval),
        "macro_f1_head_minus_rare": float(
            tier_df.set_index("tier").macro_f1.get("head", np.nan)
            - tier_df.set_index("tier").macro_f1.get("rare", np.nan)
        ),
    }
    return {"per_class": table, "per_tier": tier_df, "summary": summary}


# ---------------------------------------------------------------------------
# 2. Unseen drugs
# ---------------------------------------------------------------------------
def novelty_scores(data: DDIData, cfg: Config) -> Dict[str, float]:
    """Max Tanimoto similarity of every drug to the *training* drug set.

    Args:
        data (DDIData): Prepared dataset, for the train and test splits.
        cfg (Config): Supplies the fingerprint bit width and radius.

    Returns:
        Dict[str, float]: DrugBank ID to its similarity to the closest training
            compound, empty when either side has no usable fingerprint.
    """
    train_smiles = sorted({
        s for s in (*data.splits["train"].Drug1, *data.splits["train"].Drug2)
    })
    test_df = data.splits["test"]
    test_drugs = {}
    for did, smi in zip(test_df.Drug1_ID, test_df.Drug1):
        test_drugs[did] = smi
    for did, smi in zip(test_df.Drug2_ID, test_df.Drug2):
        test_drugs[did] = smi

    fps_train = fingerprint_dict(train_smiles, cfg.fp_bits, cfg.fp_radius)
    fps_query = fingerprint_dict(list(test_drugs.values()), cfg.fp_bits, cfg.fp_radius)
    if not fps_train or not fps_query:
        return {}

    ref = np.stack(list(fps_train.values()))
    ids = [d for d, s in test_drugs.items() if s in fps_query]
    q = np.stack([fps_query[test_drugs[d]] for d in ids])
    # Novelty is distance to the nearest training compound, so the row maximum is
    # what matters: one close analogue makes a drug familiar to the model.
    sim = tanimoto_matrix(q, ref).max(axis=1)
    return dict(zip(ids, sim.astype(float)))


def unseen_drug_analysis(
    y_true: np.ndarray, probs: np.ndarray, data: DDIData, cfg: Config
) -> Dict[str, object]:
    """Break test performance down by how novel the drugs in each pair are.

    Args:
        y_true (np.ndarray): True class index per test pair.
        probs (np.ndarray): Predicted class probabilities, shape (n, num_classes).
        data (DDIData): Prepared dataset, for the test split and training drugs.
        cfg (Config): Supplies the fingerprint settings and novelty bin count.

    Returns:
        Dict[str, object]: `per_stratum` (both seen / one unseen / both unseen),
            `per_drug` for each unseen compound, `per_novelty_bin` over Tanimoto
            quantiles, a `summary`, and the annotated test frame.
    """
    test = annotate_unseen(data.splits["test"], data.train_drugs).copy()
    # Predictions are matched to pairs by position, so a length mismatch would
    # silently attribute every metric below to the wrong drugs.
    assert len(test) == len(y_true), "test frame and predictions are misaligned"

    # (a) strata: both seen / one unseen / both unseen
    rows = []
    for stratum in ["both seen", "one unseen", "both unseen"]:
        mask = (test.stratum == stratum).to_numpy()
        if mask.sum() == 0:
            continue
        m = compute_metrics(y_true[mask], probs[mask], data.num_classes)
        rows.append({"stratum": stratum, **m})
    stratum_df = pd.DataFrame(rows)

    # (b) per-drug accuracy for each unseen compound
    sims = novelty_scores(data, cfg)
    correct = (probs.argmax(1) == y_true)
    per_drug = []
    unseen_ids = sorted(
        set(test.loc[~test.Drug1_ID.isin(data.train_drugs), "Drug1_ID"])
        | set(test.loc[~test.Drug2_ID.isin(data.train_drugs), "Drug2_ID"])
    )
    d1, d2 = test.Drug1_ID.to_numpy(), test.Drug2_ID.to_numpy()
    for did in unseen_ids:
        # A pair counts towards both of its drugs, so these rows are not disjoint.
        mask = (d1 == did) | (d2 == did)
        if mask.sum() == 0:
            continue
        per_drug.append({
            "drug_id": did,
            "n_test_pairs": int(mask.sum()),
            "accuracy": float(correct[mask].mean()),
            "max_tanimoto_to_train": sims.get(did, np.nan),
            "n_classes": int(len(np.unique(y_true[mask]))),
        })
    per_drug_df = pd.DataFrame(per_drug).sort_values("n_test_pairs", ascending=False)

    # (c) novelty bins: does structural distance from training explain failure?
    pair_novelty = np.full(len(test), np.nan)
    for i, (a, b) in enumerate(zip(d1, d2)):
        vals = [sims[d] for d in (a, b) if d not in data.train_drugs and d in sims]
        if vals:
            pair_novelty[i] = min(vals)   # the most novel drug drives difficulty
    test["pair_novelty"] = pair_novelty

    novelty_rows = []
    valid = ~np.isnan(pair_novelty)
    if valid.sum() > cfg.similarity_bins:
        try:
            # Quantile bins, not fixed-width: similarity is clustered, and equal
            # ranges would leave some bins nearly empty and others dominant.
            bins = pd.qcut(pair_novelty[valid], cfg.similarity_bins, duplicates="drop")
            bin_labels = np.array([str(b) for b in bins])
            idx = np.where(valid)[0]
            for lab in pd.unique(bin_labels):
                sel = idx[bin_labels == lab]
                m = compute_metrics(y_true[sel], probs[sel], data.num_classes)
                novelty_rows.append({
                    "tanimoto_bin": lab,
                    "mean_similarity": float(pair_novelty[sel].mean()),
                    **m,
                })
        except ValueError:
            # Too few distinct similarity values to cut; the bin table is optional.
            pass
    novelty_df = pd.DataFrame(novelty_rows).sort_values(
        "mean_similarity") if novelty_rows else pd.DataFrame()

    corr, pval = (np.nan, np.nan)
    if len(per_drug_df.dropna(subset=["max_tanimoto_to_train"])) > 2:
        sub = per_drug_df.dropna(subset=["max_tanimoto_to_train"])
        corr, pval = spearmanr(sub.max_tanimoto_to_train, sub.accuracy)

    summary = {
        "n_unseen_drugs": int(len(per_drug_df)),
        "n_test_pairs": int(len(test)),
        "share_pairs_both_unseen": float((test.n_unseen == 2).mean()),
        "share_pairs_one_unseen": float((test.n_unseen == 1).mean()),
        "share_pairs_both_seen": float((test.n_unseen == 0).mean()),
        "median_max_tanimoto": float(np.nanmedian(list(sims.values()))) if sims else np.nan,
        "spearman_similarity_vs_accuracy": float(corr),
        "spearman_pvalue": float(pval),
    }
    if len(stratum_df):
        s = stratum_df.set_index("stratum")
        summary["macro_f1_one_unseen"] = float(s.macro_f1.get("one unseen", np.nan))
        summary["macro_f1_both_unseen"] = float(s.macro_f1.get("both unseen", np.nan))
        summary["macro_f1_drop_one_to_both"] = (
            summary["macro_f1_one_unseen"] - summary["macro_f1_both_unseen"]
        )
    return {
        "per_stratum": stratum_df,
        "per_drug": per_drug_df,
        "per_novelty_bin": novelty_df,
        "summary": summary,
        "test_annotated": test,
    }


# ---------------------------------------------------------------------------
# 3. Rarity x novelty interaction
# ---------------------------------------------------------------------------
def crossed_analysis(
    y_true: np.ndarray, probs: np.ndarray, data: DDIData, cfg: Config
) -> pd.DataFrame:
    """Accuracy and macro F1 for each (rarity tier x unseen stratum) cell.

    Args:
        y_true (np.ndarray): True class index per test pair.
        probs (np.ndarray): Predicted class probabilities, shape (n, num_classes).
        data (DDIData): Prepared dataset, for class counts and training drugs.
        cfg (Config): Supplies the rarity tier bands.

    Returns:
        pd.DataFrame: One row per populated (tier, stratum) cell. `unseen_in_train`
            is excluded, since those classes are unlearnable in every stratum.
    """
    tiers = assign_tiers(data.class_counts, cfg.rarity_tiers)
    test = annotate_unseen(data.splits["test"], data.train_drugs)
    # Index the per-class tiers by true label to get a tier for each pair.
    pair_tier = tiers.to_numpy()[y_true]

    rows = []
    for tier in [t[0] for t in cfg.rarity_tiers]:
        for stratum in ["both seen", "one unseen", "both unseen"]:
            mask = (pair_tier == tier) & (test.stratum.to_numpy() == stratum)
            if mask.sum() == 0:
                continue
            m = compute_metrics(y_true[mask], probs[mask], data.num_classes)
            rows.append({"tier": tier, "stratum": stratum, **m})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def full_analysis(
    y_true: np.ndarray, probs: np.ndarray, data: DDIData, cfg: Config,
    save: bool = True, verbose: bool = True,
) -> Dict[str, object]:
    """Run every analysis for one finished run, printing and saving the tables.

    Args:
        y_true (np.ndarray): True class index per test pair.
        probs (np.ndarray): Predicted class probabilities, shape (n, num_classes).
        data (DDIData): Prepared dataset for this run's split.
        cfg (Config): Run configuration, including the output directory.
        save (bool): Write the per-run CSVs into `cfg.run_dir`.
        verbose (bool): Print the tables to the console.

    Returns:
        Dict[str, object]: The `rare`, `unseen` and `crossed` results.
    """
    rare = rare_class_analysis(y_true, probs, data, cfg)
    unseen = unseen_drug_analysis(y_true, probs, data, cfg)
    crossed = crossed_analysis(y_true, probs, data, cfg)

    if verbose:
        print("\n  -- rare interaction classes --")
        print(rare["per_tier"][
            ["tier", "n_classes", "test_pairs", "macro_f1", "macro_recall",
             "classes_f1_zero"]
        ].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print(f"    Spearman(train support, F1) = "
              f"{rare['summary']['spearman_trainsupport_vs_f1']:.3f} "
              f"(p={rare['summary']['spearman_pvalue']:.2g})")
        print(f"    {rare['summary']['n_classes_f1_zero']} of "
              f"{rare['summary']['n_classes_in_test']} test-present classes have F1 = 0")

        print("\n  -- unseen drugs --")
        if len(unseen["per_stratum"]):
            print(unseen["per_stratum"][
                ["stratum", "n", "accuracy", "macro_f1", "macro_auprc"]
            ].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        if len(unseen["per_novelty_bin"]):
            print("\n    by structural novelty (max Tanimoto to training set):")
            print(unseen["per_novelty_bin"][
                ["tanimoto_bin", "mean_similarity", "n", "accuracy", "macro_f1"]
            ].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print(f"    Spearman(similarity, per-drug accuracy) = "
              f"{unseen['summary']['spearman_similarity_vs_accuracy']:.3f} "
              f"(p={unseen['summary']['spearman_pvalue']:.2g})")

        if len(crossed):
            print("\n  -- rarity x novelty (accuracy) --")
            pivot = crossed.pivot(index="tier", columns="stratum", values="accuracy")
            print(pivot.to_string(float_format=lambda v: f"{v:.4f}"))

    if save:
        cfg.ensure_dirs()
        d = cfg.run_dir
        rare["per_class"].to_csv(os.path.join(d, "per_class_metrics.csv"), index=False)
        rare["per_tier"].to_csv(os.path.join(d, "rarity_tier_metrics.csv"), index=False)
        unseen["per_stratum"].to_csv(os.path.join(d, "unseen_stratum_metrics.csv"), index=False)
        unseen["per_drug"].to_csv(os.path.join(d, "per_unseen_drug.csv"), index=False)
        if len(unseen["per_novelty_bin"]):
            unseen["per_novelty_bin"].to_csv(
                os.path.join(d, "novelty_bin_metrics.csv"), index=False)
        crossed.to_csv(os.path.join(d, "rarity_by_novelty.csv"), index=False)

    # The summary statistics stay in memory: report.py writes them into
    # results.md, which is the only place anything reads them from.
    return {"rare": rare, "unseen": unseen, "crossed": crossed}
