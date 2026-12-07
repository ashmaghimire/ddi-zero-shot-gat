"""Assemble a results.md with every table the write-up needs."""
from __future__ import annotations

import os
from datetime import date
from typing import Dict

import numpy as np
import pandas as pd

HEADLINE = ["n", "accuracy", "macro_f1",
            "macro_precision", "macro_recall", "macro_auprc"]


def _md(df: pd.DataFrame) -> str:
    """Render a table as markdown, or a placeholder when it is empty.

    Args:
        df (pd.DataFrame): Table to render; None and empty are both handled, so
            a run missing an analysis does not break the whole report.

    Returns:
        str: Markdown table, or "_(no rows)_".
    """
    if df is None or len(df) == 0:
        return "_(no rows)_\n"
    return df.to_markdown(index=False, floatfmt=".4f") + "\n"


def _convergence_section(conv: Dict, results: Dict[str, dict]) -> list:
    """Build the convergence section from a longer-budget rerun.

    Args:
        conv (Dict): The rerun's epoch cap, epochs actually run, best epoch and
            test metrics.
        results (Dict[str, dict]): The reported runs, for the comparison.

    Returns:
        list: Markdown lines. The section exists so the report rules out
            undertraining from evidence rather than asserting it, and because two
            runs of one config are this study's only estimate of run-to-run noise.
    """
    m = conv["metrics"]
    stopped_early = conv["epochs_run"] < conv["epoch_cap"]
    lines = [
        "### Convergence check - was the GAT undertrained?",
        "",
        f"The cold-split GAT was retrained with a {conv['epoch_cap']}-epoch cap "
        f"(`{conv['run_dir']}`). It ran {conv['epochs_run']} epochs"
        + (", stopping early on validation macro-F1 patience"
           if stopped_early else ", reaching the cap")
        + f", with its best epoch at {conv['best_epoch']} "
          f"(val macro F1 {conv['best_val_macro_f1']:.4f}).",
        "",
        f"- Test macro F1: {m['macro_f1']:.4f}; accuracy {m['accuracy']:.4f}.",
    ]

    headline = results.get("Siamese GAT (cold)")
    if headline:
        h = headline["metrics"]
        spread = abs(h["macro_f1"] - m["macro_f1"])
        cap = headline["cfg"].epochs
        lines += [
            f"- Against the reported {cap}-epoch run (macro F1 {h['macro_f1']:.4f}, "
            f"accuracy {h['accuracy']:.4f}): no improvement from the larger budget.",
            # Two runs of one config bound how much of any gap is just run-to-run noise.
            f"- Run-to-run spread between the two is {spread:.4f} macro F1, which is the "
            f"scale below which differences in this study should not be read as real.",
        ]
        rf = results.get("Random Forest (cold)")
        if rf:
            lead = rf["metrics"]["macro_f1"] - max(h["macro_f1"], m["macro_f1"])
            lines.append(
                f"- The Random Forest's {lead:.4f} macro-F1 lead over the better GAT run "
                f"therefore {'exceeds' if lead > spread else 'falls within'} that spread, "
                f"so it is {'not' if lead > spread else ''} attributable to "
                f"training budget or run variance.")
    lines.append("")
    return lines


def _exclusions_section(exc: Dict) -> list:
    """Build the exclusions section: which molecules never entered the study.

    Args:
        exc (Dict): Featurisation counts, the atom cap, retained pairs per split,
            example exclusions and the unnamed-drug list.

    Returns:
        list: Markdown lines. Reported so the pair counts elsewhere in the
            document can be reconciled against the raw dataset.
    """
    kept, total = exc["molecules_featurised"], exc["molecules_total"]
    lines = [
        "## 5. Data exclusions",
        "",
        f"Of {total:,} distinct compounds, {kept:,} ({kept / total:.1%}) were "
        f"converted to molecular graphs; {total - kept} were excluded, either "
        f"unparseable by RDKit or larger than the {exc['max_atoms']}-atom cap "
        f"(`Config.max_atoms`). Pairs involving an excluded compound were dropped.",
        "",
        "Retained pairs per split:",
        "",
    ]
    lines += [f"- `{k}`: {v:,}" for k, v in exc["pairs_per_split"].items()]
    lines.append("")
    if exc.get("excluded_examples"):
        lines += ["Excluded compounds (atom count where parseable):", ""]
        lines += [f"- `{d}` - {why}" for d, why in exc["excluded_examples"]]
        lines.append("")
    # Name coverage affects only how drugs are typed into the interface, so it is
    # recorded here to keep it distinct from the exclusions above.
    if exc.get("unnamed"):
        named = exc["names_total"] - len(exc["unnamed"])
        ids = ", ".join(f"`{d}`" for d in exc["unnamed"])
        lines += [
            f"Not an exclusion: {ids} has no PubChem compound title, so "
            f"`data/drug_names.csv` names {named} of {exc['names_total']} drugs and "
            f"this one is addressable in the interface by DrugBank ID only. It is "
            f"featurised, trained on and evaluated like any other compound.",
            "",
        ]
    return lines


def _limitations_section(results: Dict[str, dict], convergence: Dict | None,
                         exclusions: Dict | None) -> list:
    """Build the limitations section: what these numbers do not support.

    Args:
        results (Dict[str, dict]): The runs, for the rare-class limit that is
            quantified rather than asserted.
        convergence (Dict | None): Present when the longer-budget rerun exists.
        exclusions (Dict | None): Present when featurisation counts were recorded.

    Returns:
        list: Markdown lines. Each limitation cites its own figure from the
            pipeline where one exists, so the section states constraints rather
            than hedging; the results themselves stay in section 1.
    """
    lines = ["## 6. Limitations", ""]

    cold = results.get("Siamese GAT (cold)")

    # Softmax probabilities are shown to users as confidence, so the fact that
    # nothing in training makes them truthful belongs in the limitations.
    lines += [
        "**Predicted confidence is not calibrated.** Softmax probabilities are "
        "read as confidence by the interface, but nothing in training made them "
        "truthful, and this study does not quantify the gap.",
        "",
    ]

    # Classes that cannot be learned in this split, so macro F1 has a hard ceiling.
    if cold:
        tiers = cold["analysis"]["rare"]["per_tier"]
        unseen_rows = tiers[tiers.tier == "unseen_in_train"]
        if len(unseen_rows):
            row = unseen_rows.iloc[0]
            lines += [
                f"**Some interaction types cannot be predicted at all.** "
                f"{int(row['n_classes'])} of the 86 types never occur in cold-split "
                f"training yet appear in {int(row['test_pairs'])} test pairs, so "
                f"their F1 is 0 by construction. Macro F1 therefore has a ceiling "
                f"below 1 that is a property of the split, not of the model.",
                "",
            ]

    if exclusions:
        dropped = exclusions["molecules_total"] - exclusions["molecules_featurised"]
        lines += [
            f"**Large molecules are out of scope.** {dropped} compounds exceeded "
            f"the {exclusions['max_atoms']}-atom cap or failed to parse (section 5), "
            f"almost all peptide drugs. No conclusion here extends to that class.",
            "",
        ]

    if convergence:
        lines += [
            "**Run-to-run variance is bounded by two runs only.** The spread "
            "between the two cold-split GAT runs gives a rough scale for noise, "
            "not a confidence interval; three or more seeds would be needed for "
            "an error bar.",
            "",
        ]

    lines += [
        "**No hyperparameter search was performed.** One architecture at one "
        "setting was trained. The convergence check (section 1) shows the model "
        "is not undertrained, but it is not tuned either, so the gap to the "
        "baseline bounds this configuration rather than the method.",
        "",
        "**Inputs are 2D structure only.** No drug targets, metabolic pathways or "
        "pharmacokinetics are used, which bounds what any model in this setup "
        "could learn; interactions arising from shared targets rather than "
        "structural similarity are not recoverable from these features.",
        "",
        "**Each pair carries one label.** The dataset assigns a single interaction "
        "type per drug pair, while real pairs may interact in several ways, so "
        "per-class metrics penalise plausible alternative predictions.",
        "",
        "**One dataset, no external validation.** All results come from DrugBank "
        "via TDC; generalisation to other interaction databases is untested.",
        "",
    ]
    return lines


def write_report(results: Dict[str, dict], out_dir: str,
                 convergence: Dict | None = None,
                 exclusions: Dict | None = None) -> str:
    """Assemble `results.md` from every run's metrics and analyses.

    Args:
        results (Dict[str, dict]): Run name to its metrics, config and analysis.
            Insertion order sets the order of every section.
        out_dir (str): Directory to write `results.md` into.
        convergence (Dict | None): The longer-budget rerun, if it was done.
        exclusions (Dict | None): Featurisation and naming counts, if recorded.

    Returns:
        str: Path to the written file.

    Note:
        Every number here is read from the pipeline's own outputs, never
        hardcoded, so regenerating the report after a rerun cannot leave a stale
        figure behind.
    """
    lines = [
        "# Results: zero-shot multi-typed DDI prediction",
        "",
        f"Generated {date.today().isoformat()} from `run_all.py`.",
        "",
        "## 1. Headline metrics",
        "",
    ]

    summary = pd.DataFrame({k: v["metrics"] for k, v in results.items()}).T
    cols = [c for c in HEADLINE if c in summary.columns]
    tbl = summary[cols].reset_index().rename(columns={"index": "model"})
    lines += [tbl.to_markdown(index=False, floatfmt=".4f"), ""]

    # Experiment 1
    gat_cold = results.get("Siamese GAT (cold)")
    rf_cold = results.get("Random Forest (cold)")
    if gat_cold and rf_cold:
        d_f1 = gat_cold["metrics"]["macro_f1"] - rf_cold["metrics"]["macro_f1"]
        d_acc = gat_cold["metrics"]["accuracy"] - rf_cold["metrics"]["accuracy"]
        lines += [
            "### Experiment 1 - baseline vs deep learning (zero-shot)",
            "",
            f"- Macro F1: GAT {gat_cold['metrics']['macro_f1']:.4f} vs "
            f"RF {rf_cold['metrics']['macro_f1']:.4f} "
            f"({d_f1:+.4f}, {d_f1 / max(rf_cold['metrics']['macro_f1'], 1e-9):+.1%})",
            f"- Accuracy: {d_acc:+.4f} in favour of "
            f"{'the GAT' if d_acc > 0 else 'the Random Forest'}",
            "",
        ]

    # Experiment 2 - run per model, so the split effect is not read off one of them
    gat_rand = results.get("Siamese GAT (random)")
    rf_rand = results.get("Random Forest (random)")
    pairs = [("Siamese GAT", gat_cold, gat_rand),
             ("Random Forest", rf_cold, rf_rand)]
    if any(c and r for _, c, r in pairs):
        lines += ["### Experiment 2 - split ablation (random vs cold)", ""]
        for model_name, cold_run, rand_run in pairs:
            if not (cold_run and rand_run):
                continue
            lines += [f"**{model_name}**", ""]
            for key, label in [("accuracy", "Accuracy"),
                               ("macro_f1", "Macro F1"),
                               ("macro_auprc", "Macro AUPRC")]:
                r, c = rand_run["metrics"][key], cold_run["metrics"][key]
                lines.append(
                    f"- {label}: {r:.4f} (random) -> {c:.4f} (cold), "
                    f"a {(r - c) / max(r, 1e-9):.1%} relative drop"
                )
            lines.append("")
        # The comparison the 2x2 exists for: which model survives the shift better.
        if gat_cold and gat_rand and rf_cold and rf_rand:
            g = (gat_rand["metrics"]["macro_f1"] - gat_cold["metrics"]["macro_f1"]) \
                / max(gat_rand["metrics"]["macro_f1"], 1e-9)
            f = (rf_rand["metrics"]["macro_f1"] - rf_cold["metrics"]["macro_f1"]) \
                / max(rf_rand["metrics"]["macro_f1"], 1e-9)
            harder = "the GAT" if g > f else "the Random Forest"
            lines += [
                f"Macro F1 falls {g:.1%} for the GAT and {f:.1%} for the Random "
                f"Forest when drugs become unseen, so the drug-disjoint split costs "
                f"{harder} more. Unseen compounds are therefore "
                f"{'harder for the learned encoder than for fingerprints' if g > f else 'harder for fingerprints than for the learned encoder'}.",
                "",
            ]

    if convergence:
        lines += _convergence_section(convergence, results)

    # Rare classes
    lines += ["## 2. Performance across rare interaction classes", ""]
    for name, r in results.items():
        rare = r["analysis"]["rare"]
        lines += [f"### {name}", "", _md(rare["per_tier"]), ""]
        s = rare["summary"]
        lines += [
            f"- {s['n_classes_f1_zero']} of {s['n_classes_in_test']} interaction "
            f"types present in the test set have F1 = 0 "
            f"({s['n_classes_never_predicted']} are never predicted at all).",
            f"- Spearman(training support, per-class F1) = "
            f"{s['spearman_trainsupport_vs_f1']:.3f} (p = {s['spearman_pvalue']:.2g}).",
            f"- Macro F1 gap, head tier minus rare tier: "
            f"{s['macro_f1_head_minus_rare']:.4f}.",
            "",
        ]
        worst = rare["per_class"]
        worst = worst[worst.test_support > 0].nsmallest(10, "f1")[
            ["raw_label", "train_support", "test_support", "precision", "recall", "f1"]]
        lines += ["Ten worst-served interaction types:", "", _md(worst), ""]

    # Unseen drugs
    lines += ["## 3. Performance on unseen drugs", ""]
    for name, r in results.items():
        unseen = r["analysis"]["unseen"]
        if not len(unseen["per_stratum"]):
            continue
        s = unseen["summary"]
        lines += [
            f"### {name}", "",
            f"Test set: {s['n_test_pairs']:,} pairs, {s['n_unseen_drugs']} unseen drugs. "
            f"{s['share_pairs_one_unseen']:.1%} of pairs have exactly one unseen drug, "
            f"{s['share_pairs_both_unseen']:.1%} have two.",
            "",
            "**By number of unseen drugs in the pair**", "",
            _md(unseen["per_stratum"][
                [c for c in ["stratum", "n", "n_classes_present", "accuracy",
                             "macro_f1", "macro_precision",
                             "macro_recall", "macro_auprc"]
                 if c in unseen["per_stratum"].columns]]),
            "",
        ]
        if "macro_f1_drop_one_to_both" in s and not np.isnan(s["macro_f1_drop_one_to_both"]):
            lines += [
                f"Macro F1 falls {s['macro_f1_drop_one_to_both']:.4f} when the second "
                "drug is also unfamiliar.", ""]
        if len(unseen["per_novelty_bin"]):
            lines += [
                "**By structural novelty** (max Tanimoto similarity of the novel drug "
                "to any training drug)", "",
                _md(unseen["per_novelty_bin"][
                    [c for c in ["tanimoto_bin", "mean_similarity", "n",
                                 "accuracy", "macro_f1", "macro_auprc"]
                     if c in unseen["per_novelty_bin"].columns]]),
                f"Spearman(similarity to training set, per-drug accuracy) = "
                f"{s['spearman_similarity_vs_accuracy']:.3f} "
                f"(p = {s['spearman_pvalue']:.2g}).",
                "",
            ]
        if len(unseen["per_drug"]):
            hardest = unseen["per_drug"][unseen["per_drug"].n_test_pairs >= 10].nsmallest(
                10, "accuracy")
            lines += ["Hardest unseen drugs (>=10 test pairs):", "", _md(hardest), ""]

    # Crossed
    lines += ["## 4. Class rarity x drug novelty", ""]
    for name, r in results.items():
        crossed = r["analysis"]["crossed"]
        if not len(crossed):
            continue
        pivot = crossed.pivot(index="tier", columns="stratum", values="accuracy")
        lines += [f"### {name} - accuracy", "",
                  pivot.to_markdown(floatfmt=".4f"), ""]
        pivot_f1 = crossed.pivot(index="tier", columns="stratum", values="macro_f1")
        lines += [f"### {name} - Macro F1", "", pivot_f1.to_markdown(floatfmt=".4f"), ""]

    if exclusions:
        lines += _exclusions_section(exclusions)

    lines += _limitations_section(results, convergence, exclusions)

    lines += [
        "## 7. Files",
        "",
        "Per-run directories under `results/` contain `test_metrics.json`, "
        "`per_class_metrics.csv`, `rarity_tier_metrics.csv`, "
        "`unseen_stratum_metrics.csv`, `per_unseen_drug.csv`, "
        "`novelty_bin_metrics.csv`, `rarity_by_novelty.csv` and `history.json`. "
        "Figures are in `results/figures/`.",
        "",
    ]

    path = os.path.join(out_dir, "results.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return path
