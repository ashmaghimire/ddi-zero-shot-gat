"""Rebuild figures, summary_metrics.csv and results.md from runs already on disk.

`run_all.py` only reports on the runs it executed in that process, so finishing
one experiment later (or losing a session part-way) leaves the report covering a
subset. This script reads each run directory's saved config, labels and
probabilities instead, recomputes the analysis, and writes the combined report.

    python rebuild_report.py                      # every run found in results/
    python rebuild_report.py --only gat_cold      # just one
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict

import numpy as np
import pandas as pd

from ddi.analysis import full_analysis
from ddi.config import Config
from ddi.data import prepare_data
from ddi.plots import (
    plot_model_comparison, plot_novelty_bins, plot_pr_curves,
    plot_rarity_tiers, plot_training_curves, plot_unseen_strata,
)
from ddi.report import write_report

# Maps a run directory name to the display label run_all.py uses in the report.
RUN_LABELS = {
    "gat_cold": "Siamese GAT (cold)",
    "rf_cold": "Random Forest (cold)",
    "gat_random": "Siamese GAT (random)",
    "rf_random": "Random Forest (random)",
}
# Report/figure ordering: baseline next to the model it is compared against,
# cold split before random.
DISPLAY_ORDER = ["Siamese GAT (cold)", "Random Forest (cold)",
                 "Siamese GAT (random)", "Random Forest (random)"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", default="results")
    p.add_argument("--data-dir", default=None,
                   help="override the data_dir recorded in each run's config.json")
    p.add_argument("--only", nargs="*", default=None, choices=list(RUN_LABELS),
                   help="rebuild from these runs only; default uses all found")
    p.add_argument("--convergence-run", default="results_e100/gat_cold",
                   help="run dir of a longer-budget rerun to record in the report; "
                        "silently skipped if absent")
    p.add_argument("--no-plots", action="store_true")
    return p.parse_args()


def load_convergence(run_dir: str) -> dict | None:
    """Summarise a longer-budget rerun from its saved metrics and history."""
    metrics_path = os.path.join(run_dir, "test_metrics.json")
    hist_path = os.path.join(run_dir, "history.json")
    cfg_path = os.path.join(run_dir, "config.json")
    if not all(os.path.exists(p) for p in (metrics_path, hist_path, cfg_path)):
        return None

    with open(metrics_path) as fh:
        metrics = json.load(fh)
    with open(hist_path) as fh:
        history = json.load(fh)
    with open(cfg_path) as fh:
        epoch_cap = json.load(fh)["epochs"]
    if not history:
        return None

    # The reported epoch is the one whose checkpoint was restored.
    best = max(history, key=lambda e: e["val_macro_f1"])
    return {
        "run_dir": run_dir.replace(os.sep, "/"),
        "metrics": metrics,
        "epoch_cap": epoch_cap,
        "epochs_run": len(history),
        "best_epoch": best["epoch"],
        "best_val_macro_f1": best["val_macro_f1"],
    }


def load_config(run_dir: str, data_dir: str | None) -> Config:
    """Rebuild a Config from a run's saved config.json."""
    with open(os.path.join(run_dir, "config.json")) as fh:
        raw = json.load(fh)
    fields = set(Config.__dataclass_fields__)
    kwargs = {k: v for k, v in raw.items() if k in fields}
    # JSON turns the tuple-typed fields into lists; restore them.
    if "frac" in kwargs:
        kwargs["frac"] = tuple(kwargs["frac"])
    if "rarity_tiers" in kwargs:
        kwargs["rarity_tiers"] = tuple(tuple(t) for t in kwargs["rarity_tiers"])
    if data_dir is not None:
        kwargs["data_dir"] = data_dir
    # The report never runs the model, so a recorded cuda device must not bite here.
    kwargs["device"] = "cpu"
    return Config(**kwargs)


def load_run(out_dir: str, slug: str, data_dir: str | None) -> dict | None:
    """Reconstruct one run's report entry, or None if its outputs are incomplete."""
    run_dir = os.path.join(out_dir, slug)
    needed = ["config.json", "test_metrics.json", "test_labels.npy", "test_probs.npy"]
    missing = [f for f in needed if not os.path.exists(os.path.join(run_dir, f))]
    if missing:
        if os.path.isdir(run_dir):
            print(f"  skipping {slug}: missing {', '.join(missing)}")
        return None

    cfg = load_config(run_dir, data_dir)
    with open(os.path.join(run_dir, "test_metrics.json")) as fh:
        metrics = json.load(fh)
    # Older runs used different metric names: Top-3 was dropped, micro AUPRC was
    # removed, and accuracy_top1 was renamed to accuracy. Normalise all three so
    # the summary table and figures match the metrics the code now reports.
    metrics.pop("accuracy_top3", None)
    metrics.pop("micro_auprc", None)
    if "accuracy" not in metrics and "accuracy_top1" in metrics:
        metrics["accuracy"] = metrics.pop("accuracy_top1")
    y = np.load(os.path.join(run_dir, "test_labels.npy"))
    probs = np.load(os.path.join(run_dir, "test_probs.npy"))

    # Guard against pairing a run's predictions with a differently-sized split.
    if len(y) != len(probs):
        print(f"  skipping {slug}: {len(y)} labels but {len(probs)} prediction rows")
        return None

    print(f"\n--- {RUN_LABELS[slug]} ({len(y):,} test pairs, "
          f"accuracy {metrics['accuracy']:.4f}, macro F1 {metrics['macro_f1']:.4f}) ---")
    # Rebuilding the split is cheap: prepare_data reuses its pickled cache.
    data = prepare_data(cfg)
    if len(y) != len(data.splits["test"]):
        print(f"  WARNING: saved predictions ({len(y):,}) do not match the rebuilt "
              f"test split ({len(data.splits['test']):,}); config may have changed")
        return None

    analysis = full_analysis(y, probs, data, cfg)

    history = []
    hist_path = os.path.join(run_dir, "history.json")
    if os.path.exists(hist_path):
        with open(hist_path) as fh:
            history = json.load(fh)

    return {"cfg": cfg, "metrics": metrics, "analysis": analysis,
            "history": history, "y": y, "probs": probs, "data": data}


def describe_exclusions(entry: dict) -> dict:
    """Count the compounds that never made it into graphs, and why."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")

    data, cfg = entry["data"], entry["cfg"]
    all_smiles = set(data.drug_smiles.values())
    dropped = all_smiles - set(data.graphs)

    # Re-parse only the excluded handful, to say which cause applied to each.
    examples = []
    smiles_to_id = {}
    for did, smi in data.drug_smiles.items():
        smiles_to_id.setdefault(smi, did)
    for smi in sorted(dropped):
        mol = Chem.MolFromSmiles(smi)
        why = ("unparseable by RDKit" if mol is None
               else f"{mol.GetNumAtoms()} atoms, over the {cfg.max_atoms}-atom cap")
        examples.append((smiles_to_id.get(smi, "?"), why))

    # Name coverage is a property of the optional lookup table, not of the study.
    names_total, unnamed = 0, []
    names_path = os.path.join(cfg.data_dir, "drug_names.csv")
    if os.path.exists(names_path):
        names = pd.read_csv(names_path).fillna("")
        names_total = len(names)
        unnamed = [str(r.drug_id) for r in names.itertuples()
                   if not str(r.name).strip()]

    return {
        "molecules_total": len(all_smiles),
        "molecules_featurised": len(data.graphs),
        "max_atoms": cfg.max_atoms,
        "pairs_per_split": {k: len(v) for k, v in data.splits.items()},
        "excluded_examples": examples,
        "names_total": names_total,
        "unnamed": unnamed,
    }


def main():
    args = parse_args()
    slugs = args.only or list(RUN_LABELS)

    results: Dict[str, dict] = {}
    for slug in slugs:
        entry = load_run(args.out_dir, slug, args.data_dir)
        if entry is not None:
            results[RUN_LABELS[slug]] = entry

    if not results:
        raise SystemExit(f"no complete runs found in {args.out_dir}/")
    results = {k: results[k] for k in DISPLAY_ORDER if k in results}

    # ---------------- figures (same set run_all.py produces) ----------------
    fig_dir = os.path.join(args.out_dir, "figures")
    if not args.no_plots:
        print("\n=== figures ===")
        plot_model_comparison({k: v["metrics"] for k, v in results.items()},
                              os.path.join(fig_dir, "model_comparison.png"))
        plot_pr_curves({k: (v["y"], v["probs"]) for k, v in results.items()},
                       os.path.join(fig_dir, "pr_curves.png"))
        plot_rarity_tiers({k: v["analysis"]["rare"]["per_tier"] for k, v in results.items()},
                          os.path.join(fig_dir, "rarity_tiers_macro_f1.png"))
        plot_rarity_tiers({k: v["analysis"]["rare"]["per_tier"] for k, v in results.items()},
                          os.path.join(fig_dir, "rarity_tiers_recall.png"),
                          metric="macro_recall")
        # Unseen-drug and novelty figures only mean anything on the cold split.
        cold_runs = {k: v for k, v in results.items() if v["cfg"].split == "cold"}
        if cold_runs:
            plot_unseen_strata(
                {k: v["analysis"]["unseen"]["per_stratum"] for k, v in cold_runs.items()},
                os.path.join(fig_dir, "unseen_strata.png"))
            plot_novelty_bins(
                {k: v["analysis"]["unseen"]["per_novelty_bin"] for k, v in cold_runs.items()},
                os.path.join(fig_dir, "novelty_bins.png"))
        for r in results.values():
            if r["history"]:
                plot_training_curves(
                    r["history"],
                    os.path.join(fig_dir, f"training_{r['cfg'].run_name}.png"))

    # ---------------- summary table and report ----------------
    summary = pd.DataFrame({k: v["metrics"] for k, v in results.items()}).T
    summary.to_csv(os.path.join(args.out_dir, "summary_metrics.csv"))
    print("\n=== summary ===")
    print(summary[["n", "accuracy", "macro_f1",
                   "macro_precision", "macro_recall", "macro_auprc"]]
          .to_string(float_format=lambda v: f"{v:.4f}"))
    convergence = load_convergence(args.convergence_run)
    if convergence:
        print(f"\nconvergence check: {convergence['run_dir']} "
              f"({convergence['epochs_run']}/{convergence['epoch_cap']} epochs, "
              f"best epoch {convergence['best_epoch']}, "
              f"test macro F1 {convergence['metrics']['macro_f1']:.4f})")
    # Exclusions come from the cold split, the setting the study reports on.
    cold = results.get("Siamese GAT (cold)") or next(iter(results.values()))
    exclusions = describe_exclusions(cold)
    print(f"exclusions: {exclusions['molecules_featurised']} of "
          f"{exclusions['molecules_total']} compounds featurised")
    path = write_report(results, args.out_dir, convergence=convergence,
                        exclusions=exclusions)
    print(f"\nreport -> {path}")


if __name__ == "__main__":
    main()
