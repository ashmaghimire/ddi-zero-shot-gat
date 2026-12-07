"""Run every experiment in the proposal, plus the rare-class / unseen-drug analysis.

    python run_all.py                 # full study (use a GPU)
    python run_all.py --quick         # tiny smoke test on CPU
    python run_all.py --only gat_cold # single run

Experiment 1  Baseline vs deep learning, zero-shot: Morgan-FP Random Forest vs
              Siamese GAT, both on the strict drug-disjoint (cold) split.
Experiment 2  Split ablation: the same GAT on a random pair split vs the cold
              split, quantifying the cost of genuinely novel compounds.
Analysis      Per-interaction-class rarity tiers, unseen-drug strata, structural
              novelty bins, and the two axes crossed.
"""
from __future__ import annotations

import argparse
import os
from typing import Dict

import pandas as pd

from ddi.analysis import full_analysis
from ddi.baseline import run_baseline
from ddi.config import Config, set_seed
from ddi.data import prepare_data
from ddi.plots import (
    plot_model_comparison, plot_novelty_bins, plot_pr_curves,
    plot_rarity_tiers, plot_training_curves, plot_unseen_strata,
)
from ddi.report import write_report
from ddi.train import evaluate_on_test, train_model


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true",
                   help="tiny subsample + 2 epochs, for checking the pipeline")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None,
                   help="dataloader workers; 4 on Colab, 0 on Windows (speed only)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default="results")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--fusion", choices=["concat", "rich"], default="concat")
    p.add_argument("--only", nargs="*", default=None,
                   choices=["gat_cold", "rf_cold", "gat_random", "rf_random"],
                   help="run only these; default runs all four")
    p.add_argument("--no-plots", action="store_true")
    return p.parse_args()


def base_config(args, **overrides) -> Config:
    cfg = Config(seed=args.seed, out_dir=args.out_dir, data_dir=args.data_dir,
                 fusion=args.fusion, **overrides)
    if args.quick:
        cfg.max_pairs = 4_000
        cfg.epochs = 2
        cfg.rf_trees = 50
        cfg.rf_max_train = 3_000
        cfg.patience = 2
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.num_workers is not None:
        cfg.num_workers = args.num_workers
    return cfg


def main():
    args = parse_args()
    # GAT experiments run first; the slower Random Forest baselines run last
    runs = args.only or ["gat_cold", "gat_random", "rf_cold", "rf_random"]
    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(args.seed)

    results: Dict[str, dict] = {}
    cold_data = None
    rand_data = None

    # ---------------- cold-split runs ----------------
    if {"gat_cold", "rf_cold"} & set(runs):
        print("\n=== cold (drug-disjoint) split ===")
        cold_cfg = base_config(args, split="cold", run_name="gat_cold")
        cold_data = prepare_data(cold_cfg)

    if "gat_cold" in runs:
        print("\n--- Siamese GAT, zero-shot ---")
        cfg = base_config(args, split="cold", run_name="gat_cold")
        model, info = train_model(cold_data, cfg)
        y, p, metrics = evaluate_on_test(model, cold_data, cfg)
        analysis = full_analysis(y, p, cold_data, cfg)
        results["Siamese GAT (cold)"] = {
            "cfg": cfg, "metrics": metrics, "analysis": analysis,
            "history": info["history"], "y": y, "probs": p,
        }

    # ---------------- split ablation ----------------
    # Both models are run on both splits, so the split effect can be read for
    # each one rather than only for the GAT.
    if {"gat_random", "rf_random"} & set(runs):
        print("\n=== random pair split (split ablation) ===")
        rand_cfg = base_config(args, split="random", run_name="gat_random")
        rand_data = prepare_data(rand_cfg)

    if "gat_random" in runs:
        print("\n--- Siamese GAT, random split ---")
        cfg = base_config(args, split="random", run_name="gat_random")
        model, info = train_model(rand_data, cfg)
        y, p, metrics = evaluate_on_test(model, rand_data, cfg)
        analysis = full_analysis(y, p, rand_data, cfg)
        results["Siamese GAT (random)"] = {
            "cfg": cfg, "metrics": metrics, "analysis": analysis,
            "history": info["history"], "y": y, "probs": p,
        }

    # ---------------- baseline (runs last: RF is the slowest, GAT results are saved first) ----------------
    if "rf_cold" in runs:
        print("\n--- Morgan-FP Random Forest, zero-shot ---")
        cfg = base_config(args, split="cold", run_name="rf_cold")
        y, p, metrics = run_baseline(cold_data, cfg)
        analysis = full_analysis(y, p, cold_data, cfg)
        results["Random Forest (cold)"] = {
            "cfg": cfg, "metrics": metrics, "analysis": analysis,
            "history": [], "y": y, "probs": p,
        }

    if "rf_random" in runs:
        print("\n--- Morgan-FP Random Forest, random split ---")
        cfg = base_config(args, split="random", run_name="rf_random")
        y, p, metrics = run_baseline(rand_data, cfg)
        analysis = full_analysis(y, p, rand_data, cfg)
        results["Random Forest (random)"] = {
            "cfg": cfg, "metrics": metrics, "analysis": analysis,
            "history": [], "y": y, "probs": p,
        }

    # Restore the original display order so tables and figures stay comparable:
    # the two cold runs first, then the two random ones.
    order = ["Siamese GAT (cold)", "Random Forest (cold)",
             "Siamese GAT (random)", "Random Forest (random)"]
    results = {k: results[k] for k in order if k in results}

    # ---------------- figures ----------------
    fig_dir = os.path.join(args.out_dir, "figures")
    if not args.no_plots and results:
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
        cold_runs = {k: v for k, v in results.items() if "cold" in v["cfg"].split
                     or v["cfg"].split == "cold"}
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

    # ---------------- report ----------------
    if results:
        summary = pd.DataFrame({k: v["metrics"] for k, v in results.items()}).T
        summary.to_csv(os.path.join(args.out_dir, "summary_metrics.csv"))
        print("\n=== summary ===")
        print(summary[["n", "accuracy", "macro_f1",
                       "macro_precision", "macro_recall", "macro_auprc"]]
              .to_string(float_format=lambda v: f"{v:.4f}"))
        path = write_report(results, args.out_dir)
        print(f"\nreport -> {path}")


if __name__ == "__main__":
    main()
