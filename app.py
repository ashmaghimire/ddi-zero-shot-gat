"""Gradio interface for the trained Siamese GAT.

Type several drugs; every pair is scored and the most likely interaction types
are shown. This is a demo of the research model from this project; its measured
accuracy is reported in results/summary_metrics.csv rather than in the interface.

    pip install gradio
    python app.py                      # then open the printed local URL
    python app.py --run-dir results/gat_random
"""
from __future__ import annotations

import argparse
import itertools
from typing import List, Tuple

import gradio as gr
import pandas as pd

from ddi.predict import Predictor

MAX_DRUGS = 8          # 8 drugs -> 28 pairs, still instant on CPU


def confidence_band(prob: float) -> str:
    """Plain-language band for a softmax probability."""
    if prob >= 0.70:
        return "high"
    if prob >= 0.40:
        return "moderate"
    if prob >= 0.15:
        return "low"
    return "very low"


def parse_drug_list(text: str) -> List[str]:
    """Split a textarea into drug tokens (newline or comma separated)."""
    raw = text.replace(",", "\n").splitlines()
    seen, out = set(), []
    for item in (r.strip() for r in raw):
        if item and item.upper() not in seen:
            seen.add(item.upper())
            out.append(item)
    return out


def build_app(predictor: Predictor) -> gr.Blocks:
    header = """
# Drug-interaction type predictor — research demo

Predicts which of 86 DrugBank interaction types a model trained on 2D molecular
structure expects for each pair of the drugs you enter.
"""

    def run(drug_text: str, top_k: int, min_prob: float):
        tokens = parse_drug_list(drug_text)
        if len(tokens) < 2:
            return (pd.DataFrame(), "Enter at least two drugs, one per line.")
        if len(tokens) > MAX_DRUGS:
            return (pd.DataFrame(),
                    f"Please enter at most {MAX_DRUGS} drugs ({len(tokens)} given).")

        # Resolve every token to a SMILES string first, reporting bad ones.
        resolved: List[Tuple[str, str]] = []
        problems: List[str] = []
        for tok in tokens:
            did, smi, msg = predictor.resolve(tok)
            if smi is None:
                problems.append(f"- **{tok}**: {msg}")
            else:
                # Show the drug's name alongside its ID when the name table exists.
                resolved.append((predictor.label_for(did, tok), smi))

        if len(resolved) < 2:
            return (pd.DataFrame(),
                    "Could not read enough drugs:\n" + "\n".join(problems))

        pairs = [(a[0], a[1], b[0], b[1])
                 for a, b in itertools.combinations(resolved, 2)]
        preds = predictor.predict_batch(pairs, top_k=int(top_k))

        rows = []
        for p in preds:
            novelty = ("both unseen in training" if not (p.a_in_training or p.b_in_training)
                       else "one unseen in training" if not (p.a_in_training and p.b_in_training)
                       else "both seen in training")
            for rank, (lab, prob, desc) in enumerate(
                    zip(p.top_labels, p.top_probs, p.descriptions), start=1):
                if prob < min_prob and rank > 1:
                    continue           # always keep the top guess, trim the rest
                rows.append({
                    "drug A": p.drug_a,
                    "drug B": p.drug_b,
                    "rank": rank,
                    "confidence": f"{prob:.1%}",
                    "confidence level": confidence_band(prob),
                    "interaction type": lab,
                    "predicted effect": desc.replace("#Drug1", p.drug_a)
                                            .replace("#Drug2", p.drug_b),
                    "drugs known to model": novelty,
                })

        table = pd.DataFrame(rows)

        # Per-pair confidence summary, so the top number is visible at a glance.
        summary = "\n".join(
            f"- **{p.drug_a} + {p.drug_b}** — top interaction type `{p.top_labels[0]}` "
            f"at **{p.max_prob:.1%}** confidence ({confidence_band(p.max_prob)})"
            for p in preds
        )
        note_parts = [
            f"### Confidence\n{summary}",
            f"Scored **{len(preds)} pair(s)** from {len(resolved)} drugs. "
            f"Confidence is the model's softmax probability for that interaction "
            f"type; the {int(top_k)} shown per pair are its most likely types.",
        ]
        if problems:
            note_parts.append("Skipped:\n" + "\n".join(problems))
        return table, "\n\n".join(note_parts)

    with gr.Blocks(title="DDI type predictor (research demo)") as demo:
        gr.Markdown(header)
        with gr.Row():
            with gr.Column(scale=2):
                names_on = bool(predictor.ids_by_name)
                drug_box = gr.Textbox(
                    label="Drugs (one per line)",
                    placeholder=("Aspirin\nIbuprofen\nDB00460"
                                 if names_on
                                 else "DB00460\nDB04571\nCC(=O)OC1=CC=CC=C1C(=O)O"),
                    lines=8,
                    info=("Drug names, DrugBank IDs, or raw SMILES strings."
                          if names_on
                          else "DrugBank IDs from this dataset, or raw SMILES strings."),
                )
            with gr.Column(scale=1):
                top_k = gr.Slider(1, 5, value=3, step=1,
                                  label="Interaction types to show per pair")
                min_prob = gr.Slider(0.0, 0.5, value=0.02, step=0.01,
                                     label="Hide lower-ranked types below this confidence")
                go = gr.Button("Predict", variant="primary")

        note = gr.Markdown()
        table = gr.Dataframe(label="Predictions", wrap=True, interactive=False)

        go.click(run, [drug_box, top_k, min_prob], [table, note])
        drug_box.submit(run, [drug_box, top_k, min_prob], [table, note])

    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="results/gat_cold",
                    help="trained run to serve (needs best_model.pt + config.json)")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true",
                    help="also create a temporary public Gradio link")
    args = ap.parse_args()

    predictor = Predictor(args.run_dir, data_dir=args.data_dir)
    print(f"  loaded {args.run_dir} (epoch {predictor.trained_epoch}, "
          f"{predictor.num_classes} classes, device {predictor.cfg.device})")
    build_app(predictor).launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
