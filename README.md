# Zero-Shot Multi-Typed Drug-Drug Interaction Prediction

Predicts which of 86 DrugBank interaction types occurs between two drugs from their 2D
molecular structures alone, evaluated on drugs the model has never seen during training.
Compares a Siamese Graph Attention Network against a Morgan-fingerprint Random Forest on
a strict drug-disjoint split and a random pair split.

This file covers two things only: how to run the code, and how to access the datasets.

## 1. Environment

Python 3.12 (developed on 3.12.10). From the project root:

```bash
pip install -r requirements.txt
```

That installs PyTorch, PyTorch Geometric, RDKit, scikit-learn, SciPy, pandas, NumPy,
matplotlib, tabulate and Gradio. No other setup is required — no API keys, no database,
no dataset library.

The full study needs a GPU; a free Colab T4 is sufficient. The smoke test below runs on
CPU in minutes.

## 2. Datasets

Two external data sources are used. The first is the benchmark the study is built on.
The second supplies drug names for the interface only and has no effect on any reported
result.

### 2.1 DrugBank DDI benchmark (required)

| | |
|---|---|
| Contents | 191,808 drug pairs, 1,706 small molecules, 86 interaction types |
| Size | 43 MB |
| Distributor | Therapeutics Data Commons, via Harvard Dataverse |
| URL | <https://dataverse.harvard.edu/api/access/datafile/4139573> |
| Access | public; no account, key or login |
| In this repository | no — downloaded on first run |

**Nothing needs to be done to obtain it.** On the first run, `ddi/data.py::load_raw`
downloads it to `data/drugbank.tab` automatically.

To fetch it manually instead:

```bash
mkdir -p data
curl -L -o data/drugbank.tab https://dataverse.harvard.edu/api/access/datafile/4139573
```

The file is tab-separated with columns `ID1`, `ID2`, `X1`, `X2`, `Y`, `Map` — the two
DrugBank IDs, the two SMILES strings, the interaction type (1–86), and the sentence
template describing that type, for example "#Drug1 may increase the anticoagulant
activities of #Drug2." `ddi/data.py::read_local_tab` strips the literal quote characters
the published file wraps its text columns in.

On first use the pipeline builds a featurisation cache at `data/prepared_*.pkl` (RDKit
molecular graphs and Morgan fingerprints). This is automatic and is reused by later runs,
so only the first run pays the cost. Neither the raw file nor the cache is in the
repository; both are regenerated on demand.

### 2.2 PubChem compound titles (optional, already included)

The DrugBank benchmark ships IDs and SMILES but **no drug names**, so without a lookup
table the interface could only accept identifiers like `DB00945`. Names are retrieved
from PubChem.

| | |
|---|---|
| Source | PubChem PUG REST API, `https://pubchem.ncbi.nlm.nih.gov/rest/pug` |
| Access | public; no account or API key; PubChem asks for at most 5 requests/second |
| Used for | the Gradio interface's name input and prediction labels |
| Affects results | no — not used in training, evaluation or any reported metric |
| In this repository | yes, as `data/drug_names.csv` (1,706 rows: `drug_id,name,source`) |

**Nothing needs fetching.** `data/drug_names.csv` is already included, so names resolve
offline and predictions are labelled `Aspirin (DB00945)`.

To rebuild it from scratch (about 10 minutes, no API key):

```bash
python scripts/fetch_drug_names.py
python scripts/fetch_drug_names.py --delay 0.3   # slower, if rate-limited
```

How the lookup works, and what it covers:

- PubChem indexes DrugBank IDs as compound synonyms, so each ID is resolved through
  `/compound/name/<DrugBank ID>/property/Title/JSON`. This answered for **1,699 of
  1,706** compounds.
- Where the ID is not indexed, the script falls back to a structure lookup, POSTing the
  SMILES to `/compound/smiles/property/Title/JSON`. This covered **6** more. The ID route
  is tried first because structure matching returns worse names — a SMILES lookup for
  metformin returns the brand-derived "Actmetformin".
- **1 compound, `DB08913`, has no PubChem compound title** and must be typed as an ID in
  the interface. This affects typing only: it is featurised, trained on and evaluated
  exactly like every other compound.
- Only the dataset's own public DrugBank IDs and SMILES are sent to PubChem, under a
  generic user agent. Requests are spaced by `--delay` (0.22 s default) to stay inside
  PubChem's rate limit, and the table is written incrementally so an interrupted run
  resumes where it stopped.

Names are matched ignoring case and punctuation, so `ibuprofen` finds
`Ibuprofen, (+-)-`. Ambiguous names are never guessed at: `cisatracurium` (DB00565,
DB13450) returns the candidate IDs rather than a prediction. Without this table the
interface still works, accepting DrugBank IDs and raw SMILES.

## 3. Running the experiments

Check the pipeline first — a 4,000-pair, 2-epoch subsample that exercises every stage in
a few minutes on CPU:

```bash
python run_all.py --quick
```

Then the full study, which trains all four runs (GAT and Random Forest, each on the cold
and random splits):

```bash
python run_all.py
```

Useful options:

| Option | Effect |
|---|---|
| `--only gat_cold rf_cold gat_random rf_random` | run a subset instead of all four |
| `--epochs N` | override the 40-epoch budget |
| `--batch-size N` | override the batch size |
| `--seed N` | change the seed (all reported runs use the default, 42) |
| `--fusion rich` | use the richer pair-fusion head instead of plain concatenation |
| `--out-dir DIR` | write results somewhere other than `results/` |
| `--data-dir DIR` | read the dataset from somewhere other than `data/` |
| `--num-workers N` | dataloader workers; 4 on Colab, 0 on Windows |
| `--no-plots` | skip figure generation |

Every hyperparameter lives in one place, the `Config` dataclass in `ddi/config.py`, so a
configuration can be reproduced by reading that file alongside the command above.

### Rebuilding the analysis without retraining

`run_all.py` analyses only the runs executed in that process, so completing one
experiment later would leave a partial set of outputs. `rebuild_report.py` reads each run
directory's saved config, labels and probabilities, recomputes the analysis, and rewrites
the combined figures and summary table instead:

```bash
python run_all.py --only gat_cold --epochs 100   # train one run
python rebuild_report.py                         # fold it in with the others
```

This requires `results/<run>/test_probs.npy` for each run, which is not included because
the four matrices are about 22 MB each. Run an experiment once before using it.

### Supporting analyses

```bash
python scripts/leakage_audit.py                  # verifies the drug-disjoint split
python scripts/trivial_baselines.py              # majority-class and random references
python scripts/trivial_baselines.py results/rf_cold
```

## 4. What a run produces

Written under `results/` (or `--out-dir`):

- `summary_metrics.csv` — accuracy, macro F1, macro precision, macro recall and macro
  AUPRC for every run
- `figures/` — 8 PNGs: model comparison, precision-recall curves, two rarity-tier
  charts, unseen-drug strata, structural-novelty bins, and a training curve per GAT run
- one directory per run (`gat_cold`, `rf_cold`, `gat_random`, `rf_random`) holding
  `config.json`, `test_metrics.json`, `test_labels.npy`, `test_probs.npy`, and the
  analysis tables — `per_class_metrics.csv`, `rarity_tier_metrics.csv`,
  `unseen_stratum_metrics.csv`, `per_unseen_drug.csv`, `novelty_bin_metrics.csv`,
  `rarity_by_novelty.csv` — plus `best_model.pt` and `history.json` for the GAT runs
- `leakage_audit.csv`, if the audit script was run

## 5. Running inference

A Gradio interface scores arbitrary drug pairs with a trained model:

```bash
python app.py                                    # serves results/gat_cold
python app.py --run-dir results/gat_random
python app.py --port 7861
```

Open the printed local URL, then enter up to 8 drugs as names, DrugBank IDs or raw
SMILES. Every pair is scored, and the most likely interaction types are listed with the
model's confidence, the plain-English effect, and whether each drug was seen in training.

Measured accuracy is not shown on screen — it is in `results/summary_metrics.csv`. On the
drug-disjoint split the model is wrong more often than not, so confident-looking rows
should be read with those numbers in mind. This is a research demo, not a drug-safety
tool.

To score pairs programmatically instead:

```python
from ddi.predict import Predictor

p = Predictor("results/gat_cold")
print(p.predict_pair("aspirin", "warfarin", top_k=3))
```
