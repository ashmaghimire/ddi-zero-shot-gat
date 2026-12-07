"""Inference for a trained Siamese GAT: drug pairs in, interaction types out.

Loads a finished run (checkpoint + the cached dataset that defines its label
space) and scores arbitrary drug pairs given as DrugBank IDs or raw SMILES.
Used by `app.py`; also usable on its own:

    from ddi.predict import Predictor
    p = Predictor("results/gat_cold")
    p.predict_pair("DB00460", "DB04571", top_k=3)
"""
from __future__ import annotations

import glob
import json
import os
import pickle
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch

from .config import Config
from .featurize import ATOM_FEAT_DIM, BOND_FEAT_DIM, smiles_to_graph
from .models import SiameseGAT


# ---------------------------------------------------------------------------
# Interaction-type descriptions (the raw dataset's "Map" column)
# ---------------------------------------------------------------------------
def load_label_descriptions(data_dir: str = "data") -> Dict[int, str]:
    """Read the readable sentence for each interaction type from drugbank.tab.

    Args:
        data_dir (str): Directory holding the raw dataset.

    Returns:
        Dict[int, str]: Raw interaction-type id to its sentence template, e.g.
            "#Drug1 may increase the anticoagulant activities of #Drug2". Empty
            when the raw file is absent, so a prediction still reports type ids.
    """
    path = os.path.join(data_dir, "drugbank.tab")
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path, sep="\t", usecols=["Y", "Map"]).drop_duplicates("Y")
    return {int(y): str(m).strip('"') for y, m in zip(df.Y, df.Map)}


def load_drug_catalog(data_dir: str = "data") -> Dict[str, str]:
    """Collect every drug's structure from the raw pair table.

    Args:
        data_dir (str): Directory holding the raw dataset.

    Returns:
        Dict[str, str]: DrugBank ID to SMILES. A drug appears in both the ID1 and
            ID2 columns, so the first occurrence wins and the rest are skipped.
    """
    path = os.path.join(data_dir, "drugbank.tab")
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path, sep="\t", usecols=["ID1", "ID2", "X1", "X2"])
    catalog: Dict[str, str] = {}
    for col_id, col_smi in (("ID1", "X1"), ("ID2", "X2")):
        for did, smi in zip(df[col_id], df[col_smi]):
            catalog.setdefault(str(did).strip('"'), str(smi).strip('"'))
    return catalog


def normalise_name(text: str) -> str:
    """Reduce a drug name to a lookup key.

    Args:
        text (str): Name as typed or as the name table spells it.

    Returns:
        str: Lowercase alphanumerics only, so "Ibuprofen, (+-)-" and "ibuprofen"
            collapse to the same key.
    """
    return "".join(c for c in text.lower() if c.isalnum())


def load_drug_names(data_dir: str = "data") -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    """Read the optional name table built by scripts/fetch_drug_names.py.

    Args:
        data_dir (str): Directory holding `drug_names.csv`.

    Returns:
        Tuple[Dict[str, str], Dict[str, List[str]]]: Name by DrugBank ID, and
            DrugBank IDs by normalised name. Both are empty when the file is
            absent, which only means the interface accepts IDs and SMILES alone.
    """
    path = os.path.join(data_dir, "drug_names.csv")
    if not os.path.exists(path):
        return {}, {}
    df = pd.read_csv(path).fillna("")
    name_by_id: Dict[str, str] = {}
    ids_by_name: Dict[str, List[str]] = {}
    for did, name in zip(df.drug_id, df.name):
        did, name = str(did).strip(), str(name).strip()
        if not name:
            continue
        name_by_id[did] = name
        variants = {name}
        # Also index the part before a comma, so "Ibuprofen, (+-)-" is reachable
        # as "Ibuprofen" -- but only when that prefix is itself name-like, or
        # IUPAC names like "3,5-Pyridinedicarboxylic acid, ..." would register
        # the bare locant "3" as a lookup key.
        prefix = name.split(",")[0]
        if sum(c.isalpha() for c in prefix) >= 3:
            variants.add(prefix)
        for variant in variants:
            key = normalise_name(variant)
            if not key:
                continue
            bucket = ids_by_name.setdefault(key, [])
            if did not in bucket:          # one entry per drug, not per variant
                bucket.append(did)
    return name_by_id, ids_by_name


@dataclass
class PairPrediction:
    """One scored drug pair."""
    drug_a: str
    drug_b: str
    top_labels: List[int]          # raw interaction-type ids, most likely first
    top_probs: List[float]
    descriptions: List[str]
    a_in_training: bool            # was this drug seen during training?
    b_in_training: bool

    @property
    def max_prob(self) -> float:
        """Probability of the most likely type, the model's confidence."""
        return self.top_probs[0] if self.top_probs else float("nan")


class Predictor:
    """A trained run, ready to score new pairs.

    Args:
        run_dir (str): A finished run directory, holding `config.json` and
            `best_model.pt`.
        data_dir (str): Directory with the raw dataset and the prepared cache.
        device (Optional[str]): Override the device; defaults to CUDA when
            available, so the same code serves the app on a CPU-only machine.

    Raises:
        FileNotFoundError: If the run has no config, no checkpoint, or the data
            directory holds no prepared cache to recover the label space from.
    """

    def __init__(self, run_dir: str = "results/gat_cold", data_dir: str = "data",
                 device: Optional[str] = None):
        self.run_dir = run_dir
        self.data_dir = data_dir

        cfg_path = os.path.join(run_dir, "config.json")
        if not os.path.exists(cfg_path):
            raise FileNotFoundError(
                f"no config.json in {run_dir}; train a model first "
                f"(python run_all.py --only gat_cold)")
        with open(cfg_path) as fh:
            raw_cfg = json.load(fh)

        # Rebuild the Config this run used, keeping only real Config fields.
        fields = set(Config.__dataclass_fields__)
        self.cfg = Config(**{k: v for k, v in raw_cfg.items()
                             if k in fields and k not in ("frac", "rarity_tiers")})
        self.cfg.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.cfg.data_dir = data_dir

        self._load_label_space()
        self._load_model()
        self.descriptions = load_label_descriptions(data_dir)
        self.catalog = load_drug_catalog(data_dir)
        self.name_by_id, self.ids_by_name = load_drug_names(data_dir)
        self._graph_cache: Dict[str, object] = {}

    # -- setup ------------------------------------------------------------
    def _load_label_space(self) -> None:
        """Recover the label space and training drug set from the dataset cache.

        The checkpoint stores weights only, so the mapping from output column
        back to a DrugBank interaction type lives in the prepared cache. Without
        it an output column cannot be named, which is why a missing cache raises
        rather than falling back to raw column indices.
        """
        key = (f"{self.cfg.dataset}_{self.cfg.split}_{self.cfg.seed}_"
               f"{self.cfg.max_pairs}_{self.cfg.max_atoms}")
        path = os.path.join(self.data_dir, f"prepared_{key}.pkl")
        if not os.path.exists(path):           # fall back to any cache present
            found = sorted(glob.glob(os.path.join(self.data_dir, "prepared_*.pkl")))
            if not found:
                raise FileNotFoundError(
                    f"no prepared dataset cache in {self.data_dir}; run the "
                    f"pipeline once so the label space is known")
            path = found[0]
        with open(path, "rb") as fh:
            data = pickle.load(fh)
        self.inv_label_map = data.inv_label_map      # 0..C-1 -> raw label
        self.num_classes = data.num_classes
        self.train_drugs = data.train_drugs
        self.train_smiles = {
            s for df in (data.splits["train"],) for s in (*df.Drug1, *df.Drug2)
        }

    def _load_model(self) -> None:
        """Rebuild the architecture from this run's config and load its weights."""
        ckpt_path = os.path.join(self.run_dir, "best_model.pt")
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"no best_model.pt in {self.run_dir}")
        self.model = SiameseGAT(ATOM_FEAT_DIM, BOND_FEAT_DIM,
                                self.num_classes, self.cfg).to(self.cfg.device)
        ckpt = torch.load(ckpt_path, map_location=self.cfg.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.trained_epoch = ckpt.get("epoch")

    # -- helpers ----------------------------------------------------------
    def resolve(self, text: str) -> Tuple[Optional[str], Optional[str], str]:
        """Turn one typed token into a drug the model can score.

        Args:
            text (str): A DrugBank ID, a drug name, or a SMILES string.

        Returns:
            Tuple[Optional[str], Optional[str], str]: The DrugBank ID when the
                token identified a dataset drug, the SMILES to featurise, and an
                explanation when nothing could be resolved. A SMILES not in the
                dataset still scores, with no ID: that is the zero-shot path.
        """
        token = text.strip().strip('"')
        if not token:
            return None, None, "empty input"
        upper = token.upper()
        if upper in self.catalog:                       # a DrugBank ID
            return upper, self.catalog[upper], ""
        if upper.startswith("DB") and upper[2:].isdigit():
            return None, None, f"{upper} is not in this dataset"

        # A drug name, if the optional name table was built.
        hits = self.ids_by_name.get(normalise_name(token), [])
        hits = [d for d in hits if d in self.catalog]
        if len(hits) == 1:
            return hits[0], self.catalog[hits[0]], ""
        if len(hits) > 1:
            # Ambiguous names must not be guessed at: name the candidates.
            listed = ", ".join(f"{d} ({self.name_by_id.get(d, '?')})" for d in hits[:6])
            return None, None, (f"'{token}' matches {len(hits)} drugs in this "
                                f"dataset - use a DrugBank ID: {listed}")

        if smiles_to_graph(token, max_atoms=self.cfg.max_atoms) is not None:
            return None, token, ""                      # usable SMILES
        hint = ("DrugBank ID, drug name or SMILES" if self.ids_by_name
                else "DrugBank ID or SMILES")
        return None, None, f"could not read '{token}' as a {hint}"

    def label_for(self, drug_id: Optional[str], fallback: str) -> str:
        """Format a drug for display.

        Args:
            drug_id (Optional[str]): DrugBank ID, or None for a raw SMILES.
            fallback (str): What to show when there is no ID, normally the SMILES
                the user typed.

        Returns:
            str: "Name (DB00001)" when both are known, else the ID or fallback.
        """
        if drug_id is None:
            return fallback
        name = self.name_by_id.get(drug_id)
        return f"{name} ({drug_id})" if name else drug_id

    def _graph(self, smiles: str):
        """Featurise a molecule, memoised: the app re-scores the same drugs often."""
        if smiles not in self._graph_cache:
            self._graph_cache[smiles] = smiles_to_graph(
                smiles, max_atoms=self.cfg.max_atoms)
        return self._graph_cache[smiles]

    def seen_in_training(self, drug_id: Optional[str], smiles: str) -> bool:
        """Report whether the model met this compound during training.

        Args:
            drug_id (Optional[str]): DrugBank ID, if the token resolved to one.
            smiles (str): The structure being scored.

        Returns:
            bool: True if either the ID or the structure appears in the training
                split. The structure is checked too, so pasting a training drug's
                SMILES is not reported as a novel compound.
        """
        if drug_id is not None and drug_id in self.train_drugs:
            return True
        return smiles in self.train_smiles

    # -- prediction -------------------------------------------------------
    @torch.no_grad()
    def predict_batch(self, pairs: List[Tuple[str, str, str, str]],
                      top_k: int = 3) -> List[PairPrediction]:
        """Score several pairs in one forward pass.

        Args:
            pairs (List[Tuple[str, str, str, str]]): Each entry is
                (label_a, smiles_a, label_b, smiles_b); the labels are carried
                through to the output only for display.
            top_k (int): How many interaction types to return per pair.

        Returns:
            List[PairPrediction]: One per input pair, in input order. Output
                columns are translated back to raw DrugBank type ids through
                `inv_label_map` before anything is reported.
        """
        if not pairs:
            return []
        ga = Batch.from_data_list([self._graph(p[1]) for p in pairs]).to(self.cfg.device)
        gb = Batch.from_data_list([self._graph(p[3]) for p in pairs]).to(self.cfg.device)
        probs = torch.softmax(self.model(ga, gb), dim=-1).cpu().numpy()

        k = min(top_k, probs.shape[1])
        out = []
        for row, (la, sa, lb, sb) in zip(probs, pairs):
            idx = np.argsort(-row)[:k]
            raw = [int(self.inv_label_map[int(i)]) for i in idx]
            out.append(PairPrediction(
                drug_a=la, drug_b=lb,
                top_labels=raw,
                top_probs=[float(row[i]) for i in idx],
                descriptions=[self.descriptions.get(r, f"interaction type {r}")
                              for r in raw],
                a_in_training=self.seen_in_training(
                    la if la.upper() in self.catalog else None, sa),
                b_in_training=self.seen_in_training(
                    lb if lb.upper() in self.catalog else None, sb),
            ))
        return out

    def predict_pair(self, a: str, b: str, top_k: int = 3) -> PairPrediction:
        """Score one pair given as two typed tokens.

        Args:
            a (str): First drug, as an ID, name or SMILES.
            b (str): Second drug, same forms.
            top_k (int): How many interaction types to return.

        Returns:
            PairPrediction: The scored pair.

        Raises:
            ValueError: With `resolve`'s explanation when either token could not
                be read as a drug.
        """
        ida, sa, msg_a = self.resolve(a)
        idb, sb, msg_b = self.resolve(b)
        if sa is None:
            raise ValueError(msg_a)
        if sb is None:
            raise ValueError(msg_b)
        return self.predict_batch([(ida or a, sa, idb or b, sb)], top_k)[0]
