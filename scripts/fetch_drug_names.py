"""Build data/drug_names.csv: DrugBank ID -> drug name, from PubChem.

The DDI dataset ships IDs and SMILES but no names, so the interface can only
accept IDs until this table exists. PubChem indexes DrugBank IDs as compound
synonyms, which gives cleaner names than matching on structure (a SMILES lookup
for metformin, for example, returns the brand-derived "Actmetformin").

Run once; the table is then used offline:

    python scripts/fetch_drug_names.py

Only the dataset's own public DrugBank IDs and SMILES are sent to PubChem.
Writes incrementally, so an interrupted run resumes where it stopped.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
import urllib.parse
import urllib.request

import pandas as pd

BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
# Deliberately generic: no personal or project-identifying details go out.
HEADERS = {"User-Agent": "ddi-project/1.0"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--delay", type=float, default=0.22,
                   help="seconds between requests; PubChem asks for <=5/s")
    return p.parse_args()


def _get(url: str, data: bytes | None = None):
    req = urllib.request.Request(url, data=data, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def _title_by_id(drug_id: str) -> str | None:
    d = _get(f"{BASE}/compound/name/{drug_id}/property/Title/JSON")
    return d["PropertyTable"]["Properties"][0].get("Title")


def _title_by_smiles(smiles: str) -> str | None:
    # POST: SMILES contain characters that cannot sit in a URL path.
    body = urllib.parse.urlencode({"smiles": smiles}).encode()
    d = _get(f"{BASE}/compound/smiles/property/Title/JSON", data=body)
    return d["PropertyTable"]["Properties"][0].get("Title")


def resolve(drug_id: str, smiles: str) -> tuple[str | None, str]:
    """Try the ID route first, then structure; report which one answered."""
    for attempt in range(3):
        try:
            return _title_by_id(drug_id), "drugbank_id"
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    for attempt in range(2):
        try:
            return _title_by_smiles(smiles), "smiles"
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return None, "unresolved"


def load_catalog(data_dir: str) -> dict:
    """DrugBank ID -> SMILES for every drug in the raw dataset."""
    path = os.path.join(data_dir, "drugbank.tab")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found; run the pipeline once first")
    df = pd.read_csv(path, sep="\t", usecols=["ID1", "ID2", "X1", "X2"])
    catalog: dict = {}
    for col_id, col_smi in (("ID1", "X1"), ("ID2", "X2")):
        for did, smi in zip(df[col_id], df[col_smi]):
            catalog.setdefault(str(did).strip('"'), str(smi).strip('"'))
    return catalog


def main():
    args = parse_args()
    catalog = load_catalog(args.data_dir)
    out_path = os.path.join(args.data_dir, "drug_names.csv")

    already = set()
    if os.path.exists(out_path):
        with open(out_path, newline="", encoding="utf-8") as fh:
            already = {row["drug_id"] for row in csv.DictReader(fh)}
    todo = [d for d in sorted(catalog) if d not in already]
    print(f"{len(catalog)} drugs, {len(already)} resolved, {len(todo)} to fetch")

    existed = os.path.exists(out_path)
    with open(out_path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if not existed:
            writer.writerow(["drug_id", "name", "source"])
        for i, drug_id in enumerate(todo, 1):
            name, source = resolve(drug_id, catalog[drug_id])
            writer.writerow([drug_id, name or "", source])
            fh.flush()                      # so an interrupted run loses nothing
            if i % 100 == 0:
                print(f"  {i}/{len(todo)}", flush=True)
            time.sleep(args.delay)

    with open(out_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    named = sum(1 for r in rows if r["name"])
    print(f"\n{named} of {len(rows)} drugs named -> {out_path}")


if __name__ == "__main__":
    main()
