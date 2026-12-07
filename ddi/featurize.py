"""SMILES -> PyTorch Geometric graph featurisation (RDKit).

Atoms are nodes, bonds are edges. Bond features are kept because GATConv can
consume them via `edge_dim`, which lets attention depend on bond order /
aromaticity -- exactly the "reactive functional group" signal the proposal
argues GAT should pick up.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from torch_geometric.data import Data

RDLogger.DisableLog("rdApp.*")

# Elements covering essentially all FDA-approved small molecules.
ATOM_LIST = [
    "C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Si",
    "Se", "As", "Na", "K", "Li", "Ca", "Mg", "Zn", "Fe", "Al", "H",
]
DEGREES = [0, 1, 2, 3, 4, 5]
NUM_HS = [0, 1, 2, 3, 4]
CHARGES = [-2, -1, 0, 1, 2]
HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]

ATOM_FEAT_DIM = (
    len(ATOM_LIST) + 1 + len(DEGREES) + 1 + len(NUM_HS) + 1
    + len(CHARGES) + 1 + len(HYBRIDIZATIONS) + 1 + 3
)
BOND_FEAT_DIM = len(BOND_TYPES) + 1 + 3


def _one_hot(value, choices: List) -> List[int]:
    """Encode a value against a fixed vocabulary, with an 'other' bucket.

    Args:
        value: The atom or bond property to encode.
        choices (List): Known values, in feature order.

    Returns:
        List[int]: Length len(choices) + 1. The trailing slot absorbs anything
            unlisted, so a rare element never raises during featurisation.
    """
    vec = [0] * (len(choices) + 1)
    try:
        vec[choices.index(value)] = 1
    except ValueError:
        vec[-1] = 1
    return vec


def atom_features(atom: Chem.Atom) -> List[float]:
    """Describe one atom as a feature vector.

    Args:
        atom (Chem.Atom): RDKit atom.

    Returns:
        List[float]: Length `ATOM_FEAT_DIM`. Five one-hot blocks for element,
            degree, hydrogen count, formal charge and hybridisation, then
            aromaticity, ring membership and scaled mass.
    """
    return (
        _one_hot(atom.GetSymbol(), ATOM_LIST)
        + _one_hot(atom.GetDegree(), DEGREES)
        + _one_hot(atom.GetTotalNumHs(), NUM_HS)
        + _one_hot(atom.GetFormalCharge(), CHARGES)
        + _one_hot(atom.GetHybridization(), HYBRIDIZATIONS)
        + [
            float(atom.GetIsAromatic()),
            float(atom.IsInRing()),
            float(atom.GetMass() * 0.01),
        ]
    )


def bond_features(bond: Chem.Bond) -> List[float]:
    """Describe one bond as a feature vector.

    Args:
        bond (Chem.Bond): RDKit bond.

    Returns:
        List[float]: Length `BOND_FEAT_DIM`. Bond type one-hot, then conjugation,
            ring membership and whether any stereochemistry is defined.
    """
    return (
        _one_hot(bond.GetBondType(), BOND_TYPES)
        + [
            float(bond.GetIsConjugated()),
            float(bond.IsInRing()),
            float(bond.GetStereo() != Chem.rdchem.BondStereo.STEREONONE),
        ]
    )


def smiles_to_graph(smiles: str, max_atoms: int = 100) -> Optional[Data]:
    """Convert a SMILES string into a PyG graph.

    Args:
        smiles (str): The molecule.
        max_atoms (int): Upper bound on heavy atoms; larger molecules are dropped
            so a handful of polymers cannot dictate batch memory.

    Returns:
        Optional[Data]: Graph with atom features, both bond directions and bond
            features, or None when the SMILES is unparseable, empty or too large.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0 or mol.GetNumAtoms() > max_atoms:
        return None

    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)

    src, dst, eattr = [], [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        feats = bond_features(bond)
        # Both directions are stored because message passing is directional: with
        # one entry per bond, information would only ever flow one way along it.
        src += [i, j]
        dst += [j, i]
        eattr += [feats, feats]

    # A single-atom molecule such as a lithium salt has no bonds, and an empty
    # edge_index would break batching, so it gets one zero-featured self-loop.
    if len(src) == 0:
        src, dst = [0], [0]
        eattr = [[0.0] * BOND_FEAT_DIM]

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_attr = torch.tensor(eattr, dtype=torch.float)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def featurize_smiles_dict(
    smiles_list: List[str], max_atoms: int = 100, verbose: bool = True
) -> Dict[str, Data]:
    """Featurise each unique SMILES once; pairs then reference these graphs.

    Args:
        smiles_list (List[str]): SMILES, with repeats; one entry per drug per pair.
        max_atoms (int): Passed to `smiles_to_graph`.
        verbose (bool): Print how many molecules were kept and dropped.

    Returns:
        Dict[str, Data]: SMILES to graph, excluding molecules that failed.
    """
    graphs: Dict[str, Data] = {}
    # Remember failures too: the caller passes one entry per drug per pair, so
    # without this a bad molecule is re-parsed and re-counted on every occurrence.
    failed: set = set()
    for smi in smiles_list:
        if smi in graphs or smi in failed:
            continue
        g = smiles_to_graph(smi, max_atoms=max_atoms)
        if g is None:
            failed.add(smi)
            continue
        graphs[smi] = g
    if verbose:
        total = len(graphs) + len(failed)
        print(f"  featurised {len(graphs)} of {total} distinct molecules "
              f"({len(failed)} dropped: unparseable or over the "
              f"{max_atoms}-atom cap)")
    return graphs


# --------------------------------------------------------------------------
# Morgan fingerprints -- used by the Random Forest baseline and by the
# Tanimoto-novelty analysis of unseen drugs.
# --------------------------------------------------------------------------
def morgan_fingerprint(smiles: str, n_bits: int = 2048, radius: int = 2) -> Optional[np.ndarray]:
    """Hash a molecule's circular substructures into a fixed bit vector.

    Args:
        smiles (str): The molecule.
        n_bits (int): Fingerprint width.
        radius (int): How many bonds out from each atom to describe.

    Returns:
        Optional[np.ndarray]: uint8 vector of length `n_bits`, or None if the
            SMILES is unparseable. No atom cap applies, so a molecule too large
            to featurise as a graph still has a fingerprint.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    fp = gen.GetFingerprintAsNumPy(mol)
    return fp.astype(np.uint8)


def fingerprint_dict(
    smiles_list: List[str], n_bits: int = 2048, radius: int = 2
) -> Dict[str, np.ndarray]:
    """Fingerprint each unique SMILES once.

    Args:
        smiles_list (List[str]): SMILES, with repeats.
        n_bits (int): Fingerprint width.
        radius (int): Morgan radius.

    Returns:
        Dict[str, np.ndarray]: SMILES to fingerprint, excluding failures.
    """
    out: Dict[str, np.ndarray] = {}
    for smi in smiles_list:
        if smi in out:
            continue
        fp = morgan_fingerprint(smi, n_bits=n_bits, radius=radius)
        if fp is not None:
            out[smi] = fp
    return out


def tanimoto_matrix(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Compute Tanimoto similarity between every query and reference fingerprint.

    Args:
        query (np.ndarray): Fingerprints, shape (n, bits).
        reference (np.ndarray): Fingerprints to compare against, shape (m, bits).

    Returns:
        np.ndarray: Similarities, shape (n, m).
    """
    q = query.astype(np.float32)
    r = reference.astype(np.float32)
    # Intersection and union are obtained as one matrix product rather than per
    # pair, which is what makes 500+ drugs against 1,100 tractable.
    inter = q @ r.T
    q_sum = q.sum(axis=1, keepdims=True)
    r_sum = r.sum(axis=1, keepdims=True).T
    union = q_sum + r_sum - inter
    union[union == 0] = 1.0        # two all-zero fingerprints score 0, not NaN
    return inter / union
