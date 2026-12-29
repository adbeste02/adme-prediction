"""
Turn SMILES strings into numeric feature matrices.

Three representations, so the baseline can show what each contributes:

  descriptors   ~15 interpretable whole-molecule properties
  fingerprint   2048-bit Morgan fingerprint (substructure presence)
  combined      both concatenated

A model cannot read a molecule. Everything downstream depends on this file,
so it is worth understanding: the choice of representation constrains what
the model can possibly learn. Descriptors summarize the molecule globally and
throw away structure; fingerprints record local substructures and throw away
global arrangement.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

# Interpretable descriptors, chosen because a chemist can reason about each
# one's relationship to lipophilicity. Not an exhaustive list -- RDKit offers
# over 200 -- but a defensible, explainable subset.
DESCRIPTORS = {
    "MolWt": Descriptors.MolWt,
    "MolLogP": Descriptors.MolLogP,
    "TPSA": Descriptors.TPSA,
    "NumHDonors": Descriptors.NumHDonors,
    "NumHAcceptors": Descriptors.NumHAcceptors,
    "NumRotatableBonds": Descriptors.NumRotatableBonds,
    "RingCount": Descriptors.RingCount,
    "NumAromaticRings": Descriptors.NumAromaticRings,
    "FractionCSP3": Descriptors.FractionCSP3,
    "HeavyAtomCount": Descriptors.HeavyAtomCount,
    "MolMR": Descriptors.MolMR,              # molar refractivity ~ polarizability
    "NumHeteroatoms": Descriptors.NumHeteroatoms,
    "NHOHCount": Descriptors.NHOHCount,
    "NOCount": Descriptors.NOCount,
    "BalabanJ": Descriptors.BalabanJ,        # topological connectivity index
}

FP_RADIUS = 2
FP_BITS = 2048

# Built once and reused: creating a generator per molecule is slow.
_FP_GEN = rdFingerprintGenerator.GetMorganGenerator(
    radius=FP_RADIUS, fpSize=FP_BITS
)


def descriptor_names() -> list[str]:
    return list(DESCRIPTORS)


def feature_names(kind: str) -> list[str]:
    """Column names for the matrix returned by featurize()."""
    fp = [f"fp_{i}" for i in range(FP_BITS)]
    if kind == "descriptors":
        return descriptor_names()
    if kind == "fingerprint":
        return fp
    if kind == "combined":
        return fp + descriptor_names()
    raise ValueError(f"unknown kind {kind!r}")


def _one_molecule(smiles: str, kind: str) -> np.ndarray | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    parts = []
    if kind in ("fingerprint", "combined"):
        parts.append(np.array(_FP_GEN.GetFingerprint(mol), dtype=np.float64))
    if kind in ("descriptors", "combined"):
        values = []
        for fn in DESCRIPTORS.values():
            try:
                values.append(float(fn(mol)))
            except Exception:
                # A few descriptors fail on unusual molecules (BalabanJ on
                # disconnected structures, for instance). Record NaN rather
                # than dropping the molecule; the model can handle it or you
                # can impute later.
                values.append(np.nan)
        parts.append(np.array(values, dtype=np.float64))

    return np.concatenate(parts)


def featurize(
    smiles: pd.Series | list[str], kind: str = "combined", verbose: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """
    Featurize a list of SMILES.

    Returns (X, keep_mask). The mask marks which inputs were parseable, so
    the caller can subset the target values to match. Molecules are never
    silently dropped -- a missing row in X always has a corresponding False
    in the mask.
    """
    smiles = list(smiles)
    rows, mask = [], []

    for smi in smiles:
        features = _one_molecule(smi, kind)
        mask.append(features is not None)
        if features is not None:
            rows.append(features)

    X = np.vstack(rows) if rows else np.empty((0, len(feature_names(kind))))
    mask = np.array(mask)

    if verbose:
        n_failed = (~mask).sum()
        nan_cells = np.isnan(X).sum()
        print(f"  featurized {X.shape[0]:,} molecules -> {X.shape[1]:,} features ({kind})")
        if n_failed:
            print(f"  !! {n_failed} SMILES could not be parsed and were dropped")
        if nan_cells:
            print(f"  !! {nan_cells} NaN descriptor values (unusual structures)")

    return X, mask


def featurize_frame(
    df: pd.DataFrame, kind: str = "combined", verbose: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Featurize a dataframe with 'Drug' and 'Y' columns; returns (X, y)."""
    X, mask = featurize(df["Drug"], kind=kind, verbose=verbose)
    y = df["Y"].to_numpy(dtype=float)[mask]
    return X, y


if __name__ == "__main__":
    # Quick self-check on a few familiar molecules.
    examples = {
        "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
        "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "not a molecule": "this is not smiles",
    }
    for kind in ("descriptors", "fingerprint", "combined"):
        X, mask = featurize(examples.values(), kind=kind)
        print(f"  mask: {mask}\n")

    X, _ = featurize(["CC(=O)Oc1ccccc1C(=O)O"], kind="descriptors", verbose=False)
    print("Aspirin descriptors:")
    for name, value in zip(descriptor_names(), X[0]):
        print(f"  {name:<20} {value:>10.3f}")
