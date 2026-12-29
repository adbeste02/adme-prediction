"""
Phase 1, part 2: load the lipophilicity dataset and look at it before
modeling anything.

Run it:
    python explore_dataset.py

This version does not use PyTDC. TDC's download link for this dataset is
returning an error page instead of data, so the dataset is fetched directly
from a public mirror of MoleculeNet and the scaffold split is implemented
here. That is arguably better for the project: scaffold splitting is the
methodological core of the whole thing, so it is worth having the code in
front of you rather than hidden behind a library call.

Dataset: 4,200 compounds from ChEMBL with experimental octanol/water
distribution coefficients (logD at pH 7.4). Originally curated by
AstraZeneca and distributed as part of MoleculeNet.

What this answers: how big is the dataset, what does the target look like,
what kind of molecules are in it, and -- most importantly -- how different
are the scaffold and random splits?
"""

from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

OUT_DIR = Path("output")
DATA_DIR = Path("data")
CSV_PATH = DATA_DIR / "lipophilicity.csv"
URL = (
    "https://raw.githubusercontent.com/GLambard/Molecules_Dataset_Collection/"
    "master/latest/Lipophilicity.csv"
)


def download() -> pd.DataFrame:
    """Fetch the CSV once, then read from disk on later runs."""
    DATA_DIR.mkdir(exist_ok=True)

    if not CSV_PATH.exists():
        print(f"Downloading from {URL}")
        response = requests.get(URL, timeout=60)
        response.raise_for_status()
        # Validate before saving: a broken link returns an HTML error page
        # with a 200 status, which is exactly how the TDC download failed.
        if not response.text.lstrip().lower().startswith((",cmpd", "cmpd")):
            raise RuntimeError(
                f"Expected a CSV, got {len(response.content):,} bytes starting "
                f"with {response.text[:60]!r}. The URL may have moved."
            )
        CSV_PATH.write_bytes(response.content)
        print(f"  saved {CSV_PATH.stat().st_size:,} bytes to {CSV_PATH}")
    else:
        print(f"Reading cached {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    # Standardize to the column names used throughout the project.
    df = df.rename(columns={"smiles": "Drug", "exp": "Y"})[["CMPD_CHEMBLID", "Drug", "Y"]]
    return df


def murcko_scaffold(smiles: str) -> str | None:
    """
    The molecule's structural core: ring systems plus the linkers joining
    them, with side chains stripped off. Two molecules with the same scaffold
    are variations on one chemical theme.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol)


def scaffold_split(
    df: pd.DataFrame, frac_train=0.8, frac_valid=0.1
) -> dict[str, pd.DataFrame]:
    """
    Split so that no scaffold appears in more than one set.

    Molecules are grouped by scaffold, groups are sorted largest first, and
    each whole group is assigned to train, then valid, then test as each
    fills up. Because entire groups move together, the test set contains
    chemistry the model has never seen -- which is the point. Sorting by size
    is the standard deterministic convention (no random seed needed).
    """
    groups = defaultdict(list)
    for idx, smiles in zip(df.index, df["Drug"]):
        scaffold = murcko_scaffold(smiles)
        if scaffold is not None:
            groups[scaffold].append(idx)

    ordered = sorted(groups.values(), key=len, reverse=True)

    n = len(df)
    n_train, n_valid = int(frac_train * n), int(frac_valid * n)
    train_idx, valid_idx, test_idx = [], [], []

    for group in ordered:
        if len(train_idx) + len(group) <= n_train:
            train_idx += group
        elif len(valid_idx) + len(group) <= n_valid:
            valid_idx += group
        else:
            test_idx += group

    return {
        "train": df.loc[train_idx],
        "valid": df.loc[valid_idx],
        "test": df.loc[test_idx],
    }


def random_split(
    df: pd.DataFrame, frac_train=0.8, frac_valid=0.1, seed=42
) -> dict[str, pd.DataFrame]:
    """The naive split, included only so its optimism can be measured."""
    rng = np.random.default_rng(seed)
    shuffled = df.iloc[rng.permutation(len(df))]
    n = len(df)
    a, b = int(frac_train * n), int((frac_train + frac_valid) * n)
    return {
        "train": shuffled.iloc[:a],
        "valid": shuffled.iloc[a:b],
        "test": shuffled.iloc[b:],
    }


def describe_target(df: pd.DataFrame) -> None:
    y = df["Y"]
    print(f"\nTarget (logD at pH 7.4), n = {len(y):,}")
    print(f"  mean {y.mean():.2f}, sd {y.std():.2f}")
    print(f"  range {y.min():.2f} to {y.max():.2f}")
    print(
        f"  quartiles {y.quantile(0.25):.2f} / {y.median():.2f} / "
        f"{y.quantile(0.75):.2f}"
    )
    print(
        "\n  A model that always predicted the mean would get an RMSE of about\n"
        f"  {y.std():.2f}. That is the floor any real model has to beat."
    )


def describe_molecules(df: pd.DataFrame) -> pd.DataFrame:
    rows, failed = [], 0
    for smiles in df["Drug"]:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            failed += 1
            continue
        rows.append(
            {
                "MW": Descriptors.MolWt(mol),
                "logP_calc": Descriptors.MolLogP(mol),
                "TPSA": Descriptors.TPSA(mol),
                "heavy_atoms": mol.GetNumHeavyAtoms(),
                "rings": Descriptors.RingCount(mol),
            }
        )
    desc = pd.DataFrame(rows)
    print(f"\nMolecules: {len(desc):,} parsed, {failed} failed to parse")
    print(desc.describe().round(2).to_string())
    return desc


def compare_calculated_to_measured(df: pd.DataFrame) -> None:
    """
    RDKit's calculated logP vs the measured logD.

    These are different quantities -- logP describes the neutral molecule,
    logD accounts for ionization at a given pH -- so they will not agree
    exactly. But the correlation shows how much signal one cheap descriptor
    already carries, which is a far more honest baseline than the mean.
    """
    calc, meas = [], []
    for smiles, y in zip(df["Drug"], df["Y"]):
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            calc.append(Descriptors.MolLogP(mol))
            meas.append(y)

    calc, meas = pd.Series(calc), pd.Series(meas)
    r = calc.corr(meas)
    rmse = ((calc - meas) ** 2).mean() ** 0.5
    print("\nRDKit calculated logP vs measured logD:")
    print(f"  correlation r = {r:.3f} (r^2 = {r**2:.2f}), RMSE = {rmse:.3f}")
    print(
        "  Interpret this carefully. The correlation is real but modest, and\n"
        "  the RMSE is WORSE than simply predicting the mean. That is not a\n"
        "  failure of the descriptor: logP and logD are different quantities,\n"
        "  so calculated logP is systematically offset from measured logD for\n"
        "  any molecule that ionizes at pH 7.4. It carries signal but is\n"
        "  biased, which is precisely the kind of thing a model can learn to\n"
        "  correct. Baseline to beat: RMSE of about the target's own SD."
    )


def report_split(split: dict, label: str) -> float:
    """How many test-set scaffolds were also seen during training?"""

    def scaffolds(frame):
        return {s for s in (murcko_scaffold(x) for x in frame["Drug"]) if s}

    train, test = scaffolds(split["train"]), scaffolds(split["test"])
    shared = train & test
    pct = 100 * len(shared) / len(test) if test else 0.0

    print(f"\n{label} split:")
    print(
        f"  train {len(split['train']):,} | valid {len(split['valid']):,} "
        f"| test {len(split['test']):,}"
    )
    print(f"  unique scaffolds: {len(train):,} train, {len(test):,} test")
    print(f"  test scaffolds already seen in training: {len(shared):,} ({pct:.1f}%)")
    return pct


def make_figures(df: pd.DataFrame, desc: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].hist(df["Y"], bins=50, color="#4C72B0", edgecolor="white")
    axes[0].set_xlabel("measured logD (pH 7.4)")
    axes[0].set_ylabel("count")
    axes[0].set_title("Target distribution")

    axes[1].hist(desc["MW"], bins=50, color="#55A868", edgecolor="white")
    axes[1].set_xlabel("molecular weight")
    axes[1].set_title("Molecule size")

    axes[2].scatter(desc["logP_calc"], df["Y"].to_numpy()[: len(desc)],
                    s=6, alpha=0.3, color="#C44E52")
    axes[2].set_xlabel("RDKit calculated logP")
    axes[2].set_ylabel("measured logD")
    axes[2].set_title("Cheap descriptor vs truth")

    fig.tight_layout()
    path = OUT_DIR / "dataset_overview.png"
    fig.savefig(path, dpi=150)
    print(f"\nFigures written to {path}")


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    df = download()
    describe_target(df)
    desc = describe_molecules(df)
    compare_calculated_to_measured(df)

    pct_random = report_split(random_split(df), "Random")
    pct_scaffold = report_split(scaffold_split(df), "Scaffold")

    print(
        f"\n  Overlap drops from {pct_random:.1f}% to {pct_scaffold:.1f}%.\n"
        "  Under the random split the model is mostly being asked about\n"
        "  chemistry it has already seen; under the scaffold split it is not.\n"
        "  That gap is why every number in this project uses scaffold splits.\n"
        "  Write both figures into notes.md -- they belong in the README."
    )

    # Save the splits so later phases use exactly these molecules.
    for name, frame in scaffold_split(df).items():
        frame.to_csv(DATA_DIR / f"scaffold_{name}.csv", index=False)
    print(f"Scaffold split saved to {DATA_DIR}/scaffold_*.csv")

    make_figures(df, desc)

    print(
        "\n--- For notes.md ---\n"
        "1. RMSE of a mean-prediction baseline? Of using calculated logP\n"
        "   directly as the prediction?\n"
        "2. Scaffold overlap under each split?\n"
        "3. From the molecular weight distribution, what kinds of molecules\n"
        "   is this dataset made of, and what would it NOT generalize to?"
    )


if __name__ == "__main__":
    main()
