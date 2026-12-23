"""
Phase 1, part 2: load the lipophilicity dataset and look at it before
modeling anything.

Run it:
    python explore_dataset.py

The first run downloads the dataset (a few MB) into ./data. Later runs read
from disk.

What this answers: how big is the dataset, what does the target look like,
what kind of molecules are in it, and -- most importantly -- how different
are the scaffold and random splits? That last question is the foundation of
the whole project, so it is worth seeing the numbers before you train
anything.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # write files instead of opening windows
import matplotlib.pyplot as plt
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

OUT_DIR = Path("output")
DATA_DIR = Path("data")
DATASET = "Lipophilicity_AstraZeneca"


def load_splits():
    """Fetch the dataset and return both scaffold and random splits."""
    from tdc.single_pred import ADME

    DATA_DIR.mkdir(exist_ok=True)
    data = ADME(name=DATASET, path=str(DATA_DIR))

    full = data.get_data()
    scaffold = data.get_split(method="scaffold", seed=42)
    random = data.get_split(method="random", seed=42)
    return full, scaffold, random


def describe_target(df: pd.DataFrame) -> None:
    """The target is measured logD at pH 7.4."""
    y = df["Y"]
    print(f"\nTarget (logD at pH 7.4), n = {len(y):,}")
    print(f"  mean {y.mean():.2f}, sd {y.std():.2f}")
    print(f"  range {y.min():.2f} to {y.max():.2f}")
    print(f"  quartiles {y.quantile(0.25):.2f} / {y.median():.2f} / {y.quantile(0.75):.2f}")
    print(
        "\n  Note the spread: a model that just predicted the mean every time\n"
        f"  would get an RMSE of about {y.std():.2f}. That is the number any\n"
        "  real model has to beat."
    )


def describe_molecules(df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptors for every molecule and report the distribution."""
    rows = []
    failed = 0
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


def compare_calculated_to_measured(df: pd.DataFrame) -> float:
    """
    RDKit's calculated logP vs the measured logD in the dataset.

    These are not the same quantity -- logP is for the neutral molecule,
    logD accounts for ionization at a given pH -- so they will not agree
    exactly. But the correlation tells you how much signal a single cheap
    descriptor already carries, which is a useful second baseline.
    """
    calc, meas = [], []
    for smiles, y in zip(df["Drug"], df["Y"]):
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            calc.append(Descriptors.MolLogP(mol))
            meas.append(y)

    s = pd.Series(calc).corr(pd.Series(meas))
    rmse = ((pd.Series(calc) - pd.Series(meas)) ** 2).mean() ** 0.5
    print(f"\nRDKit calculated logP vs measured logD:")
    print(f"  correlation r = {s:.3f}, RMSE = {rmse:.3f}")
    print(
        "  A single descriptor computed in microseconds already explains a\n"
        f"  lot of the variance (r^2 = {s**2:.2f}). Your model needs to do\n"
        "  better than this, not just better than guessing the mean."
    )
    return s


def scaffold_overlap(split: dict, label: str) -> None:
    """
    How many test-set scaffolds also appear in the training set?

    A Murcko scaffold is a molecule stripped down to its ring systems and the
    linkers between them -- its structural core. If the same scaffolds appear
    in both train and test, the model is being asked to interpolate within
    chemistry it has already seen, which flatters the results.
    """
    def scaffolds(frame):
        out = set()
        for smiles in frame["Drug"]:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
            out.add(MurckoScaffold.MurckoScaffoldSmiles(mol=mol))
        return out

    train = scaffolds(split["train"])
    test = scaffolds(split["test"])
    shared = train & test
    pct = 100 * len(shared) / len(test) if test else 0

    print(f"\n{label} split:")
    print(f"  train {len(split['train']):,} | valid {len(split['valid']):,} "
          f"| test {len(split['test']):,}")
    print(f"  unique scaffolds: {len(train):,} train, {len(test):,} test")
    print(f"  test scaffolds also seen in training: {len(shared):,} ({pct:.1f}%)")


def make_figures(df: pd.DataFrame, desc: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].hist(df["Y"], bins=50, color="#4C72B0", edgecolor="white")
    axes[0].set_xlabel("measured logD (pH 7.4)")
    axes[0].set_ylabel("count")
    axes[0].set_title("Target distribution")

    axes[1].hist(desc["MW"], bins=50, color="#55A868", edgecolor="white")
    axes[1].set_xlabel("molecular weight")
    axes[1].set_title("Molecule size")

    axes[2].scatter(desc["logP_calc"], df["Y"].iloc[: len(desc)],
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

    print(f"Loading {DATASET} from Therapeutics Data Commons")
    print("(first run downloads a few MB; later runs read from ./data)")
    full, scaffold, random = load_splits()

    describe_target(full)
    desc = describe_molecules(full)
    compare_calculated_to_measured(full)

    scaffold_overlap(random, "Random")
    scaffold_overlap(scaffold, "Scaffold")

    print(
        "\n  The difference between those two overlap percentages is the whole\n"
        "  reason this project uses scaffold splits. Write the numbers down --\n"
        "  they belong in your README."
    )

    make_figures(full, desc)

    print(
        "\n--- For notes.md ---\n"
        "1. What RMSE would a mean-prediction baseline get? What about using\n"
        "   RDKit's calculated logP directly as the prediction?\n"
        "2. What fraction of test scaffolds are unseen under each split?\n"
        "3. Based on the molecular weight distribution, what kinds of\n"
        "   molecules is this dataset made of, and what would it NOT\n"
        "   generalize to?"
    )


if __name__ == "__main__":
    main()
