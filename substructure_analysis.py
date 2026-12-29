"""
Which substructures are over-represented among the worst predictions?

Run it:
    python substructure_analysis.py

Looking at 12 structures and noticing a common feature is a good instinct, but
it is not yet evidence. Amides appear in a large share of all drug-like
molecules, so "11 of 12 worst predictions contain an amide" might be exactly
the base rate. This script compares the frequency of each substructure in the
worst predictions against its frequency in the rest of the test set, and
tests whether the difference is larger than chance.

It also checks the one hypothesis the descriptor table pointed at: whether
errors concentrate at the extremes of the measured range, and whether
ionizable groups explain the low-logD failures.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.stats import fisher_exact

RDLogger.DisableLog("rdApp.*")

OUT_DIR = Path("output")
WORST_CSV = OUT_DIR / "worst_predictions.csv"

# SMARTS patterns for substructures worth testing. SMARTS is a pattern
# language for substructure matching -- think regular expressions for
# molecules.
PATTERNS = {
    "amide": "[NX3][CX3](=[OX1])",
    "secondary amide (N-H)": "[NX3;H1][CX3](=[OX1])",
    "tertiary amide": "[NX3;H0]([#6])([#6])[CX3](=[OX1])",
    "carboxylic acid": "[CX3](=O)[OX2H1]",
    "basic amine": "[NX3;H2,H1,H0;!$(N[CX3]=[O,N,S]);!$(N=*);!$([N+])]",
    "5-ring with N": "[#7;r5]",
    "aromatic 5-ring with N": "[n;r5]",
    "imidazole": "c1cnc[nH]1",
    "pyrazole": "c1cc[nH]n1",
    "triazole": "c1nc[nH]n1",
    "sulfonamide": "[#16X4](=[OX1])(=[OX1])([NX3])",
    "nitrile": "[NX1]#[CX2]",
    "nitro": "[$([NX3](=O)=O),$([NX3+](=O)[O-])]",
    "halogen": "[F,Cl,Br,I]",
    "fluorine": "[F]",
    "phenol": "[OX2H][c]",
    "ether": "[OD2]([#6])[#6]",
    "ester": "[CX3](=O)[OX2H0][#6]",
    "ketone": "[#6][CX3](=O)[#6]",
}


def has_pattern(smiles: str, smarts: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    patt = Chem.MolFromSmarts(smarts)
    if mol is None or patt is None:
        return False
    return mol.HasSubstructMatch(patt)


def enrichment_table(worst: pd.DataFrame, rest: pd.DataFrame) -> pd.DataFrame:
    """
    For each substructure: how often it appears in the worst predictions
    versus everything else, with a Fisher exact test.

    Fisher's exact test is used rather than a chi-square because the counts
    are small. The p-values are uncorrected for testing 20 patterns, so treat
    anything above about 0.01 as suggestive at best -- with this many
    comparisons, one or two will look significant by chance alone.
    """
    rows = []
    for name, smarts in PATTERNS.items():
        w_hits = sum(has_pattern(s, smarts) for s in worst["Drug"])
        r_hits = sum(has_pattern(s, smarts) for s in rest["Drug"])
        w_n, r_n = len(worst), len(rest)

        table = [[w_hits, w_n - w_hits], [r_hits, r_n - r_hits]]
        odds, p = fisher_exact(table)

        rows.append(
            {
                "substructure": name,
                "worst_n": w_hits,
                "worst_pct": round(100 * w_hits / w_n, 1),
                "rest_pct": round(100 * r_hits / r_n, 1),
                "difference": round(100 * (w_hits / w_n - r_hits / r_n), 1),
                "odds_ratio": round(odds, 2) if np.isfinite(odds) else np.inf,
                "p_value": p,
            }
        )

    out = pd.DataFrame(rows)
    return out.reindex(out["p_value"].sort_values().index)


def error_by_measured_value(all_test: pd.DataFrame) -> pd.DataFrame:
    """
    Do errors concentrate at the extremes of the measured range?

    The worst-10 list was full of molecules measured near -1 (very polar) and
    one measured at 4.2 (very lipophilic), which suggests the model pulls
    predictions toward the middle. This checks that across all 420 test
    molecules rather than from ten rows.
    """
    bins = pd.qcut(all_test["measured"], 5, labels=False)
    rows = []
    for b in range(5):
        sub = all_test[bins == b]
        rows.append(
            {
                "quintile": b + 1,
                "measured_range": f"{sub['measured'].min():.2f} to {sub['measured'].max():.2f}",
                "n": len(sub),
                "mean_error": round(sub["error"].mean(), 3),
                "RMSE": round(float(np.sqrt((sub["error"] ** 2).mean())), 3),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    if not WORST_CSV.exists():
        raise FileNotFoundError("Run `python analysis.py` first.")

    worst = pd.read_csv(WORST_CSV)

    # Rebuild the full test set with predictions, to compare against.
    from explore_dataset import download, scaffold_split
    from featurize import featurize
    from analysis import (
        FEATURE_KIND,
        nearest_neighbor_similarity,
        predict_with_uncertainty,
        train_ensemble,
    )

    df = download()
    split = scaffold_split(df)
    X_all, _ = featurize(df["Drug"], kind=FEATURE_KIND, verbose=False)
    positions = {idx: pos for pos, idx in enumerate(df.index)}
    train_rows = [positions[i] for i in split["train"].index]
    test_rows = [positions[i] for i in split["test"].index]

    print("Retraining the ensemble to score the full test set")
    models = train_ensemble(X_all[train_rows], split["train"]["Y"].to_numpy(float))
    y_pred, y_std = predict_with_uncertainty(models, X_all[test_rows])

    all_test = split["test"].reset_index(drop=True).copy()
    all_test["measured"] = all_test["Y"]
    all_test["predicted"] = y_pred
    all_test["error"] = y_pred - all_test["measured"]
    all_test["abs_error"] = all_test["error"].abs()

    worst_smiles = set(worst["Drug"])
    rest = all_test[~all_test["Drug"].isin(worst_smiles)]

    print(f"\n{'=' * 70}")
    print(f"Substructure enrichment: worst {len(worst)} vs other {len(rest)}")
    print(f"{'=' * 70}")
    table = enrichment_table(worst, rest)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    table.to_csv(OUT_DIR / "substructure_enrichment.csv", index=False)
    print(
        "\n  Read the 'rest_pct' column first. If a substructure is common in\n"
        "  both groups, noticing it in the worst predictions says nothing --\n"
        "  that is the base rate, not a finding. Only the 'difference' and\n"
        "  'p_value' columns carry information, and with 20 patterns tested,\n"
        "  expect about one false positive at p < 0.05."
    )

    print(f"\n{'=' * 70}\nError by measured value\n{'=' * 70}")
    quintiles = error_by_measured_value(all_test)
    print(quintiles.to_string(index=False))
    quintiles.to_csv(OUT_DIR / "error_by_measured.csv", index=False)
    print(
        "\n  'mean_error' is signed: positive means the model predicted too\n"
        "  high. A positive value in the lowest quintile and a negative one in\n"
        "  the highest is regression toward the mean -- the model compresses\n"
        "  its predictions toward the centre of the range, which matters\n"
        "  because the extremes are where a chemist most needs accuracy."
    )

    # Direct check of the ionization hypothesis.
    acid = "[CX3](=O)[OX2H1]"
    base = "[NX3;H2,H1,H0;!$(N[CX3]=[O,N,S]);!$(N=*);!$([N+])]"
    all_test["ionizable"] = [
        has_pattern(s, acid) or has_pattern(s, base) for s in all_test["Drug"]
    ]
    print(f"\n{'=' * 70}\nIonizable groups and error\n{'=' * 70}")
    for flag, label in [(True, "has acid or basic amine"), (False, "neither")]:
        sub = all_test[all_test["ionizable"] == flag]
        print(
            f"  {label:<26} n={len(sub):>3}  "
            f"RMSE {float(np.sqrt((sub['error'] ** 2).mean())):.3f}  "
            f"mean signed error {sub['error'].mean():+.3f}"
        )

if __name__ == "__main__":
    main()
