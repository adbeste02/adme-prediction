"""
Phase 4: when should this model not be trusted?

Run it:
    python analysis.py

Everything up to now answered "how accurate is the model on average". That is
the easy question, and an average hides the thing that matters in drug
discovery: a confident wrong prediction wastes an expensive experiment. This
script attacks the harder question three ways.

  1. Uncertainty      -- train an ensemble; use disagreement between its
                         members as a per-prediction confidence estimate, then
                         check whether high-uncertainty predictions really are
                         less accurate.
  2. Applicability    -- measure how structurally close each test molecule is
                         to the training set, and show accuracy degrading with
                         distance. This is what scaffold splitting approximates
                         but does not actually measure.
  3. Error analysis   -- look at the worst predictions as a chemist, not a
                         statistician, and ask what they have in common.

Outputs go to output/ as CSVs and PNGs, ready for the README.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Draw, rdFingerprintGenerator
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

from explore_dataset import download, scaffold_split
from featurize import DESCRIPTORS, featurize

RDLogger.DisableLog("rdApp.*")

OUT_DIR = Path("output")
SEED = 42
N_MODELS = 10          # ensemble size; each model takes ~30s on a laptop
FEATURE_KIND = "combined"   # best representation from Phase 2


# ---------------------------------------------------------------------------
# 1. Ensemble uncertainty
# ---------------------------------------------------------------------------

def train_ensemble(X: np.ndarray, y: np.ndarray, n_models: int = N_MODELS):
    """
    Train an ensemble of gradient boosting models.

    Two sources of diversity: each model gets a different random seed, and
    each is trained on a bootstrap resample of the training set (sampling
    with replacement, so each model sees a slightly different dataset). Where
    the members agree, the prediction is well determined by the data; where
    they disagree, it is not. That disagreement is the uncertainty estimate.

    This is deliberately simple. It captures uncertainty from "the training
    data does not pin this down" but not from "the measurement itself is
    noisy", so it understates total uncertainty. Say so rather than implying
    the intervals are calibrated probabilities.
    """
    rng = np.random.default_rng(SEED)
    models = []
    n = len(y)

    for i in range(n_models):
        idx = rng.integers(0, n, size=n)  # bootstrap resample
        model = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.1, random_state=SEED + i
        )
        model.fit(X[idx], y[idx])
        models.append(model)
        print(f"  model {i + 1}/{n_models} trained", end="\r")

    print(f"  {n_models} models trained          ")
    return models


def predict_with_uncertainty(models, X: np.ndarray):
    """Return (mean prediction, standard deviation across the ensemble)."""
    preds = np.column_stack([m.predict(X) for m in models])
    return preds.mean(axis=1), preds.std(axis=1)


def assess_uncertainty(y_true, y_pred, y_std, n_bins: int = 5) -> pd.DataFrame:
    """
    Does predicted uncertainty track actual error?

    Molecules are sorted by the ensemble's disagreement and split into bins.
    If the uncertainty estimate is useful, RMSE should rise across the bins.
    A flat profile would mean the ensemble's disagreement carries no
    information about reliability.
    """
    abs_err = np.abs(y_true - y_pred)
    order = np.argsort(y_std)
    bins = np.array_split(order, n_bins)

    rows = []
    for i, idx in enumerate(bins, start=1):
        rows.append(
            {
                "bin": i,
                "n": len(idx),
                "mean_uncertainty": y_std[idx].mean(),
                "RMSE": float(np.sqrt(mean_squared_error(y_true[idx], y_pred[idx]))),
                "MAE": float(abs_err[idx].mean()),
            }
        )
    table = pd.DataFrame(rows)

    # Spearman correlation: do they move together monotonically?
    from scipy.stats import spearmanr

    rho, p = spearmanr(y_std, abs_err)
    print(f"\n  Spearman correlation, uncertainty vs absolute error: "
          f"rho = {rho:.3f} (p = {p:.1e})")

    # Coverage: how often does the true value fall inside mean +/- 2 sd?
    inside = np.abs(y_true - y_pred) <= 2 * y_std
    print(f"  True value within +/- 2 SD of the ensemble mean: "
          f"{100 * inside.mean():.1f}%")
    print(
        "  (A calibrated Gaussian interval would give about 95%. Ensemble\n"
        "   spread alone measures model disagreement, not measurement noise,\n"
        "   so under-coverage here is expected -- not a bug to hide.)"
    )
    return table


# ---------------------------------------------------------------------------
# 2. Applicability domain
# ---------------------------------------------------------------------------

_FP_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def bit_fingerprints(smiles_list):
    """RDKit bit vectors, needed for fast Tanimoto similarity."""
    fps = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        fps.append(_FP_GEN.GetFingerprint(mol) if mol else None)
    return fps


def nearest_neighbor_similarity(test_smiles, train_smiles) -> np.ndarray:
    """
    For each test molecule, the Tanimoto similarity to its closest training
    molecule.

    Tanimoto is the fraction of fingerprint bits two molecules share, out of
    all bits set by either: shared / (A + B - shared). It ranges from 0 (no
    common substructures) to 1 (identical fingerprints). Around 0.85 is the
    rough conventional threshold for "these are the same chemical series".

    This measures what scaffold splitting only approximates. A test molecule
    can have no scaffold in common with training and still be structurally
    close -- or be genuinely unlike anything the model has seen.
    """
    train_fps = [f for f in bit_fingerprints(train_smiles) if f is not None]
    test_fps = bit_fingerprints(test_smiles)

    out = []
    for fp in test_fps:
        if fp is None:
            out.append(np.nan)
            continue
        sims = DataStructs.BulkTanimotoSimilarity(fp, train_fps)
        out.append(max(sims))
    return np.array(out)


def assess_applicability(y_true, y_pred, similarity, n_bins: int = 5) -> pd.DataFrame:
    """RMSE binned by distance from the training set."""
    order = np.argsort(similarity)
    bins = np.array_split(order, n_bins)

    rows = []
    for i, idx in enumerate(bins, start=1):
        rows.append(
            {
                "bin": i,
                "n": len(idx),
                "similarity_range": f"{similarity[idx].min():.2f}-{similarity[idx].max():.2f}",
                "mean_similarity": similarity[idx].mean(),
                "RMSE": float(np.sqrt(mean_squared_error(y_true[idx], y_pred[idx]))),
                "R2": float(r2_score(y_true[idx], y_pred[idx])),
            }
        )
    table = pd.DataFrame(rows)

    from scipy.stats import spearmanr

    rho, p = spearmanr(similarity, np.abs(y_true - y_pred))
    print(f"\n  Spearman correlation, similarity vs absolute error: "
          f"rho = {rho:.3f} (p = {p:.1e})")
    print("  (Negative means: less similar to training -> larger errors.)")
    return table


# ---------------------------------------------------------------------------
# 3. Chemical error analysis
# ---------------------------------------------------------------------------

def worst_predictions(
    test_df: pd.DataFrame, y_true, y_pred, y_std, similarity, n: int = 20
) -> pd.DataFrame:
    """The n largest absolute errors, with everything needed to interpret them."""
    frame = test_df.reset_index(drop=True).copy()
    frame["measured"] = y_true
    frame["predicted"] = y_pred
    frame["error"] = y_pred - y_true
    frame["abs_error"] = np.abs(frame["error"])
    frame["uncertainty"] = y_std
    frame["nn_similarity"] = similarity

    # Descriptors, so structural patterns in the failures are visible.
    for name, fn in DESCRIPTORS.items():
        values = []
        for smi in frame["Drug"]:
            mol = Chem.MolFromSmiles(smi)
            try:
                values.append(float(fn(mol)) if mol else np.nan)
            except Exception:
                values.append(np.nan)
        frame[name] = values

    return frame.nlargest(n, "abs_error")


def compare_worst_to_rest(worst: pd.DataFrame, full: pd.DataFrame) -> pd.DataFrame:
    """
    How do the worst-predicted molecules differ from the test set as a whole?

    A large gap in any descriptor is a lead, not a conclusion -- with 20
    molecules, differences can easily be chance. Treat this as a guide for
    where to look when you inspect the structures.
    """
    rows = []
    for name in DESCRIPTORS:
        w, f = worst[name].mean(), full[name].mean()
        rows.append(
            {
                "descriptor": name,
                "worst_20_mean": round(w, 2),
                "all_test_mean": round(f, 2),
                "difference": round(w - f, 2),
                "pct_difference": round(100 * (w - f) / f, 1) if f else np.nan,
            }
        )
    table = pd.DataFrame(rows)
    return table.reindex(table["pct_difference"].abs().sort_values(ascending=False).index)


def draw_worst(worst: pd.DataFrame, n: int = 12) -> None:
    """Render the worst predictions so they can be inspected as chemistry."""
    subset = worst.head(n)
    mols, legends = [], []
    for _, row in subset.iterrows():
        mol = Chem.MolFromSmiles(row["Drug"])
        if mol is None:
            continue
        mols.append(mol)
        legends.append(
            f"meas {row['measured']:.2f} / pred {row['predicted']:.2f}\n"
            f"err {row['error']:+.2f}, sim {row['nn_similarity']:.2f}"
        )

    img = Draw.MolsToGridImage(
        mols, molsPerRow=4, subImgSize=(300, 260), legends=legends
    )
    path = OUT_DIR / "worst_predictions.png"
    if hasattr(img, "save"):
        img.save(path)
    else:
        path = path.with_suffix(".svg")
        path.write_text(img.data)
    print(f"  structures written to {path}")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def make_figures(y_true, y_pred, y_std, similarity, unc_table, app_table) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    ax = axes[0, 0]
    ax.errorbar(y_true, y_pred, yerr=2 * y_std, fmt="o", ms=3, alpha=0.3,
                elinewidth=0.5, color="#4C72B0", ecolor="#AAB6C8")
    lo, hi = min(y_true.min(), y_pred.min()) - 0.3, max(y_true.max(), y_pred.max()) + 0.3
    ax.plot([lo, hi], [lo, hi], "--", color="#444", lw=1)
    ax.set_xlabel("measured logD")
    ax.set_ylabel("predicted logD")
    ax.set_title("Predictions with 2 SD ensemble intervals")

    ax = axes[0, 1]
    ax.bar(unc_table["bin"], unc_table["RMSE"], color="#C44E52")
    ax.set_xlabel("uncertainty bin (low to high)")
    ax.set_ylabel("RMSE")
    ax.set_title("Does uncertainty predict error?")

    ax = axes[1, 0]
    ax.scatter(similarity, np.abs(y_true - y_pred), s=10, alpha=0.35,
               color="#55A868")
    ax.set_xlabel("Tanimoto similarity to nearest training molecule")
    ax.set_ylabel("absolute error")
    ax.set_title("Error vs distance from training set")

    ax = axes[1, 1]
    ax.bar(app_table["bin"], app_table["RMSE"], color="#8172B2")
    ax.set_xticks(app_table["bin"])
    ax.set_xticklabels(app_table["similarity_range"], rotation=30, fontsize=8)
    ax.set_xlabel("nearest-neighbour similarity")
    ax.set_ylabel("RMSE")
    ax.set_title("Applicability domain")

    fig.tight_layout()
    path = OUT_DIR / "phase4_analysis.png"
    fig.savefig(path, dpi=150)
    print(f"\nFigures written to {path}")


# ---------------------------------------------------------------------------

def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    df = download()
    split = scaffold_split(df)
    print(f"\nScaffold split: {len(split['train']):,} train, "
          f"{len(split['test']):,} test")

    print(f"\nFeaturizing ({FEATURE_KIND})")
    X_all, mask = featurize(df["Drug"], kind=FEATURE_KIND)
    positions = {idx: pos for pos, idx in enumerate(df.index)}
    train_rows = [positions[i] for i in split["train"].index]
    test_rows = [positions[i] for i in split["test"].index]

    X_train, y_train = X_all[train_rows], split["train"]["Y"].to_numpy(float)
    X_test, y_test = X_all[test_rows], split["test"]["Y"].to_numpy(float)

    print(f"\n{'=' * 64}\n1. ENSEMBLE UNCERTAINTY\n{'=' * 64}")
    models = train_ensemble(X_train, y_train)
    y_pred, y_std = predict_with_uncertainty(models, X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    print(f"\n  Ensemble RMSE {rmse:.3f}, R2 {r2_score(y_test, y_pred):.3f}")
    print(f"  Mean uncertainty (SD) {y_std.mean():.3f}, "
          f"range {y_std.min():.3f}-{y_std.max():.3f}")

    unc_table = assess_uncertainty(y_test, y_pred, y_std)
    print("\n  RMSE by uncertainty bin:")
    print(unc_table.round(3).to_string(index=False))
    unc_table.to_csv(OUT_DIR / "uncertainty_bins.csv", index=False)

    print(f"\n{'=' * 64}\n2. APPLICABILITY DOMAIN\n{'=' * 64}")
    print("  Computing nearest-neighbour similarities")
    similarity = nearest_neighbor_similarity(
        split["test"]["Drug"], split["train"]["Drug"]
    )
    print(f"  Similarity to nearest training molecule: "
          f"mean {np.nanmean(similarity):.3f}, "
          f"range {np.nanmin(similarity):.3f}-{np.nanmax(similarity):.3f}")
    print(
        f"  Test molecules with similarity < 0.40: "
        f"{(similarity < 0.40).sum()} of {len(similarity)}"
    )

    app_table = assess_applicability(y_test, y_pred, similarity)
    print("\n  RMSE by similarity bin:")
    print(app_table.round(3).to_string(index=False))
    app_table.to_csv(OUT_DIR / "applicability_bins.csv", index=False)

    print(f"\n{'=' * 64}\n3. CHEMICAL ERROR ANALYSIS\n{'=' * 64}")
    worst = worst_predictions(split["test"], y_test, y_pred, y_std, similarity)
    all_test = worst_predictions(
        split["test"], y_test, y_pred, y_std, similarity, n=len(y_test)
    )

    print("\n  Worst 10 predictions:")
    print(
        worst.head(10)[
            ["measured", "predicted", "error", "uncertainty", "nn_similarity", "MolWt"]
        ].round(2).to_string(index=False)
    )
    worst.to_csv(OUT_DIR / "worst_predictions.csv", index=False)

    comparison = compare_worst_to_rest(worst, all_test)
    print("\n  How the worst 20 differ from the test set (largest gaps first):")
    print(comparison.head(8).to_string(index=False))
    comparison.to_csv(OUT_DIR / "worst_vs_rest.csv", index=False)

    print(
        f"\n  Worst 20: mean uncertainty {worst['uncertainty'].mean():.3f} "
        f"vs {all_test['uncertainty'].mean():.3f} overall"
    )
    print(
        f"  Worst 20: mean similarity {worst['nn_similarity'].mean():.3f} "
        f"vs {all_test['nn_similarity'].mean():.3f} overall"
    )
    print(
        "\n  If the worst predictions were already flagged by high uncertainty\n"
        "  or low similarity, the safeguards work. If they look ordinary on\n"
        "  both measures, that is the more important finding: the model fails\n"
        "  silently, and you should say so."
    )
    draw_worst(worst)

    make_figures(y_test, y_pred, y_std, similarity, unc_table, app_table)

    print(
        "\n--- For notes.md ---\n"
        "1. Does uncertainty track error? Quote the Spearman rho.\n"
        "2. Where does RMSE start degrading with similarity? Propose a\n"
        "   threshold below which predictions should not be trusted.\n"
        "3. Open output/worst_predictions.png and look at the structures as a\n"
        "   chemist. What do the failures share? Charged groups? Unusual\n"
        "   scaffolds? Very large molecules? Write 3-4 sentences -- this is\n"
        "   the part of the project nobody else can write."
    )


if __name__ == "__main__":
    main()
