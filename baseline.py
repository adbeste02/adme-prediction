"""
Phase 2: baseline models.

Run it:
    python baseline.py

Trains several conventional models on three feature representations, under
both the scaffold and the random split, and writes a comparison table to
output/baseline_results.csv plus a predicted-vs-actual plot for the best
model.

The headline is not which model wins. It is the gap between the scaffold and
random split columns, which measures how much a random split flatters a
molecular model. Everything in later phases is reported on the scaffold
split only.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from explore_dataset import download, random_split, scaffold_split
from featurize import featurize

OUT_DIR = Path("output")
SEED = 42

FEATURE_KINDS = ["descriptors", "fingerprint", "combined"]


def build_models() -> dict:
    """
    Models to compare, from trivial to strong.

    Ridge gets a scaler and imputer because linear models are sensitive to
    feature scale and cannot handle NaN. The tree ensembles are
    scale-invariant; HistGradientBoosting handles NaN natively, so it gets no
    imputer, while RandomForest does not, so it gets one.
    """
    return {
        "mean (dummy)": DummyRegressor(strategy="mean"),
        # RidgeCV picks the regularization strength by cross-validation on the
        # training set. A fixed alpha badly underfits or overfits depending on
        # the representation: 15 dense descriptors and 2,048 sparse fingerprint
        # bits need very different amounts of shrinkage.
        "ridge": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            RidgeCV(alphas=np.logspace(-1, 4, 20)),
        ),
        "random forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(
                n_estimators=100, n_jobs=-1, random_state=SEED
            ),
        ),
        "gradient boosting": HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.1, random_state=SEED
        ),
    }


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def featurize_once(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """
    Featurize the whole dataset once per representation.

    Splits are subsets of the same 4,200 molecules, so featurizing per split
    would repeat identical work six times. Here each representation is built
    once and later indexed by row position, which also guarantees that every
    split sees exactly the same features.
    """
    print("\nFeaturizing the full dataset (once per representation)")
    cache = {}
    for kind in FEATURE_KINDS:
        X, mask = featurize(df["Drug"], kind=kind)
        if not mask.all():
            raise RuntimeError(
                "Some SMILES failed to parse. The row indexing below assumes "
                "all molecules featurize successfully."
            )
        cache[kind] = X
    return cache


def run_split(
    split: dict,
    split_name: str,
    cache: dict,
    positions: dict,
    results: list,
    predictions: dict,
) -> None:
    """Train every model on every representation for one split."""
    print(f"\n{'=' * 64}\n{split_name} split\n{'=' * 64}")

    train_rows = [positions[i] for i in split["train"].index]
    test_rows = [positions[i] for i in split["test"].index]
    y_train = split["train"]["Y"].to_numpy(dtype=float)
    y_test = split["test"]["Y"].to_numpy(dtype=float)

    for kind in FEATURE_KINDS:
        print(f"\n[{kind}]  ({cache[kind].shape[1]:,} features)")
        X_train = cache[kind][train_rows]
        X_test = cache[kind][test_rows]

        for name, model in build_models().items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            metrics = evaluate(y_test, y_pred)

            results.append(
                {"split": split_name, "features": kind, "model": name, **metrics}
            )
            print(
                f"  {name:<20} RMSE {metrics['RMSE']:.3f}  "
                f"MAE {metrics['MAE']:.3f}  R2 {metrics['R2']:>6.3f}"
            )

            if split_name == "scaffold" and kind == "combined":
                predictions[name] = (y_test, y_pred)


def plot_best(predictions: dict, best_model: str) -> None:
    y_true, y_pred = predictions[best_model]
    lo = min(y_true.min(), y_pred.min()) - 0.3
    hi = max(y_true.max(), y_pred.max()) + 0.3

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y_true, y_pred, s=14, alpha=0.45, color="#4C72B0",
               edgecolor="none")
    ax.plot([lo, hi], [lo, hi], color="#444", lw=1, ls="--", label="perfect")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("measured logD")
    ax.set_ylabel("predicted logD")
    ax.set_title(f"{best_model}, combined features, scaffold split")
    ax.legend(frameon=False)
    fig.tight_layout()

    path = OUT_DIR / "baseline_predictions.png"
    fig.savefig(path, dpi=150)
    print(f"\nPlot written to {path}")


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    df = download()
    cache = featurize_once(df)
    # Map dataframe index -> row position in the feature matrices.
    positions = {idx: pos for pos, idx in enumerate(df.index)}

    results, predictions = [], {}
    run_split(scaffold_split(df), "scaffold", cache, positions, results, predictions)
    run_split(random_split(df, seed=SEED), "random", cache, positions, results, predictions)

    table = pd.DataFrame(results)
    table.to_csv(OUT_DIR / "baseline_results.csv", index=False)

    print(f"\n{'=' * 64}\nSummary: test RMSE\n{'=' * 64}")
    pivot = table.pivot_table(
        index=["features", "model"], columns="split", values="RMSE"
    ).round(3)
    pivot["penalty"] = (pivot["scaffold"] - pivot["random"]).round(3)
    print(pivot.to_string())

    print(
        "\n  'penalty' is how much worse the scaffold split is. It is the cost\n"
        "  of being tested on genuinely new chemistry, and it is the number\n"
        "  most papers hide by reporting random splits."
    )

    scaffold_only = table[table["split"] == "scaffold"]
    real = scaffold_only[scaffold_only["model"] != "mean (dummy)"]
    best = real.loc[real["RMSE"].idxmin()]
    print(
        f"\nBest on scaffold split: {best['model']} with {best['features']} "
        f"features, RMSE {best['RMSE']:.3f}, R2 {best['R2']:.3f}"
    )

    if best["model"] in predictions:
        plot_best(predictions, best["model"])
    else:
        plot_best(predictions, "gradient boosting")

    print(
        "\n--- For notes.md ---\n"
        "1. Record every row of the summary table in the results log.\n"
        "2. Which representation wins, and does that match your chemical\n"
        "   intuition about what drives lipophilicity?\n"
        "3. How large is the scaffold penalty? What would you conclude about\n"
        "   a published model that reported only random-split numbers?"
    )


if __name__ == "__main__":
    main()
