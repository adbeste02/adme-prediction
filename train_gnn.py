"""
Phase 3: train the graph neural network and compare it honestly.

Run it:
    python train_gnn.py

Uses the same scaffold split as every other result in this project, so the
comparison against the gradient boosting baseline is like for like. The
validation set is used for early stopping only; the test set is touched once,
at the end.

The hypothesis is not "the GNN will win". Published results on datasets of
this size often favour gradient boosting on fingerprints, and 4,200 molecules
is a small training signal for a model that has to learn its own
representation. Either outcome is a result; the point is to measure it
properly rather than tune until the preferred answer appears.
"""

from pathlib import Path
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from explore_dataset import download, scaffold_split
from gnn import MolecularGNN
from molgraph import batches, collate, graphs_from_frame

# index_reduce is flagged beta by PyTorch; it works correctly here.
warnings.filterwarnings("ignore", message=".*index_reduce.*")

OUT_DIR = Path("output")
SEED = 42

# Hyperparameters. Deliberately modest: a larger model on 3,360 training
# molecules would overfit, and the comparison is about representation, not
# about who tuned harder.
CONFIG = {
    "hidden_dim": 128,
    "num_layers": 3,
    "dropout": 0.1,
    "batch_size": 64,
    "learning_rate": 1e-3,
    "weight_decay": 1e-5,
    "max_epochs": 300,
    "patience": 30,        # epochs without validation improvement before stopping
}


def get_device() -> torch.device:
    """Apple Silicon GPU if available, otherwise CPU. Either is fine here."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def evaluate(model, graphs, device, batch_size: int = 256):
    """Return (predictions, targets) for a set of graphs."""
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for batch in batches(graphs, batch_size):
            batch = batch.to(device)
            preds.append(model(batch).cpu())
            targets.append(batch.y.cpu())
    return torch.cat(preds).numpy(), torch.cat(targets).numpy()


def metrics(y_pred, y_true) -> dict:
    err = y_pred - y_true
    ss_res = float((err ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    return {
        "RMSE": float(np.sqrt((err ** 2).mean())),
        "MAE": float(np.abs(err).mean()),
        "R2": 1 - ss_res / ss_tot,
    }


def train(train_graphs, valid_graphs, device, config=CONFIG, verbose=True):
    """
    Train with early stopping on the validation set.

    Early stopping is the main defence against overfitting here: training
    continues until the validation RMSE stops improving, then the best
    weights seen are restored. Without it, a 240k-parameter model on 3,360
    molecules will happily memorise the training set.
    """
    torch.manual_seed(SEED)
    model = MolecularGNN(
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10
    )
    loss_fn = nn.MSELoss()

    best_rmse, best_state, best_epoch = float("inf"), None, 0
    history = []
    start = time.time()

    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        epoch_loss, n_batches = 0.0, 0

        for batch in batches(train_graphs, config["batch_size"],
                             shuffle=True, seed=SEED + epoch):
            batch = batch.to(device)

            pred = model(batch)                 # forward
            loss = loss_fn(pred, batch.y)       # how wrong
            optimizer.zero_grad()
            loss.backward()                     # gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()                    # update weights

            epoch_loss += loss.item()
            n_batches += 1

        val_pred, val_true = evaluate(model, valid_graphs, device)
        val_rmse = metrics(val_pred, val_true)["RMSE"]
        scheduler.step(val_rmse)

        history.append(
            {
                "epoch": epoch,
                "train_loss": epoch_loss / n_batches,
                "valid_RMSE": val_rmse,
                "lr": optimizer.param_groups[0]["lr"],
            }
        )

        if val_rmse < best_rmse - 1e-4:
            best_rmse, best_epoch = val_rmse, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(
                f"  epoch {epoch:>3}  train loss {epoch_loss / n_batches:.4f}  "
                f"valid RMSE {val_rmse:.4f}  best {best_rmse:.4f} (ep {best_epoch})"
            )

        if epoch - best_epoch >= config["patience"]:
            if verbose:
                print(f"  early stop at epoch {epoch}: no improvement for "
                      f"{config['patience']} epochs")
            break

    model.load_state_dict(best_state)
    elapsed = time.time() - start
    if verbose:
        print(f"  trained in {elapsed:.0f}s, best validation RMSE {best_rmse:.4f} "
              f"at epoch {best_epoch}")
    return model, pd.DataFrame(history), best_epoch


def plot_training(history: pd.DataFrame, best_epoch: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(history["epoch"], history["train_loss"], color="#4C72B0")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("training loss (MSE)")
    axes[0].set_title("Training loss")

    axes[1].plot(history["epoch"], history["valid_RMSE"], color="#C44E52")
    axes[1].axvline(best_epoch, ls="--", color="#444", lw=1,
                    label=f"best (epoch {best_epoch})")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("validation RMSE")
    axes[1].set_title("Validation RMSE")
    axes[1].legend(frameon=False)

    fig.tight_layout()
    path = OUT_DIR / "gnn_training.png"
    fig.savefig(path, dpi=150)
    print(f"  training curves written to {path}")


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    device = get_device()
    print(f"Device: {device}")

    df = download()
    split = scaffold_split(df)
    print(f"\nScaffold split: {len(split['train']):,} train, "
          f"{len(split['valid']):,} valid, {len(split['test']):,} test")

    print("\nBuilding graphs")
    train_graphs = graphs_from_frame(split["train"])
    valid_graphs = graphs_from_frame(split["valid"])
    test_graphs = graphs_from_frame(split["test"])

    atoms = [g.num_atoms for g in train_graphs]
    print(f"  atoms per molecule: mean {np.mean(atoms):.1f}, "
          f"min {min(atoms)}, max {max(atoms)}")

    model = MolecularGNN(
        hidden_dim=CONFIG["hidden_dim"],
        num_layers=CONFIG["num_layers"],
        dropout=CONFIG["dropout"],
    )
    print(f"\nModel: {model.num_parameters():,} parameters, "
          f"{CONFIG['num_layers']} message-passing rounds")
    print(f"  training molecules: {len(train_graphs):,}")
    print(
        f"  that is {model.num_parameters() / len(train_graphs):.0f} parameters "
        "per training example -- which is why early stopping and dropout matter."
    )

    print(f"\n{'=' * 64}\nTRAINING\n{'=' * 64}")
    model, history, best_epoch = train(train_graphs, valid_graphs, device)
    history.to_csv(OUT_DIR / "gnn_history.csv", index=False)
    plot_training(history, best_epoch)

    print(f"\n{'=' * 64}\nTEST SET (touched once)\n{'=' * 64}")
    test_pred, test_true = evaluate(model, test_graphs, device)
    gnn_metrics = metrics(test_pred, test_true)
    print(f"  GNN:  RMSE {gnn_metrics['RMSE']:.3f}  "
          f"MAE {gnn_metrics['MAE']:.3f}  R2 {gnn_metrics['R2']:.3f}")

    # Compare against the Phase 2 baseline, read from its saved results.
    baseline_path = OUT_DIR / "baseline_results.csv"
    rows = [{"model": "GNN (message passing)", "features": "molecular graph",
             **gnn_metrics}]

    if baseline_path.exists():
        base = pd.read_csv(baseline_path)
        base = base[(base["split"] == "scaffold")
                    & (base["model"] != "mean (dummy)")]
        best_base = base.loc[base["RMSE"].idxmin()]
        print(f"  Best conventional: {best_base['model']} "
              f"({best_base['features']})  RMSE {best_base['RMSE']:.3f}  "
              f"R2 {best_base['R2']:.3f}")
        rows.append(
            {
                "model": best_base["model"],
                "features": best_base["features"],
                "RMSE": best_base["RMSE"],
                "MAE": best_base["MAE"],
                "R2": best_base["R2"],
            }
        )
        delta = gnn_metrics["RMSE"] - best_base["RMSE"]
        verdict = "better" if delta < 0 else "worse"
        print(f"\n  The GNN is {abs(delta):.3f} RMSE {verdict} than the best "
              "hand-designed representation.")
        if abs(delta) < 0.03:
            print("  That gap is small enough to be within run-to-run noise;")
            print("  treat the two as comparable rather than declaring a winner.")
    else:
        print("  (run baseline.py first to compare against conventional models)")

    pd.DataFrame(rows).to_csv(OUT_DIR / "gnn_comparison.csv", index=False)

    preds = pd.DataFrame(
        {"smiles": [g.smiles for g in test_graphs],
         "measured": test_true, "predicted": test_pred}
    )
    preds.to_csv(OUT_DIR / "gnn_test_predictions.csv", index=False)

if __name__ == "__main__":
    main()
