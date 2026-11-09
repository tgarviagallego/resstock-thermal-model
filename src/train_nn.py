"""Train a multilayer perceptron that predicts the thermal coefficients k1, k2, k3.

A single network with three outputs is trained from the building attributes in
out/features/building_attributes.csv (see build_building_attributes.py). Inputs
are standardized (numeric) and one-hot encoded (text); the targets are
standardized with the training set and the loss is the mean squared error on
them. The validation set is used for early stopping and the test set only for
the final metrics. The split is the same as in train_xgb.py (XGBoost), so
both models can be compared on the same test buildings.

Training runs on the GPU (CUDA) when available and on the CPU otherwise.

The hyperparameters can come from the tuning script:
    python tune_nn.py
    python train_nn.py --params ../out/models/nn/best_params.json

Outputs (out/models/nn/):
    model.pt              network weights and architecture (torch.save)
    runs/                 TensorBoard logs (train and validation loss per epoch)
    metrics.json          regression and binned classification metrics (R2, MAE,
                          RMSE, accuracy, F1, ...) per split and target
    preprocessing.json    input preprocessing and target scaling needed to use
                          the network on new buildings

Usage (from src/):
    python train_nn.py
    tensorboard --logdir ../out/models        # training curves
    python train_nn.py --groups envelope    # only building envelope attributes
"""
import argparse
import json

import torch
from torch.utils.tensorboard import SummaryWriter

import feature_groups as fg
import metrics_utils as mu
import nn_utils as nu


def parse_args():
    """Parses the command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--hidden", type=int, nargs="+", default=[256, 128, 64],
                        help="Width of each hidden layer.")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=30,
                        help="Epochs without validation improvement before stopping.")
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--groups", nargs="+", default=None, choices=fg.GROUPS,
                        help="Groups of attributes used as inputs (default: all). With a "
                             "subset the results go to out/models/nn_<groups>/, e.g. "
                             "--groups envelope.")
    parser.add_argument("--params", type=str, default=None,
                        help="JSON with hyperparameters (hidden, dropout, lr, weight_decay, "
                             "batch_size), e.g. the best_params.json written by tune_nn.py. "
                             "They override the values above.")
    args = parser.parse_args()

    if args.params is not None:
        with open(args.params) as f:
            params = json.load(f)
        for key in ("hidden", "dropout", "lr", "weight_decay", "batch_size"):
            if key in params:
                setattr(args, key, params[key])
    return args


def main():
    """Trains the network and saves it with its metrics and preprocessing."""
    args = parse_args()
    print(f"Training on device: {nu.DEVICE}")
    out_dir = nu.output_dir(args.groups)
    out_dir.mkdir(parents=True, exist_ok=True)

    X, y = nu.load_data(args.groups)
    splits = nu.split_data(X, y, args.val_size, args.test_size, args.seed)
    data, preprocessor, target_scaling = nu.prepare_tensors(splits, X)
    print(f"{preprocessor.n_features} input features")

    torch.manual_seed(args.seed)
    model = nu.build_mlp(preprocessor.n_features, args.hidden, args.dropout)
    writer = SummaryWriter(log_dir=out_dir / "runs")
    best_loss, best_epoch, _ = nu.fit_mlp(
        model,
        data["train"][0], data["train"][1],
        data["val"][0], data["val"][1],
        lr=args.lr, weight_decay=args.weight_decay, batch_size=args.batch_size,
        max_epochs=args.max_epochs, patience=args.patience, seed=args.seed,
        writer=writer,
    )
    writer.close()
    print(f"Best epoch: {best_epoch} | validation loss (standardized MSE): {best_loss:.4f}")

    metrics = nu.evaluate(model, data, target_scaling)
    for split in ("train", "val", "test"):
        for target, m in metrics[split].items():
            print(f"  {split:5s} {target}: {mu.format_metrics(m)}")
    metrics["best_epoch"] = best_epoch
    metrics["best_val_loss"] = best_loss

    torch.save({
        "state_dict": model.state_dict(),
        "n_inputs": preprocessor.n_features,
        "hidden": args.hidden,
        "dropout": args.dropout,
    }, out_dir / "model.pt")
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(out_dir / "preprocessing.json", "w") as f:
        json.dump({
            "preprocessor": preprocessor.to_dict(),
            "target_scaling": target_scaling,
            "args": vars(args),
        }, f, indent=2)

    print(f"\nSaved the network and reports in {out_dir}")


if __name__ == "__main__":
    main()
