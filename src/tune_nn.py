"""Hyperparameter tuning of the neural network with Optuna.

Searches the architecture (number and width of the hidden layers), dropout,
learning rate, weight decay and batch size. The space favours small networks
(1-3 layers of up to 256 units) and strong regularization (dropout 0.1-0.6,
weight decay 1e-4 to 1e-1), because larger networks overfit: the first search
ended with 4 x 256 units and a train R2 of 0.98 against 0.78-0.90 in test. Every trial trains the network on
the training set and is scored with the validation loss (mean squared error on
the standardized targets). The test set is never used here, so the final
metrics of train_nn.py stay unbiased. Poor trials are stopped early (median
pruner).

The study is stored in out/models/nn/optuna.db, so an interrupted run can be
resumed by running the script again (it continues until n-trials is reached).

Outputs (out/models/nn/):
    best_params.json   best hyperparameters, to use with train_nn.py --params
    trials.csv         all trials with their parameters and validation loss
    optuna.db          Optuna study (for resuming)

Usage (from src/):
    python tune_nn.py --n-trials 50
    python train_nn.py --params ../out/models/nn/best_params.json

With --groups envelope the study, the results and the folder are separate
(out/models/nn_envelope/), so the full model is not overwritten.
"""
import argparse
import json

import optuna
import torch

import feature_groups as fg
import nn_utils as nu


def parse_args():
    """Parses the command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n-trials", type=int, default=50,
                        help="Total number of trials of the study.")
    parser.add_argument("--timeout", type=int, default=None,
                        help="Maximum tuning time in seconds (optional).")
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--groups", nargs="+", default=None, choices=fg.GROUPS,
                        help="Groups of attributes used as inputs (default: all). With a "
                             "subset the results go to out/models/nn_<groups>/, e.g. "
                             "--groups envelope.")
    return parser.parse_args()


def make_objective(data, n_inputs, args):
    """Builds the Optuna objective for the given data.

    Args:
        data: Output of nu.prepare_tensors.
        n_inputs: Number of input columns of the network.
        args: Parsed command line arguments.

    Returns:
        Function trial -> best validation loss of that trial.
    """
    x_train, y_train = data["train"][0], data["train"][1]
    x_val, y_val = data["val"][0], data["val"][1]

    def objective(trial):
        n_layers = trial.suggest_int("n_layers", 1, 3)
        width = trial.suggest_categorical("width", [32, 64, 128, 256])
        # 1.0 = same width in every layer, 0.5 = each layer half as wide as the previous
        shrink = trial.suggest_categorical("shrink", [1.0, 0.5])
        hidden = [max(16, int(width * shrink ** i)) for i in range(n_layers)]
        dropout = trial.suggest_float("dropout", 0.1, 0.6)
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True)
        batch_size = trial.suggest_categorical("batch_size", [128, 256, 512, 1024])

        def on_epoch(epoch, val_loss):
            trial.report(val_loss, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        torch.manual_seed(args.seed)
        model = nu.build_mlp(n_inputs, hidden, dropout)
        best_loss, best_epoch, _ = nu.fit_mlp(
            model, x_train, y_train, x_val, y_val,
            lr=lr, weight_decay=weight_decay, batch_size=batch_size,
            max_epochs=args.max_epochs, patience=args.patience, seed=args.seed,
            on_epoch=on_epoch,
        )
        trial.set_user_attr("hidden", hidden)
        trial.set_user_attr("best_epoch", best_epoch)
        return best_loss

    return objective


def main():
    """Runs the study and saves the best hyperparameters and all the trials."""
    args = parse_args()
    print(f"Tuning on device: {nu.DEVICE}")
    out_dir = nu.output_dir(args.groups)
    out_dir.mkdir(parents=True, exist_ok=True)

    X, y = nu.load_data(args.groups)
    splits = nu.split_data(X, y, args.val_size, args.test_size, args.seed)
    data, preprocessor, _ = nu.prepare_tensors(splits, X)

    study = optuna.create_study(
        study_name="nn_tuning",
        storage=f"sqlite:///{out_dir / 'optuna.db'}",
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10),
    )

    def report(study, trial):
        print(f"Trial {trial.number}: {trial.state.name} | value = {trial.value} | "
              f"best so far = {study.best_value:.4f}")

    n_done = len(study.trials)
    n_remaining = max(0, args.n_trials - n_done)
    print(f"{n_done} trials already in the study, running {n_remaining} more")
    if n_remaining:
        study.optimize(make_objective(data, preprocessor.n_features, args),
                       n_trials=n_remaining, timeout=args.timeout,
                       callbacks=[report])

    best = study.best_trial
    best_params = {
        "hidden": best.user_attrs["hidden"],
        "dropout": best.params["dropout"],
        "lr": best.params["lr"],
        "weight_decay": best.params["weight_decay"],
        "batch_size": best.params["batch_size"],
        "best_val_loss": best.value,
        "best_epoch": best.user_attrs["best_epoch"],
    }
    with open(out_dir / "best_params.json", "w") as f:
        json.dump(best_params, f, indent=2)
    study.trials_dataframe().to_csv(out_dir / "trials.csv", index=False)

    groups_arg = f" --groups {' '.join(args.groups)}" if args.groups else ""
    print(f"\nBest validation loss: {best.value:.4f}")
    print(json.dumps(best_params, indent=2))
    print(f"Saved in {out_dir}. Train with: "
          f"python train_nn.py{groups_arg} --params {out_dir / 'best_params.json'}")


if __name__ == "__main__":
    main()
