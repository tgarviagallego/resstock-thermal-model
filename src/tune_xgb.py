"""Hyperparameter tuning of the XGBoost models with Optuna.

A separate study is run for each target (k1, k2, k3), since each one can prefer
different hyperparameters. Every trial fits an XGBoost model on the training
set with early stopping on the validation set and is scored with the
validation RMSE of the standardized target (same standardization as in
train_xgb.py). The test set is never used here, so the final metrics of
train_xgb.py stay unbiased.

The search space covers the learning rate, the depth of the trees, the minimum
child weight, the row and column subsampling and the L1/L2/gamma
regularization. These are the usual levers against the overfitting seen with
the default values (train R2 ~ 0.99 vs validation R2 ~ 0.8). The space favours
shallow trees (depth 2-7) and strong regularization (min child weight up to 200,
lambda up to 1000, alpha up to 100, gamma up to 10): in the first search the best
L1 values (5-7) were next to the upper limit of the range (10).

Studies are stored in out/models/xgb/optuna.db (out/models/xgb_<groups>/ with
--groups, so the full model is not overwritten), so an interrupted run can be
resumed by running the script again (it continues until n-trials is reached
for every target).

Outputs (out/models/xgb/, or out/models/xgb_<groups>/ with --groups):
    best_params.json     best hyperparameters per target, to use with
                         train_xgb.py --params
    trials_<target>.csv  all the trials of each target
    optuna.db            Optuna studies (for resuming)

Usage (from src/):
    python tune_xgb.py --n-trials 30
    python tune_xgb.py --n-trials 30 --groups envelope    # only envelope attributes
    python train_xgb.py --params ../out/models/xgb/best_params.json
"""
import argparse
import json

import optuna
import xgboost as xgb

import feature_groups as fg
import train_xgb as tx


def parse_args():
    """Parses the command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n-trials", type=int, default=30,
                        help="Total number of trials of each target's study.")
    parser.add_argument("--timeout", type=int, default=None,
                        help="Maximum tuning time in seconds for each target (optional).")
    parser.add_argument("--targets", nargs="+", default=tx.TARGETS, choices=tx.TARGETS,
                        help="Targets to tune (default: all).")
    parser.add_argument("--max-trees", type=int, default=5000,
                        help="Maximum number of trees per trial; early stopping picks the best.")
    parser.add_argument("--early-stopping-rounds", type=int, default=100)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--groups", nargs="+", default=None, choices=fg.GROUPS,
                        help="Groups of attributes used as inputs (default: all). With a "
                             "subset the results go to out/models/xgb_<groups>/, e.g. "
                             "--groups envelope.")
    return parser.parse_args()


def make_objective(target, splits, args, device):
    """Builds the Optuna objective of one target.

    Args:
        target: Name of the target column (k1, k2 or k3).
        splits: Output of train_xgb.split_data.
        args: Parsed command line arguments.
        device: "cuda" or "cpu".

    Returns:
        Function trial -> validation RMSE of the standardized target.
    """
    X_train, y_train = splits["train"][0], splits["train"][1][target]
    X_val, y_val = splits["val"][0], splits["val"][1][target]
    mean, std = float(y_train.mean()), float(y_train.std())
    y_train_s, y_val_s = (y_train - mean) / std, (y_val - mean) / std

    def objective(trial):
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 7),
            "min_child_weight": trial.suggest_float("min_child_weight", 3.0, 200.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 1000.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.1, 100.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 10.0),
        }
        model = xgb.XGBRegressor(
            n_estimators=args.max_trees,
            tree_method="hist",
            device=device,
            enable_categorical=True,
            eval_metric="rmse",
            early_stopping_rounds=args.early_stopping_rounds,
            random_state=args.seed,
            n_jobs=-1,
            **params,
        )
        model.fit(X_train, y_train_s, eval_set=[(X_val, y_val_s)], verbose=False)
        trial.set_user_attr("best_iteration", int(model.best_iteration))
        return float(model.best_score)

    return objective


def tune_target(target, splits, args, device, out_dir):
    """Runs (or resumes) the study of one target.

    Args:
        target: Name of the target column (k1, k2 or k3).
        splits: Output of train_xgb.split_data.
        args: Parsed command line arguments.
        device: "cuda" or "cpu".
        out_dir: Folder with the Optuna database; the trials are saved there.

    Returns:
        Dict with the best hyperparameters of the target, the number of trees
        cap used while tuning and the best validation RMSE.
    """
    study = optuna.create_study(
        study_name=f"xgb_{target}",
        storage=f"sqlite:///{out_dir / 'optuna.db'}",
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
    )

    def report(study, trial):
        print(f"  [{target}] trial {trial.number}: val RMSE (standardized) = {trial.value:.4f} | "
              f"best so far = {study.best_value:.4f}")

    n_remaining = max(0, args.n_trials - len(study.trials))
    print(f"\n{target}: {len(study.trials)} trials already in the study, running {n_remaining} more")
    if n_remaining:
        study.optimize(make_objective(target, splits, args, device),
                       n_trials=n_remaining, timeout=args.timeout, callbacks=[report])

    study.trials_dataframe().to_csv(out_dir / f"trials_{target}.csv", index=False)
    best = study.best_trial
    return {
        **best.params,
        "n_estimators": args.max_trees,
        "best_val_rmse_standardized": best.value,
        "best_iteration": best.user_attrs["best_iteration"],
    }


def main():
    """Tunes every selected target and saves the best hyperparameters."""
    args = parse_args()
    device = tx.get_device()
    print(f"Tuning on device: {device}")
    out_dir = tx.output_dir(args.groups)
    out_dir.mkdir(parents=True, exist_ok=True)

    X, y = tx.load_data(args.groups)
    splits = tx.split_data(X, y, args.val_size, args.test_size, args.seed)

    # Keep the results of the targets that are not tuned in this run
    best_file = out_dir / "best_params.json"
    best_params = json.loads(best_file.read_text()) if best_file.exists() else {}

    for target in args.targets:
        best_params[target] = tune_target(target, splits, args, device, out_dir)
        with open(best_file, "w") as f:
            json.dump(best_params, f, indent=2)
        print(f"{target} best: {json.dumps(best_params[target], indent=2)}")

    groups_arg = f" --groups {' '.join(args.groups)}" if args.groups else ""
    print(f"\nSaved in {out_dir}. Train with: "
          f"python train_xgb.py{groups_arg} --params {best_file}")


if __name__ == "__main__":
    main()
