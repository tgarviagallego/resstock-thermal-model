"""Train gradient boosting models that predict the thermal coefficients k1, k2, k3.

One XGBoost regressor is trained per target from the building attributes in
out/features/building_attributes.csv (see build_building_attributes.py).

- Categorical (text) attributes are passed as native pandas "category" columns,
  so no one-hot encoding is needed. Columns with a single value are dropped.
- Each target is standardized (zero mean, unit variance, using the training
  set) before fitting, because the k's have very different scales (k2 ~ 1e-6).
  Predictions and metrics are reported in the original units.
- Buildings are split randomly into train / validation / test. The validation
  set is used for early stopping, the test set only for the final metrics.

Outputs (out/models/xgb/, or out/models/xgb_<groups>/ with --groups):
    xgb_<target>.json        trained model
    metrics.json             regression metrics (R2, MAE, RMSE, ...) and binned
                             classification metrics (accuracy, F1, ...) on
                             train/validation/test per target (see metrics_utils.py)
    feature_importance.csv   gain importance per feature and target
    preprocessing.json       features, categories and target scaling needed
                             to use the models on new buildings

The hyperparameters can come from the tuning script (one set per target):
    python tune_xgb.py
    python train_xgb.py --params ../out/models/xgb/best_params.json

Usage (from src/):
    python train_xgb.py
    python train_xgb.py --groups envelope    # only building envelope attributes

Training always runs on the GPU (CUDA) when one is available and on the CPU
otherwise.
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split

import feature_groups as fg
import metrics_utils as mu

root_dir = Path(__file__).resolve().parents[1]
attributes_file = root_dir / "out" / "features" / "building_attributes.csv"
models_dir = root_dir / "out" / "models" / "xgb"

TARGETS = ["k1", "k2", "k3"]

# Hyperparameters that can be overridden per target with --params
TUNABLE_PARAMS = ["n_estimators", "learning_rate", "max_depth", "min_child_weight",
                  "subsample", "colsample_bytree", "reg_lambda", "reg_alpha", "gamma"]


def output_dir(groups=None):
    """Folder where the models are saved: out/models/xgb, or out/models/xgb_<groups>.

    A separate folder is used when only some groups of attributes are used, so
    the full model is not overwritten.
    """
    if groups is None:
        return models_dir
    return models_dir.parent / f"{models_dir.name}_{'_'.join(groups)}"


def parse_args():
    """Parses the command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n-estimators", type=int, default=3000,
                        help="Maximum number of trees; early stopping picks the best.")
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--early-stopping-rounds", type=int, default=100)
    parser.add_argument("--val-size", type=float, default=0.15,
                        help="Fraction of buildings used for early stopping.")
    parser.add_argument("--test-size", type=float, default=0.15,
                        help="Fraction of buildings held out for the final metrics.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--groups", nargs="+", default=None, choices=fg.GROUPS,
                        help="Groups of attributes used as inputs (default: all). With a "
                             "subset the results go to out/models/xgb_<groups>/, e.g. "
                             "--groups envelope.")
    parser.add_argument("--params", type=str, default=None,
                        help="JSON with one set of hyperparameters per target "
                             "({'k1': {...}, 'k2': {...}, 'k3': {...}}), e.g. the "
                             "best_params.json written by tune_xgb.py. They override "
                             "the command line values for that target.")
    return parser.parse_args()


def load_hyperparameters(path):
    """Reads the per-target hyperparameters written by tune_xgb.py.

    Args:
        path: Path to the JSON file, or None.

    Returns:
        Dict target -> {hyperparameter: value}, keeping only the keys in
        TUNABLE_PARAMS (empty dict if path is None).
    """
    if path is None:
        return {}
    with open(path) as f:
        params = json.load(f)
    return {t: {k: v for k, v in p.items() if k in TUNABLE_PARAMS} for t, p in params.items()}


def get_device():
    """Returns the device XGBoost trains on: "cuda" if it really works, else "cpu".

    XGBoost does not fail when it cannot use the GPU: it prints a warning and
    silently trains on the CPU. So instead of only looking for an NVIDIA
    driver, a tiny model is fitted on "cuda" and the warnings are checked.
    """
    if not xgb.build_info().get("USE_CUDA", False):
        print("This XGBoost build has no CUDA support, using the CPU")
        return "cpu"
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            xgb.XGBRegressor(device="cuda", tree_method="hist", n_estimators=1).fit(
                np.zeros((8, 2)), np.zeros(8))
    except Exception as e:
        print(f"XGBoost could not use the GPU ({e}), using the CPU")
        return "cpu"
    if any("GPU" in str(w.message) for w in caught):
        print("XGBoost cannot use the GPU (see 'No visible GPU' warning), using the CPU")
        return "cpu"
    return "cuda"


def load_data(groups=None):
    """Reads the attributes table and splits it into features and targets.

    Text columns become pandas "category" columns (native categorical support
    in XGBoost) and columns with a single value are dropped, since they carry
    no information.

    Args:
        groups: List of attribute groups to keep (see feature_groups.GROUPS), or
            None to keep all of them.

    Returns:
        (X, y): features DataFrame and targets DataFrame, both indexed by bldg_id.
    """
    # keep_default_na=False: the text "None" is a real category (e.g. no
    # thermostat offset), not a missing value
    df = pd.read_csv(attributes_file, index_col="bldg_id",
                     keep_default_na=False, na_values=[""])

    missing = [t for t in TARGETS if t not in df.columns]
    if missing:
        raise KeyError(f"Missing target columns in {attributes_file}: {missing}")
    if df[TARGETS].isna().any().any():
        raise ValueError("NaN values found in the targets; regenerate "
                         "out/features/building_attributes.csv with build_building_attributes.py")

    y = df[TARGETS]
    X = df.drop(columns=TARGETS)

    X = fg.select_features(X, groups)  # drops the excluded attributes, keeps the groups

    constant_cols = [c for c in X.columns if X[c].nunique(dropna=False) == 1]
    X = X.drop(columns=constant_cols)
    print(f"Dropped {len(constant_cols)} constant columns")

    # Categories are fixed on the whole dataset so train/val/test share them
    for col in X.select_dtypes(include=["object", "string"]).columns:
        X[col] = X[col].astype("category")

    print(f"{X.shape[0]} buildings, {X.shape[1]} features "
          f"({len(X.select_dtypes('category').columns)} categorical)")
    return X, y


def split_data(X, y, val_size, test_size, seed):
    """Random train / validation / test split by building.

    Each building is one row, so a random split cannot leak the same building
    into several sets.

    Returns:
        Dict with the keys "train", "val" and "test", each an (X, y) tuple.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed)
    # val_size is a fraction of the whole dataset
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=val_size / (1 - test_size), random_state=seed)
    print(f"Split: {len(X_train)} train / {len(X_val)} validation / {len(X_test)} test")
    return {"train": (X_train, y_train), "val": (X_val, y_val), "test": (X_test, y_test)}


def train_target(target, splits, args, overrides=None):
    """Trains and evaluates the model of one target.

    The target is standardized with the training mean and standard deviation;
    early stopping uses the validation set.

    Args:
        target: Name of the target column (k1, k2 or k3).
        splits: Output of split_data.
        args: Parsed command line arguments.
        overrides: Optional dict with hyperparameters that replace the command
            line ones (see TUNABLE_PARAMS).

    Returns:
        (model, scaling, metrics): the fitted XGBRegressor, the dict with the
        mean and std used to standardize the target, and the metrics per split
        (see metrics_utils.target_metrics; the bin edges used for accuracy and
        F1 are stored under "bin_edges").
    """
    X_train, y_train = splits["train"][0], splits["train"][1][target]
    X_val, y_val = splits["val"][0], splits["val"][1][target]

    mean, std = float(y_train.mean()), float(y_train.std())
    scale = lambda v: (v - mean) / std
    unscale = lambda v: v * std + mean

    params = {
        "n_estimators": args.n_estimators,
        "learning_rate": args.learning_rate,
        "max_depth": args.max_depth,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
    }
    params.update(overrides or {})

    model = xgb.XGBRegressor(
        **params,
        tree_method="hist",
        device=args.device,
        enable_categorical=True,
        early_stopping_rounds=args.early_stopping_rounds,
        random_state=args.seed,
        n_jobs=-1,
    )
    model.fit(X_train, scale(y_train), eval_set=[(X_val, scale(y_val))], verbose=False)

    edges = mu.make_bin_edges(y_train)
    metrics = {"best_iteration": int(model.best_iteration), "bin_edges": edges.tolist()}
    for name, (X_s, y_s) in splits.items():
        metrics[name] = mu.target_metrics(y_s[target], unscale(model.predict(X_s)), edges)
    return model, {"mean": mean, "std": std}, metrics


def main():
    """Trains one model per target and saves models, metrics and importances."""
    args = parse_args()
    args.device = get_device()
    print(f"Training on device: {args.device}")
    out_dir = output_dir(args.groups)
    out_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_data(args.groups)
    splits = split_data(X, y, args.val_size, args.test_size, args.seed)
    hyperparameters = load_hyperparameters(args.params)

    all_metrics, scalings, importances = {}, {}, {}
    for target in TARGETS:
        print(f"\nTraining {target}...")
        model, scaling, metrics = train_target(target, splits, args, hyperparameters.get(target))
        model.save_model(out_dir / f"xgb_{target}.json")

        all_metrics[target] = metrics
        scalings[target] = scaling
        importances[target] = pd.Series(
            model.get_booster().get_score(importance_type="gain")
        ).reindex(X.columns).fillna(0.0)

        print(f"  best iteration: {metrics['best_iteration']}")
        for split in ("train", "val", "test"):
            print(f"  {split:5s} {mu.format_metrics(metrics[split])}")

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    importance_df = pd.DataFrame(importances)
    importance_df.index.name = "feature"
    importance_df.sort_values(TARGETS[0], ascending=False).to_csv(out_dir / "feature_importance.csv")

    preprocessing = {
        "features": list(X.columns),
        "categories": {c: list(X[c].cat.categories) for c in X.select_dtypes("category").columns},
        "target_scaling": scalings,
        "hyperparameters": hyperparameters,
        "args": vars(args),
    }
    with open(out_dir / "preprocessing.json", "w") as f:
        json.dump(preprocessing, f, indent=2)

    print(f"\nSaved models and reports in {out_dir}")


if __name__ == "__main__":
    main()
