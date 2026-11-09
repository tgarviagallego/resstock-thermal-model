"""Shared code for the neural network scripts (train_nn.py and tune_nn.py).

Data handling mirrors train_xgb.py (same file, same constant-column removal,
same random split with the same seed), so the neural network and the XGBoost
models are evaluated on exactly the same test buildings.

The network is a multilayer perceptron with one input per (standardized)
numeric attribute plus one-hot columns for the categorical attributes, and
three outputs: the standardized k1, k2 and k3.
"""
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn

import feature_groups as fg
import metrics_utils as mu

root_dir = Path(__file__).resolve().parents[1]
attributes_file = root_dir / "out" / "features" / "building_attributes.csv"
models_dir = root_dir / "out" / "models" / "nn"

TARGETS = ["k1", "k2", "k3"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def output_dir(groups=None):
    """Folder where the models are saved: out/models/nn, or out/models/nn_<groups>.

    A separate folder is used when only some groups of attributes are used, so
    the full model is not overwritten.
    """
    if groups is None:
        return models_dir
    return models_dir.parent / f"{models_dir.name}_{'_'.join(groups)}"


def load_data(groups=None):
    """Reads the attributes table and splits it into features and targets.

    Identifier-like attributes (fg.DROPPED_FEATURES) are always dropped, and so
    are the columns with a single value (they carry no information).

    Args:
        groups: Groups of attributes to use (subset of fg.GROUPS), or None for all.

    Returns:
        (X, y): features DataFrame (text columns left as strings) and targets
        DataFrame, both indexed by bldg_id.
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
    X = fg.select_features(df.drop(columns=TARGETS), groups)

    constant_cols = [c for c in X.columns if X[c].nunique(dropna=False) == 1]
    X = X.drop(columns=constant_cols)
    print(f"Dropped {len(constant_cols)} constant columns")
    return X, y


def split_data(X, y, val_size, test_size, seed):
    """Random train / validation / test split by building.

    Uses the same procedure and seed as train_xgb.py, so the splits are
    identical to the XGBoost ones.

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


class Preprocessor:
    """Turns the attributes table into the numeric matrix the network needs.

    Numeric columns are standardized with the training mean and standard
    deviation; text columns are one-hot encoded (the categories are taken from
    the whole dataset, so a category never seen in training is still a valid
    column).
    """

    def __init__(self, numeric_cols, categories, mean, std):
        """Stores the fitted parameters.

        Args:
            numeric_cols: Names of the numeric columns, in input order.
            categories: Dict text column -> list of its categories.
            mean: Dict numeric column -> training mean.
            std: Dict numeric column -> training standard deviation.
        """
        self.numeric_cols = list(numeric_cols)
        self.categories = {c: list(v) for c, v in categories.items()}
        self.mean = pd.Series(mean)
        self.std = pd.Series(std)

    @classmethod
    def fit(cls, X_train, X_all):
        """Fits the preprocessing on the training set.

        Args:
            X_train: Training features.
            X_all: All the features (only used to list the categories).
        """
        cat_cols = X_all.select_dtypes(include=["object", "string"]).columns.tolist()
        num_cols = [c for c in X_all.columns if c not in cat_cols]
        categories = {c: sorted(X_all[c].unique()) for c in cat_cols}
        mean = X_train[num_cols].mean()
        std = X_train[num_cols].std().replace(0, 1.0)  # avoid dividing by 0
        return cls(num_cols, categories, mean.to_dict(), std.to_dict())

    def transform(self, X):
        """Returns the float32 input matrix (standardized numerics + one-hot)."""
        numeric = ((X[self.numeric_cols] - self.mean[self.numeric_cols])
                   / self.std[self.numeric_cols]).to_numpy(np.float32)
        parts = [numeric]
        for col, cats in self.categories.items():
            values = X[col].to_numpy(dtype=object)[:, None]
            parts.append((values == np.array(cats, dtype=object)[None, :]).astype(np.float32))
        return np.hstack(parts)

    @property
    def n_features(self):
        """Number of input columns of the network."""
        return len(self.numeric_cols) + sum(len(v) for v in self.categories.values())

    def to_dict(self):
        """Serializable description of the preprocessing (for preprocessing.json)."""
        return {
            "numeric_cols": self.numeric_cols,
            "categories": self.categories,
            "mean": self.mean.to_dict(),
            "std": self.std.to_dict(),
        }


def prepare_tensors(splits, X_all):
    """Fits the preprocessing and builds the tensors of every split.

    The input preprocessing and the target standardization are fitted on the
    training set only.

    Args:
        splits: Output of split_data.
        X_all: All the features (to list the categories).

    Returns:
        (data, preprocessor, target_scaling): data maps "train", "val" and
        "test" to (X tensor, standardized y tensor, original y array), all
        tensors already on DEVICE; target_scaling is a dict with the mean and
        std of each target.
    """
    preprocessor = Preprocessor.fit(splits["train"][0], X_all)
    y_train = splits["train"][1]
    t_mean = y_train.mean().to_numpy()
    t_std = y_train.std().to_numpy()

    data = {}
    for name, (X_s, y_s) in splits.items():
        x_t = torch.tensor(preprocessor.transform(X_s), dtype=torch.float32, device=DEVICE)
        y_orig = y_s.to_numpy()
        y_t = torch.tensor((y_orig - t_mean) / t_std, dtype=torch.float32, device=DEVICE)
        data[name] = (x_t, y_t, y_orig)

    target_scaling = {t: {"mean": float(t_mean[i]), "std": float(t_std[i])}
                      for i, t in enumerate(TARGETS)}
    return data, preprocessor, target_scaling


def build_mlp(n_inputs, hidden_sizes, dropout, n_outputs=len(TARGETS)):
    """Builds a multilayer perceptron.

    Each hidden layer is Linear -> BatchNorm -> SiLU -> Dropout.

    Args:
        n_inputs: Number of input columns.
        hidden_sizes: List with the width of each hidden layer.
        dropout: Dropout probability after every hidden layer.
        n_outputs: Number of outputs (one per target).
    """
    layers, previous = [], n_inputs
    for width in hidden_sizes:
        layers += [nn.Linear(previous, width), nn.BatchNorm1d(width),
                   nn.SiLU(), nn.Dropout(dropout)]
        previous = width
    layers.append(nn.Linear(previous, n_outputs))
    return nn.Sequential(*layers)


def binned_accuracy(y_pred, y_true, edges):
    """Fraction of buildings placed in the right bin, per target.

    Same definition as the accuracy of metrics_utils, but on tensors: the bin
    of a value is the number of edges that are <= the value (np.digitize).

    Args:
        y_pred, y_true: Tensors (n_samples, n_targets), both in the same units.
        edges: Tensor (n_edges, n_targets) with the bin edges of each target.

    Returns:
        Tensor (n_targets,) with the accuracy of each target.
    """
    pred_bin = (y_pred.unsqueeze(1) >= edges.unsqueeze(0)).sum(1)
    true_bin = (y_true.unsqueeze(1) >= edges.unsqueeze(0)).sum(1)
    return (pred_bin == true_bin).float().mean(0)


def fit_mlp(model, x_train, y_train, x_val, y_val,
            lr, weight_decay, batch_size, max_epochs, patience, seed, on_epoch=None,
            writer=None):
    """Trains the network with AdamW and early stopping on the validation loss.

    The loss is the mean squared error on the standardized targets (the three
    targets weigh the same). The learning rate is halved when the validation
    loss stops improving. At the end the weights of the best epoch are restored.

    Args:
        model: Network built with build_mlp (modified in place).
        x_train, y_train: Training tensors (inputs and standardized targets).
        x_val, y_val: Validation tensors.
        lr: Initial learning rate.
        weight_decay: AdamW weight decay.
        batch_size: Mini-batch size.
        max_epochs: Maximum number of epochs.
        patience: Epochs without improvement before stopping.
        seed: Random seed (initial weights are set by the caller's seed).
        on_epoch: Optional callback on_epoch(epoch, val_loss), called after every
            epoch (used by the tuning script to prune trials).
        writer: Optional TensorBoard SummaryWriter. When given, the training and
            validation losses, the binned accuracy (quartiles of the training
            targets, the same bins as evaluate) and the learning rate are logged
            every epoch.

    Returns:
        (best_val_loss, best_epoch, history) where history is the list of
        validation losses per epoch.
    """
    model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=max(1, patience // 3))
    loss_fn = nn.MSELoss()
    generator = torch.Generator().manual_seed(seed)

    if writer is not None:
        quartiles = torch.tensor([0.25, 0.5, 0.75], device=y_train.device)
        # Standardizing is increasing, so the bins are the same as in original units
        edges = torch.quantile(y_train, quartiles, dim=0)

    n_train = x_train.shape[0]
    best_loss, best_epoch, best_state, history = float("inf"), 0, None, []

    for epoch in range(max_epochs):
        model.train()
        order = torch.randperm(n_train, generator=generator).to(DEVICE)
        for start in range(0, n_train, batch_size):
            idx = order[start:start + batch_size]
            if len(idx) < 2:  # BatchNorm needs more than one sample
                continue
            optimizer.zero_grad()
            loss_fn(model(x_train[idx]), y_train[idx]).backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(x_val), y_val).item()
        if writer is not None:
            with torch.no_grad():
                train_pred, val_pred = model(x_train), model(x_val)
                train_loss = loss_fn(train_pred, y_train).item()
                train_acc = binned_accuracy(train_pred, y_train, edges)
                val_acc = binned_accuracy(val_pred, y_val, edges)
            writer.add_scalars("loss", {"train": train_loss, "val": val_loss}, epoch)
            writer.add_scalars("accuracy", {"train": train_acc.mean().item(),
                                            "val": val_acc.mean().item()}, epoch)
            for i, target in enumerate(TARGETS):
                writer.add_scalars(f"accuracy_{target}", {"train": train_acc[i].item(),
                                                          "val": val_acc[i].item()}, epoch)
            writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)
        scheduler.step(val_loss)
        history.append(val_loss)

        if val_loss < best_loss - 1e-6:
            best_loss, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())

        if on_epoch is not None:
            on_epoch(epoch, val_loss)
        if epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_state)
    return best_loss, best_epoch, history


def predict(model, x, target_scaling):
    """Predicts the targets in their original units.

    Args:
        model: Trained network.
        x: Input tensor.
        target_scaling: Dict target -> {"mean", "std"} used to standardize them.

    Returns:
        Numpy array of shape (n_samples, n_targets).
    """
    model.eval()
    with torch.no_grad():
        standardized = model(x).cpu().numpy()
    mean = np.array([target_scaling[t]["mean"] for t in TARGETS])
    std = np.array([target_scaling[t]["std"] for t in TARGETS])
    return standardized * std + mean


def evaluate(model, data, target_scaling):
    """Computes the metrics of metrics_utils per target and split (original units).

    The bin edges for accuracy and F1 are the quartiles of the training set.

    Args:
        model: Trained network.
        data: Output of prepare_tensors.
        target_scaling: Dict target -> {"mean", "std"}.

    Returns:
        Dict split -> target -> metrics (see metrics_utils.target_metrics), plus
        the key "bin_edges" -> target -> list of edges.
    """
    y_train = data["train"][2]
    edges = {t: mu.make_bin_edges(y_train[:, i]) for i, t in enumerate(TARGETS)}

    metrics = {}
    for split, (x_t, _, y_orig) in data.items():
        y_pred = predict(model, x_t, target_scaling)
        metrics[split] = {
            target: mu.target_metrics(y_orig[:, i], y_pred[:, i], edges[target])
            for i, target in enumerate(TARGETS)
        }
    metrics["bin_edges"] = {t: e.tolist() for t, e in edges.items()}
    return metrics
