"""Explanation of the neural network (MLP) that predicts the thermal coefficients.

The functions of this module are used by notebooks/explain_mlp.ipynb. The network
is a black box with three outputs (k1, k2, k3), so only model-agnostic methods
are used: SHAP (permutation explainer), LIME, ICE/PDP/ALE and permutation
importance. They all query the network through a prediction function.

Explanations are computed per ATTRIBUTE (the columns of building_attributes.csv),
not per input of the network: a categorical attribute is one-hot encoded into
many inputs, but here it is a single feature, so its importance is a single
number. To do it, the data are handled in two forms:

- a DataFrame with the original values (text for the categorical attributes), used by the
  scikit-learn tools (PDP, permutation importance, ALE);
- a numeric array in which every categorical attribute is replaced by the index
  of its category ("codes"), used by SHAP and LIME. MLPModel.predict_codes turns
  the codes into the network input again.

Usage (from a notebook, with src/ in sys.path):
    import explain_mlp as em
    model = em.MLPModel.load()
    k1 = model.predict(X)                 # DataFrame -> k1 in original units
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import r2_score

import nn_utils as nu
from feature_groups import GROUPS, feature_group  # noqa: F401 (used by the notebook)

TARGETS = nu.TARGETS


class ExactIndependentMasker(shap.maskers.Independent):
    """Independent masker that only treats a feature as invariant if it is exactly equal.

    The default masker uses np.isclose (rtol=1e-5, atol=1e-8) to decide which features
    do not change when they are masked, and the permutation explainer skips them. Some
    attributes are almost constant (differences of float noise) or have tiny values, so
    they are skipped by mistake and the SHAP values no longer add up to the prediction.
    """

    def invariants(self, x):
        return np.asarray(x) == self.data


class MLPModel:
    """A trained MLP together with its input preprocessing and target scaling.

    Args:
        network: Trained torch network (it is put in eval mode).
        preprocessor: nu.Preprocessor fitted on the training set.
        scaling: Dict target -> {"mean", "std"} used to standardize the targets.
        hyperparameters: Dict with the training hyperparameters (hidden, dropout,
            lr, weight_decay, batch_size).
    """

    def __init__(self, network, preprocessor, scaling, hyperparameters=None):
        self.network = network.to(nu.DEVICE).eval()
        self.preprocessor = preprocessor
        self.scaling = scaling
        self.hyperparameters = hyperparameters or {}
        self.mean = np.array([scaling[t]["mean"] for t in TARGETS])
        self.std = np.array([scaling[t]["std"] for t in TARGETS])

    @classmethod
    def load(cls, directory=None):
        """Loads the model saved by train_nn.py.

        Args:
            directory: Folder with model.pt and preprocessing.json (default:
                out/models/nn).
        """
        directory = directory or nu.models_dir
        checkpoint = torch.load(directory / "model.pt", map_location=nu.DEVICE)
        with open(directory / "preprocessing.json") as f:
            info = json.load(f)
        network = nu.build_mlp(checkpoint["n_inputs"], checkpoint["hidden"], checkpoint["dropout"])
        network.load_state_dict(checkpoint["state_dict"])
        preprocessor = nu.Preprocessor(**info["preprocessor"])
        hyper = {k: info["args"][k] for k in ("hidden", "dropout", "lr", "weight_decay", "batch_size")}
        return cls(network, preprocessor, info["target_scaling"], hyper)

    # ----- predictions -----

    def _forward(self, matrix):
        """Network output (original units) for the standardized input matrix."""
        with torch.no_grad():
            out = self.network(torch.as_tensor(matrix, dtype=torch.float32, device=nu.DEVICE))
        return out.cpu().numpy() * self.std + self.mean

    def predict_all(self, X):
        """The three coefficients (original units) of every building of a DataFrame.

        Returns:
            Array (n_buildings, 3), columns in the order of TARGETS.
        """
        return self._forward(self.preprocessor.transform(X))

    # ----- codes: numeric representation used by SHAP and LIME -----

    def categorical_columns(self, columns):
        """Names of the categorical attributes among the given columns."""
        return [c for c in columns if c in self.preprocessor.categories]

    def encode(self, X):
        """Numeric array of X: categorical attributes become the index of their category.

        Returns:
            (codes, categorical_names): float DataFrame with the same columns as
            X, and a dict {column position: [category names]} for LIME.
        """
        codes = X.copy()
        names = {}
        for i, column in enumerate(X.columns):
            if column in self.preprocessor.categories:
                cats = self.preprocessor.categories[column]
                lookup = {c: j for j, c in enumerate(cats)}
                codes[column] = X[column].map(lookup).astype(float)
                names[i] = [str(c) for c in cats]
        return codes.astype(float), names

    def predict_codes(self, codes, columns):
        """Predictions (original units) from a numeric array of codes.

        Args:
            codes: Array (n, n_columns) with the columns in the order of `columns`.
            columns: Names of the columns (to know which ones are categorical).

        Returns:
            Array (n, 3).
        """
        codes = np.asarray(codes, dtype=float)
        position = {c: i for i, c in enumerate(columns)}
        pre = self.preprocessor
        numeric = codes[:, [position[c] for c in pre.numeric_cols]]
        numeric = ((numeric - pre.mean[pre.numeric_cols].to_numpy())
                   / pre.std[pre.numeric_cols].to_numpy()).astype(np.float32)
        parts = [numeric]
        for column, cats in pre.categories.items():
            index = np.rint(codes[:, position[column]]).astype(int)
            parts.append((index[:, None] == np.arange(len(cats))[None, :]).astype(np.float32))
        return self._forward(np.hstack(parts))

    def codes_predict_function(self, columns, target=None, standardized=False):
        """Function array of codes -> predictions, to pass to SHAP or LIME.

        Args:
            columns: Column names of the array.
            target: One of TARGETS to return a 1-D array (LIME needs it), or None
                to return the three coefficients (n, 3) (SHAP explains the three
                outputs in one pass).
            standardized: If True, the predictions are returned in standard deviations
                of the target (z-scores) instead of original units. LIME needs it: it
                fits a ridge regression with a fixed penalty, which over-shrinks the
                weights when the target is ~1e-3 or smaller (as k1, k2, k3 are).
        """
        k = None if target is None else TARGETS.index(target)

        def predict(array):
            out = self.predict_codes(array, columns)
            if standardized:
                out = (out - self.mean) / self.std
            return out if k is None else out[:, k]

        return predict

    def with_network(self, network):
        """Same preprocessing and scaling with another network (e.g. randomized)."""
        return MLPModel(network, self.preprocessor, self.scaling, self.hyperparameters)


class MLPRegressor(RegressorMixin, BaseEstimator):
    """scikit-learn regressor for ONE coefficient of an MLPModel.

    It lets the laboratory tools (PartialDependenceDisplay, permutation_importance,
    alepython) work with the network. Predictions are in the original units.
    Call fit() with no arguments: nothing is trained, it only records the columns.

    Args:
        model: MLPModel.
        target: "k1", "k2" or "k3".
        columns: Column names of the DataFrames that will be passed to predict.
    """

    def __init__(self, model=None, target="k1", columns=None):
        self.model = model
        self.target = target
        self.columns = columns

    def fit(self, X=None, y=None):
        """Records the input columns (nothing is trained)."""
        self.feature_names_in_ = np.array(self.columns, dtype=object)
        self.n_features_in_ = len(self.columns)
        return self

    def predict(self, X):
        """Predicted coefficient (original units) for a DataFrame of attributes."""
        return self.model.predict_all(X)[:, TARGETS.index(self.target)]


def mean_abs(values):
    """Mean absolute value of each column of an (n, n_features) array, as a sorted Series."""
    return values.abs().mean().sort_values(ascending=False)


def r2_mean(model, X, y):
    """Mean over the three coefficients of the R2 of the model on (X, y)."""
    pred = model.predict_all(X)
    return float(np.mean([r2_score(y[t], pred[:, i]) for i, t in enumerate(TARGETS)]))


def permuted_columns(X, columns, rng):
    """Copy of X with the given columns shuffled together (same permutation of the rows)."""
    X_new = X.copy()
    shuffled = X[columns].iloc[rng.permutation(len(X))].set_axis(X.index, axis=0)
    X_new[columns] = shuffled
    return X_new


def deletion_curve(model, X, y, ranking, max_features=30, n_random=5, seed=0):
    """Faithfulness check: R2 after shuffling the k most important attributes.

    Shuffling an attribute removes the information it carries (the values are
    kept but they no longer belong to the building). If an importance ranking is
    faithful, shuffling the most important attributes should hurt the model much
    more than shuffling the same number of random attributes.

    Args:
        model: MLPModel.
        X, y: Features and targets (DataFrames) of the buildings used.
        ranking: List of attributes, from most to least important.
        max_features: Largest number k of shuffled attributes.
        n_random: Number of random orders to average.

    Returns:
        DataFrame indexed by k with the mean R2 (over the three coefficients)
        shuffling the top-k ("most important first"), the bottom-k ("least
        important first") and k random attributes (mean and std of n_random).
    """
    rng = np.random.RandomState(seed)
    rows = []
    for k in range(0, max_features + 1):
        row = {"k": k}
        for name, cols in (("top", ranking[:k]), ("bottom", ranking[::-1][:k])):
            row[name] = r2_mean(model, permuted_columns(X, cols, rng), y) if k else r2_mean(model, X, y)
        random_scores = []
        for _ in range(n_random):
            cols = list(rng.choice(ranking, size=k, replace=False)) if k else []
            random_scores.append(r2_mean(model, permuted_columns(X, cols, rng), y) if k else r2_mean(model, X, y))
        row["random"], row["random_std"] = float(np.mean(random_scores)), float(np.std(random_scores))
        rows.append(row)
    return pd.DataFrame(rows).set_index("k")


def randomize_layers(model, n_layers, seed=0):
    """Copy of the model with its last n_layers linear layers re-initialized at random.

    Cascading randomization from the output to the input (model parameter
    randomization test of Adebayo et al., 2018). The BatchNorm statistics are kept.
    """
    import copy
    network = copy.deepcopy(model.network)
    linear = [m for m in network if isinstance(m, torch.nn.Linear)]
    torch.manual_seed(seed)
    for layer in linear[::-1][:n_layers]:
        layer.reset_parameters()
    return model.with_network(network.to(nu.DEVICE).eval()), len(linear)


def train_mlp(X, y, hyperparameters, seed=42, max_epochs=300, patience=30, shuffle_labels=False,
              verbose=True):
    """Trains a network with the given hyperparameters and evaluates it on the test set.

    Same split, preprocessing and training procedure as train_nn.py, but nothing is
    saved. Used by the notebook to retrain with fewer attributes and with
    shuffled labels.

    Args:
        X, y: Features and targets (DataFrames) of all the buildings.
        hyperparameters: Dict with hidden, dropout, lr, weight_decay, batch_size.
        shuffle_labels: If True, the targets of the training and validation sets are
            shuffled (label randomization sanity check).

    Returns:
        (model, metrics): the MLPModel and the metrics of nu.evaluate (per split
        and target).
    """
    splits = nu.split_data(X, y, 0.15, 0.15, seed)
    if shuffle_labels:
        rng = np.random.RandomState(seed)
        for name in ("train", "val"):
            X_s, y_s = splits[name]
            splits[name] = (X_s, y_s.iloc[rng.permutation(len(y_s))].set_axis(y_s.index, axis=0))
    data, preprocessor, scaling = nu.prepare_tensors(splits, X)
    torch.manual_seed(seed)
    network = nu.build_mlp(preprocessor.n_features, hyperparameters["hidden"], hyperparameters["dropout"])
    best_loss, best_epoch, _ = nu.fit_mlp(
        network, data["train"][0], data["train"][1], data["val"][0], data["val"][1],
        lr=hyperparameters["lr"], weight_decay=hyperparameters["weight_decay"],
        batch_size=hyperparameters["batch_size"], max_epochs=max_epochs, patience=patience, seed=seed)
    if verbose:
        print(f"Best epoch {best_epoch}, validation loss {best_loss:.4f}")
    metrics = nu.evaluate(network, data, scaling)
    return MLPModel(network, preprocessor, scaling, hyperparameters), metrics


def save_model(model, directory, metrics, attributes):
    """Saves a model trained in the notebook (for example with fewer attributes).

    The folder has the same files as train_nn.py (model.pt, preprocessing.json,
    metrics.json), so MLPModel.load(directory) can read it, plus attributes.json
    with the list of attributes used.

    Args:
        model: MLPModel returned by train_mlp.
        directory: Folder where the files are written (it is created).
        metrics: Metrics returned by train_mlp (per split and target).
        attributes: List with the names of the attributes used to train the model.
    """
    directory.mkdir(parents=True, exist_ok=True)
    hyper = model.hyperparameters
    torch.save({"state_dict": model.network.state_dict(), "n_inputs": model.preprocessor.n_features,
                "hidden": hyper["hidden"], "dropout": hyper["dropout"]}, directory / "model.pt")
    with open(directory / "preprocessing.json", "w") as f:
        json.dump({"preprocessor": model.preprocessor.to_dict(), "target_scaling": model.scaling, "args": hyper}, f, indent=2)
    with open(directory / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(directory / "attributes.json", "w") as f:
        json.dump(list(attributes), f, indent=2)


def summarize_metrics(metrics, split="test"):
    """One row per coefficient with the R2 of a split, plus their mean."""
    rows = {t: {"R2": metrics[split][t]["r2"]} for t in TARGETS}
    table = pd.DataFrame(rows).T
    table.loc["mean"] = table.mean()
    return table


def numeric_view(X):
    """Copy of X as floats with the categorical (text) attributes set to NaN.

    shap.summary_plot colors each point by the attribute value and draws NaN in
    gray, so categorical attributes (which have no order) are shown in gray.
    """
    view = X.copy()
    for column in view.columns:
        if view[column].dtype == object or str(view[column].dtype) in ("string", "str"):
            view[column] = np.nan
    return view.astype(float)


def short_names(columns):
    """Short names of the attributes for the plots: the last part of the name.

    in.insulation_wall.wall_assembly_r -> wall_assembly_r. The units after ".." are
    dropped (in.sqft..ft2 -> sqft). If two attributes end up with
    the same name, more parts of the original name are added to both.

    Returns:
        Dict {column: short name}, with all the short names different.
    """
    parts = {c: c.split("..")[0].split(".") for c in columns}
    depth = {c: 1 for c in columns}
    name = lambda c: ".".join(parts[c][-depth[c]:])
    while True:
        values = [name(c) for c in columns]
        repeated = {v for v in values if values.count(v) > 1}
        growable = [c for c in columns if name(c) in repeated and depth[c] < len(parts[c])]
        if not growable:
            break
        for c in growable:
            depth[c] += 1
    return {c: name(c) for c in columns}


def shorten_ticklabels(ax, short):
    """Replaces the long attribute names of the y tick labels of ax by their short names."""
    ax.set_yticks(ax.get_yticks())
    ax.set_yticklabels([short.get(t.get_text(), t.get_text()) for t in ax.get_yticklabels()])


def jaccard(a, b):
    """Jaccard similarity of two collections (size of the intersection / size of the union)."""
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


def spearman_table(rankings):
    """Matrix of Spearman correlations between several importance Series (same index)."""
    frame = pd.DataFrame(rankings)
    return frame.corr(method="spearman")


def group_importance(importance):
    """Share (%) of the total importance that each group of attributes accounts for.

    Args:
        importance: Series attribute -> importance (e.g. the mean absolute SHAP value).

    Returns:
        DataFrame with one row per group: number of attributes, share of the total
        importance (%), and the share per attribute.
    """
    groups = importance.index.map(feature_group)
    total = importance.sum()
    table = pd.DataFrame({
        "n_features": importance.groupby(groups).size(),
        "share_%": importance.groupby(groups).sum() / total * 100,
    }).reindex(GROUPS).fillna(0)
    table["share_per_feature_%"] = table["share_%"] / table["n_features"].replace(0, np.nan)
    return table


def plot_top_features(importance, n=15, title=None, ax=None):
    """Horizontal bar chart of the n most important attributes, colored by group."""
    top = importance.head(n)[::-1]
    colors = {g: c for g, c in zip(GROUPS, plt.cm.tab10.colors)}
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 0.35 * n + 1))
    ax.barh(top.index, top.values, color=[colors[feature_group(f)] for f in top.index])
    ax.set_xlabel("mean |SHAP| (original units)")
    ax.set_title(title or "")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=colors[g]) for g in GROUPS],
              labels=GROUPS, loc="lower right", fontsize=8)
    return ax


def variable_groups(columns):
    """Columns of each group of attributes, as {group: [columns]} (empty groups are left out)."""
    groups = {group: [] for group in GROUPS}
    for column in columns:
        groups[feature_group(column)].append(column)
    return {group: cols for group, cols in groups.items() if cols}


def rmse(y_true, y_pred):
    """Root mean squared error."""
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def grouped_permutation_importance(model, X, y_true, groups, n_repeats=10, random_state=2025):
    """Permutation importance of groups of columns.

    The columns of a group are shuffled together (same permutation of the rows)
    and the increase in RMSE with respect to the non-permuted data is measured.

    Args:
        model: Fitted MLPRegressor (any object with .predict).
        X: Attributes DataFrame.
        y_true: Target values (original units).
        groups: Dict {group name: [columns]}.
        n_repeats: Number of permutations per group.

    Returns:
        (means, stds): dicts {group: mean / std of the RMSE increase}.
    """
    rng = np.random.RandomState(random_state)
    baseline = rmse(y_true, model.predict(X))
    means, stds = {}, {}
    for name, cols in groups.items():
        increases = []
        for _ in range(n_repeats):
            X_permuted = X.copy()
            shuffled = X[cols].iloc[rng.permutation(len(X))].set_axis(X.index, axis=0)
            X_permuted[cols] = shuffled  # aligned assignment keeps the categorical dtypes
            increases.append(rmse(y_true, model.predict(X_permuted)) - baseline)
        means[name], stds[name] = float(np.mean(increases)), float(np.std(increases))
    return means, stds
