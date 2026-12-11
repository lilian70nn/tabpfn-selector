from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import openml

from sklearn.metrics import mutual_info_score
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from experiments.config import CLS_DATASETS


RANDOM_STATE = 0
MAX_SAMPLES = 2000


def load_dataset(openml_id):
    dataset = openml.datasets.get_dataset(int(openml_id))

    X_df, y_raw, categorical_indicator, _ = dataset.get_data(
        target=dataset.default_target_attribute,
        dataset_format="dataframe",
    )

    X_df = X_df.reset_index(drop=True)
    y_raw = pd.Series(y_raw).reset_index(drop=True)
    categorical_indicator = np.asarray(categorical_indicator, dtype=bool)

    n_samples_original = len(X_df)

    keep = ~y_raw.isna()
    X_df = X_df.loc[keep].reset_index(drop=True)
    y_raw = y_raw.loc[keep].reset_index(drop=True)

    perm = torch.randperm(len(X_df), generator=torch.Generator().manual_seed(RANDOM_STATE))
    idx = perm[:MAX_SAMPLES].numpy()

    X_df = X_df.iloc[idx].reset_index(drop=True)
    y_raw = y_raw.iloc[idx].reset_index(drop=True)

    return X_df, y_raw, categorical_indicator, n_samples_original


def encode_features(X_df, categorical_indicator):
    columns = []
    categorical_flags = []

    for j in range(X_df.shape[1]):
        series = X_df.iloc[:, j]
        is_object = series.dtype == "object" or isinstance(series.dtype, pd.CategoricalDtype)
        is_cat = bool(categorical_indicator[j]) or is_object

        categorical_flags.append(is_cat)

        if is_cat:
            codes, _ = pd.factorize(series)
            values = codes.astype(float)

            valid = values >= 0
            if valid.any():
                mode = np.bincount(values[valid].astype(int)).argmax()
                values[~valid] = mode
            else:
                values[:] = 0.0

        else:
            values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, copy=True)
            valid = np.isfinite(values)

            if valid.any():
                values[~valid] = values[valid].mean()
            else:
                values[:] = 0.0

        columns.append(values)

    return np.column_stack(columns), np.asarray(categorical_flags, dtype=bool)


def compute_dependency(X, categorical_flags):
    d = X.shape[1]

    if d < 2:
        return np.nan

    scores = []

    for i, j in combinations(range(d), 2):
        xi, xj = X[:, i], X[:, j]
        cat_i, cat_j = categorical_flags[i], categorical_flags[j]

        if np.unique(xi).size <= 1 or np.unique(xj).size <= 1:
            scores.append(0.0)
            continue

        if cat_i and cat_j:
            mi = mutual_info_score(xi.astype(int), xj.astype(int))

        elif cat_i:
            mi = mutual_info_classif(
                xj.reshape(-1, 1), xi.astype(int),
                discrete_features=False, random_state=RANDOM_STATE,
            )[0]

        elif cat_j:
            mi = mutual_info_classif(
                xi.reshape(-1, 1), xj.astype(int),
                discrete_features=False, random_state=RANDOM_STATE,
            )[0]

        else:
            mi = mutual_info_regression(
                xi.reshape(-1, 1), xj,
                discrete_features=False, random_state=RANDOM_STATE,
            )[0]

        scores.append(float(mi))

    return float(np.mean(scores))


def compute_target_dependency(X, y, categorical_flags):
    d = X.shape[1]
    mi_scores = np.zeros(d, dtype=float)

    nonconstant = np.array([
        np.unique(X[:, j]).size > 1 for j in range(d)
    ])

    if nonconstant.any() and np.unique(y).size > 1:
        mi_scores[nonconstant] = mutual_info_classif(
            X[:, nonconstant], y,
            discrete_features=categorical_flags[nonconstant],
            random_state=RANDOM_STATE,
        )

    mean_mi = float(mi_scores.mean())
    total_mi = mi_scores.sum()

    if total_mi <= 1e-12 or d <= 1:
        return mean_mi, np.nan

    scores = mi_scores / total_mi
    positive = scores[scores > 0]
    entropy = -np.sum(positive * np.log(positive))

    concentration = 1.0 - entropy / np.log(d)

    return mean_mi, float(np.clip(concentration, 0.0, 1.0))


def analyze_dataset(name, openml_id):
    X_df, y_raw, categorical_indicator, n_samples_original = load_dataset(openml_id)

    n_samples, d = X_df.shape
    y = y_raw.astype("category").cat.codes.to_numpy()

    X, categorical_flags = encode_features(X_df, categorical_indicator)

    dependency = compute_dependency(X, categorical_flags)
    mean_mi, concentration = compute_target_dependency(X, y, categorical_flags)

    return {
        "dataset": name,
        "openml_id": openml_id,
        "n_samples_original": n_samples_original,
        "n_samples": n_samples,
        "n_features": d,
        "n_classes": len(np.unique(y)),
        "categorical_ratio": float(categorical_flags.mean()),
        "missing_ratio": float(X_df.isna().to_numpy().mean()),
        "majority_class_ratio": float(y_raw.value_counts(normalize=True).max()),
        "feature_dependency": dependency,
        "mean_target_mi": mean_mi,
        "mi_concentration": concentration,
    }


def main():
    save_dir = Path(__file__).resolve().parents[2] / "results/evaluation"
    save_dir.mkdir(parents=True, exist_ok=True)

    records = []

    for name, openml_id in CLS_DATASETS.items():
        print(f"[dataset] {name} ({openml_id})", flush=True)

        try:
            record = analyze_dataset(name, openml_id)
            records.append(record)
            print(record, flush=True)

        except Exception as e:
            print(f"[SKIP] {name}: {repr(e)}", flush=True)

    result = pd.DataFrame(records)
    save_path = save_dir / "classification_dataset_characteristics.csv"
    result.to_csv(save_path, index=False)

    print(result.to_string(index=False))
    print(f"\nSaved to {save_path}")


if __name__ == "__main__":
    main()