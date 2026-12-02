
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score, balanced_accuracy_score

from src.data.datasets import SyntheticTaskDataset
from src.data.linear_task import LinearTask
from src.data.scm_task_v2.task import SCMTask
from src.data.scm_task_v2.priors import LINEAR_PRIOR, SCM_PRIOR


N_VALID_TASKS = 1000
MLP_EPOCHS = 500
BASE_SEED = 42
MAX_ATTEMPTS = N_VALID_TASKS * 2


def to_numpy(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def get_data(task):
    return to_numpy(task.X_train), to_numpy(task.X_test), to_numpy(task.y_train).reshape(-1), to_numpy(task.y_test).reshape(-1)


def get_feature_type(task):
    feature_type = task.info.get("feature_type", getattr(task, "feature_type", None))
    if feature_type is None:
        raise AttributeError("Cannot find feature_type in the generated task.")
    return to_numpy(feature_type).astype(np.int64)


def build_preprocessor(feature_type):
    continuous = np.where(feature_type == 0)[0]
    categorical = np.where(feature_type != 0)[0]
    transformers = []

    if len(continuous):
        cont = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
        transformers.append(("continuous", cont, continuous))

    if len(categorical):
        cat = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
        transformers.append(("categorical", cat, categorical))

    return ColumnTransformer(transformers, remainder="drop")


class MLP(torch.nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(d_in, 64), torch.nn.ReLU(),
            torch.nn.Linear(64, 64), torch.nn.ReLU(),
            torch.nn.Linear(64, d_out)
        )

    def forward(self, x):
        return self.net(x)


def fit_linear_score(Xtr, Xte, ytr, yte, num_classes, seed):
    if num_classes is None:
        model = LinearRegression()
        model.fit(Xtr, ytr)
        return float(r2_score(yte, model.predict(Xte)))

    model = LogisticRegression(max_iter=1000, random_state=seed)
    model.fit(Xtr, ytr.astype(np.int64))
    return float(balanced_accuracy_score(yte.astype(np.int64), model.predict(Xte)))


def fit_mlp_score(Xtr, Xte, ytr, yte, num_classes, epochs, seed):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Xtr_t = torch.as_tensor(Xtr, dtype=torch.float32, device=device)
    Xte_t = torch.as_tensor(Xte, dtype=torch.float32, device=device)
    model = MLP(Xtr.shape[1], 1 if num_classes is None else num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    if num_classes is None:
        ytr_t = torch.as_tensor(ytr, dtype=torch.float32, device=device).reshape(-1, 1)
    else:
        ytr_t = torch.as_tensor(ytr, dtype=torch.long, device=device)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        output = model(Xtr_t)
        loss = torch.nn.functional.mse_loss(output, ytr_t) if num_classes is None else torch.nn.functional.cross_entropy(output, ytr_t)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        output = model(Xte_t)
        predictions = output.squeeze(1).cpu().numpy() if num_classes is None else output.argmax(dim=1).cpu().numpy()

    if num_classes is None:
        return float(r2_score(yte, predictions))
    return float(balanced_accuracy_score(yte.astype(np.int64), predictions))


def evaluate_task(task, num_classes, epochs, seed):
    X_train, X_test, y_train, y_test = get_data(task)
    feature_type = get_feature_type(task)

    preprocessor = build_preprocessor(feature_type)
    Xtr = np.asarray(preprocessor.fit_transform(X_train), dtype=np.float32)
    Xte = np.asarray(preprocessor.transform(X_test), dtype=np.float32)

    linear_score = fit_linear_score(Xtr, Xte, y_train, y_test, num_classes, seed)
    mlp_score = fit_mlp_score(Xtr, Xte, y_train, y_test, num_classes, epochs, seed)

    return {
        "linear_score": linear_score,
        "mlp_score": mlp_score,
        "nonlinear_advantage": mlp_score - linear_score,
        "mlp_win": int(mlp_score > linear_score)
    }


def evaluate_group(prior_name, task_factory, config, num_classes, base_seed):
    kwargs = dict(config)
    if prior_name == "SCM":
        kwargs["generate_importance"] = False

    is_regression = num_classes is None
    dataset = SyntheticTaskDataset(
        num_tasks=MAX_ATTEMPTS, task_factory=task_factory, task_kwargs=kwargs,
        task_kind="regression" if is_regression else "classification",
        min_classes=2 if is_regression else num_classes,
        max_classes=2 if is_regression else num_classes,
        base_seed=base_seed
    )

    rows = []
    attempted = 0
    task_type = "Regression" if is_regression else f"{num_classes} classes"

    with tqdm(total=N_VALID_TASKS, desc=f"{prior_name} | {task_type}") as pbar:
        for idx in range(len(dataset)):
            attempted += 1
            task = dataset[idx]
            if task is None:
                continue

            metrics = evaluate_task(task, num_classes, MLP_EPOCHS, base_seed + idx)
            metrics.update({"Prior": prior_name, "Task": task_type, "Task ID": idx})
            rows.append(metrics)
            pbar.update(1)

            if len(rows) == N_VALID_TASKS:
                break

    if len(rows) < N_VALID_TASKS:
        raise RuntimeError(f"{prior_name} {task_type}: only {len(rows)} valid tasks after {attempted} attempts.")

    df = pd.DataFrame(rows)
    summary = {
        "Prior": prior_name,
        "Task": task_type,
        "Attempted": attempted,
        "Evaluated": len(df),
        "Linear Mean": df["linear_score"].mean(),
        "Linear Std": df["linear_score"].std(),
        "MLP Mean": df["mlp_score"].mean(),
        "MLP Std": df["mlp_score"].std(),
        "Delta Mean": df["nonlinear_advantage"].mean(),
        "Delta Std": df["nonlinear_advantage"].std(),
        "MLP Win (%)": 100 * df["mlp_win"].mean()
    }

    return df, summary


def main():
    all_tasks = []
    summaries = []
    priors = [("Linear", LinearTask, LINEAR_PRIOR), ("SCM", SCMTask, SCM_PRIOR)]

    for prior_idx, (prior_name, factory, config) in enumerate(priors):
        for group_idx, num_classes in enumerate([None, 2, 3, 4]):
            seed = BASE_SEED + prior_idx * 100000 + group_idx * 10000
            task_results, summary = evaluate_group(prior_name, factory, config, num_classes, seed)
            all_tasks.append(task_results)
            summaries.append(summary)

    details_df = pd.concat(all_tasks, ignore_index=True)
    summary_df = pd.DataFrame(summaries)

    details_df.to_csv("results/evaluation/predictive_difficulty_tasks.csv", index=False)
    summary_df.to_csv("results/evaluation/predictive_difficulty_summary.csv", index=False)

    print("\n=== Predictive Difficulty and Nonlinearity ===")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nSaved: results/evaluation/predictive_difficulty_tasks.csv")
    print("Saved: results/evaluation/predictive_difficulty_summary.csv")


if __name__ == "__main__":
    main()
