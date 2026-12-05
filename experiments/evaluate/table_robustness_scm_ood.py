from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("results/evaluation")
OUT_DIR = Path("results/figures")
START_FRAC = 0.3

SETTINGS = {
    "baseline": "Baseline",
    "depth": "Depth",
    "sparsity": "Sparsity",
    "mechanism": "Mechanism",
    "noise": "Noise",
    "missing": "Missingness",
    "features": "Features",
}

METHODS = {
    "gradient": "Grad.",
    "eigen_90": "Eigen-90",
    "mi": "MI",
    "permutation": "Perm.",
}

METRICS = {
    "classification": "accuracy",
    "regression": "r2",
}


def load_results():
    frames = []

    for setting in SETTINGS:
        path = ROOT / f"extended_eval_{setting}.csv"

        if not path.is_file():
            raise FileNotFoundError(path)

        df = pd.read_csv(path)
        df = df[np.isclose(df["importance_start_frac"], START_FRAC) & (df["epochs"] == 4)].copy()
        df["prior"] = setting
        frames.append(df)

        print(f"[Loaded] {setting}: {len(df)} results")

    return pd.concat(frames, ignore_index=True)


def get_values(df, setting, task_kind):
    values = []

    for method in METHODS:
        rows = df[(df["prior"] == setting) & (df["task_kind"] == task_kind) & (df["importance_method"] == method)]

        if len(rows) != 1:
            raise ValueError(f"Expected one result for {setting}, {task_kind}, {method}; found {len(rows)}")

        value = float(rows.iloc[0][METRICS[task_kind]])

        if not np.isfinite(value):
            raise ValueError(f"Invalid value for {setting}, {task_kind}, {method}")

        values.append(value)

    return values


def format_values(values):
    rounded = [round(value, 3) for value in values]
    best = max(rounded)

    return [rf"\textbf{{{value:.3f}}}" if value == best else f"{value:.3f}" for value in rounded]


def generate_table(df):
    lines = [
        r"\begin{table}[htbp]",
        r"    \centering",
        r"    \small",
        r"    \setlength{\tabcolsep}{4pt}",
        r"    \caption{Predictive performance of TabPFN V2 under SCM distribution shifts across four importance definitions at a fixed supervision start fraction of 0.3. Best results within each task and setting are highlighted in bold.}",
        r"    \label{tab:prediction_scm_ood}",
        r"    \begin{tabular}{lcccccccc}",
        r"        \toprule",
        r"        & \multicolumn{4}{c}{Classification (Accuracy)} & \multicolumn{4}{c}{Regression ($R^2$)} \\",
        r"        \cmidrule(lr){2-5} \cmidrule(lr){6-9}",
        "        Setting & " + " & ".join(list(METHODS.values()) * 2) + r" \\",
        r"        \midrule",
    ]

    for setting, display_name in SETTINGS.items():
        cls_values = format_values(get_values(df, setting, "classification"))
        reg_values = format_values(get_values(df, setting, "regression"))

        lines.append("        " + " & ".join([display_name] + cls_values + reg_values) + r" \\")

        if setting == "baseline":
            lines.append(r"        \midrule")

    lines.extend([
        r"        \bottomrule",
        r"    \end{tabular}",
        r"\end{table}",
    ])

    return "\n".join(lines)


def main():
    df = load_results()
    latex = generate_table(df)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUT_DIR / "prediction_scm_ood_start0.3_epoch4.tex"
    output_path.write_text(latex, encoding="utf-8")

    print(f"\n{latex}")
    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()