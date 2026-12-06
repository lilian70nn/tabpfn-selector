import re
from pathlib import Path

import pandas as pd


ROOT = Path("results/training")
CROSS_PRIOR_PATH = Path("results/evaluation/robustness_cross_prior_imp_weight0_v2.csv")
OUTPUT_PATH = Path("results/tables/robustness_cross_prior_v2.tex")

MODELS = {
    "classification": {
        "linear": "linear_classification_imp_weight0_epoch4_v2",
        "scm": "scm_classification_imp_weight0_epoch4_v2",
    },
    "regression": {
        "linear": "linear_regression_imp_weight0_epoch4_v2",
        "scm": "scm_regression_imp_weight0_epoch4_v2",
    },
}

METRICS = {
    "classification": "accuracy",
    "regression": "r2",
}

PRIORS = ("linear", "scm")
TASKS = ("classification", "regression")


def read_best_validation(task_kind, prior):
    path = ROOT / MODELS[task_kind][prior] / "train_log.txt"

    if not path.is_file():
        raise FileNotFoundError(path)

    content = path.read_text(encoding="utf-8")

    best_steps = re.findall(r"^\[best\]\s+step\s+(\d+)", content, flags=re.MULTILINE)

    if not best_steps:
        raise ValueError(f"No best checkpoint found in {path}")

    best_step = int(best_steps[-1])
    metric = METRICS[task_kind]

    for line in reversed(content.splitlines()):
        match = re.match(r"\[val\]\s+step\s+(\d+)", line)

        if match is None or int(match.group(1)) != best_step:
            continue

        metric_match = re.search(rf"\|\s*{metric}\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", line)

        if metric_match is None:
            raise ValueError(f"Missing {metric} in {line}")

        value = float(metric_match.group(1))

        print(f"[In-distribution] {task_kind} | {prior} -> {prior} | step {best_step} | {metric}: {value:.4f}")

        return value

    raise ValueError(f"No validation record for best step {best_step} in {path}")


def read_cross_prior(df, task_kind, train_prior, eval_prior):
    rows = df[(df["task_kind"] == task_kind) & (df["train_prior"] == train_prior) & (df["eval_prior"] == eval_prior)]

    if len(rows) != 1:
        raise ValueError(f"Expected one result for {task_kind}: {train_prior} -> {eval_prior}, found {len(rows)}")

    metric = METRICS[task_kind]
    value = float(rows.iloc[0][metric])

    if pd.isna(value):
        raise ValueError(f"Missing {metric}: {task_kind}, {train_prior} -> {eval_prior}")

    print(f"[Cross-prior] {task_kind} | {train_prior} -> {eval_prior} | {metric}: {value:.4f}")

    return value


def load_results():
    df = pd.read_csv(CROSS_PRIOR_PATH)
    results = {}

    for task_kind in TASKS:
        for train_prior in PRIORS:
            for eval_prior in PRIORS:

                if train_prior == eval_prior:
                    value = read_best_validation(task_kind, train_prior)
                else:
                    value = read_cross_prior(df, task_kind, train_prior, eval_prior)

                results[(task_kind, train_prior, eval_prior)] = value

    return results


def generate_table(results):
    lines = [
        r"\begin{table}[htbp]",
        r"    \centering",
        r"    \small",
        r"    \caption{Predictive performance of TabPFN V2 models trained without importance supervision under in-distribution and cross-prior evaluation. Rows indicate the training prior, while columns indicate the evaluation prior. Best results for each evaluation prior are highlighted in bold.}",
        r"    \label{tab:cross_prior_generalization}",
        r"    \begin{tabular}{lcccc}",
        r"        \toprule",
        r"        & \multicolumn{2}{c}{Classification (Accuracy)} & \multicolumn{2}{c}{Regression ($R^2$)} \\",
        r"        \cmidrule(lr){2-3} \cmidrule(lr){4-5}",
        r"        Training Prior & Linear & SCM & Linear & SCM \\",
        r"        \midrule",
    ]

    for train_prior in PRIORS:
        values = []

        for task_kind in TASKS:
            for eval_prior in PRIORS:
                value = round(results[(task_kind, train_prior, eval_prior)], 3)
                best = max(round(results[(task_kind, prior, eval_prior)], 3) for prior in PRIORS)

                formatted = rf"\textbf{{{value:.3f}}}" if value == best else f"{value:.3f}"
                values.append(formatted)

        lines.append("        " + " & ".join([train_prior.capitalize()] + values) + r" \\")

    lines.extend([
        r"        \bottomrule",
        r"    \end{tabular}",
        r"\end{table}",
    ])

    return "\n".join(lines)


def main():
    results = load_results()
    latex = generate_table(results)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(latex, encoding="utf-8")

    print(f"\n{latex}")
    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()