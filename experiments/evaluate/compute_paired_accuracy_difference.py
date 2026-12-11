from pathlib import Path
import pandas as pd


ROOT = Path("results/training")
OUT_DIR = Path("results/evaluation")
METRICS_PATH = "openml_eval/real_eval_30repeats_metrics_each_repeat.csv"

WO_IMP = "scm_classification_imp_weight0_epoch4_v2"
W_IMP = "scm_classification_mi_w_imp_start0.3_epoch4_v2"


def main():
    wo = pd.read_csv(ROOT / WO_IMP / METRICS_PATH)
    w = pd.read_csv(ROOT / W_IMP / METRICS_PATH)

    wo = wo[["dataset", "repeat", "accuracy"]].rename(columns={"accuracy": "accuracy_wo_imp"})
    w = w[["dataset", "repeat", "accuracy"]].rename(columns={"accuracy": "accuracy_w_imp"})

    paired = wo.merge(w, on=["dataset", "repeat"], how="inner", validate="one_to_one")

    paired["delta_accuracy"] = paired["accuracy_w_imp"] - paired["accuracy_wo_imp"]

    summary = paired.groupby("dataset", sort=False).agg(
        n_repeats=("delta_accuracy", "count"),
        accuracy_wo_imp_mean=("accuracy_wo_imp", "mean"),
        accuracy_wo_imp_std=("accuracy_wo_imp", "std"),
        accuracy_w_imp_mean=("accuracy_w_imp", "mean"),
        accuracy_w_imp_std=("accuracy_w_imp", "std"),
        delta_accuracy_mean=("delta_accuracy", "mean"),
        delta_accuracy_var=("delta_accuracy", "var"),
        delta_accuracy_std=("delta_accuracy", "std"),
    ).reset_index()

    correlations = {
        name: group["accuracy_wo_imp"].corr(group["accuracy_w_imp"])
        if group["accuracy_wo_imp"].nunique() > 1 and group["accuracy_w_imp"].nunique() > 1
        else float("nan")
        for name, group in paired.groupby("dataset", sort=False)
    }

    summary["accuracy_correlation"] = summary["dataset"].map(correlations)

    if (summary["n_repeats"] != 30).any():
        print("[WARNING] Some datasets have fewer or more than 30 paired repeats.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    paired.to_csv(OUT_DIR / "real_world_importance_paired_difference_each_repeat.csv", index=False)
    summary.to_csv(OUT_DIR / "real_world_importance_paired_difference.csv", index=False)

    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()