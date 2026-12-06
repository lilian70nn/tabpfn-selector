from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


ROOT = Path("results/training")
OUT_DIR = Path("results/figures")
SUMMARY_PATH = "openml_eval/real_eval_metrics_summary.csv"

DATASETS = {
    "blood-transfusion-service-center": 46913,
    "diabetes": 46921,
    "credit-g": 46918,
    "qsar-biodeg": 46952,
    "Fitness_Club": 46927,
    "Is-this-a-good-customer": 46938,
    "Marketing_Campaign": 46940,
    "hazelnut-spread-contaminant-detection": 46930,
    "seismic-bumps": 46956,
    "churn": 46915,
    "polish_companies_bankruptcy": 46950,
    "Bank_Customer_Churn": 46911,
    "heloc": 46932,
    "jmlr": 46979,
    "E-CommereShippingData": 46924,
    "online_shoppers_intention": 46947,
    "in_vehicle_coupon_recommendation": 46937,
    "breast-w": 15,
    "breast-cancer": 13,
    "ionosphere": 59,
    "spambase": 44,
    "kr-vs-kp": 3,
    "mushroom": 24,
}

DISPLAY_NAMES = {
    "blood-transfusion-service-center": "blood-transfusion",
    "hazelnut-spread-contaminant-detection": "hazelnut-spread",
    "in_vehicle_coupon_recommendation": "in-vehicle-coupon",
    "polish_companies_bankruptcy": "polish-bankruptcy",
}

MODELS = {
    "linear_v1": "linear_classification_w_imp_start0.3_epoch4_v1",
    "linear_v2": "linear_classification_w_imp_start0.3_epoch4_v2",
    "linear_v2_no_imp": "linear_classification_imp_weight0_epoch4_v2",
    "scm_v2_no_imp": "scm_classification_imp_weight0_epoch4_v2",
}

LABELS = {
    "linear_v1": "Linear V1 (IMP)",
    "linear_v2": "Linear V2 (IMP)",
    "linear_v2_no_imp": "Linear V2 (No IMP)",
    "scm_v2_no_imp": "SCM V2 (No IMP)",
}

COLORS = {
    "linear_v1": "#C16A44",
    "linear_v2": "#326B8C",
    "linear_v2_no_imp": "#B8902F",
    "scm_v2_no_imp": "#777777",
}

MARKERS = {
    "linear_v1": "v",
    "linear_v2": "o",
    "linear_v2_no_imp": "P",
    "scm_v2_no_imp": "D",
}

METRICS = {
    "prediction": ("prediction_mean", "prediction_std", "Prediction (Accuracy)"),
    "stability": ("importance_ranking_stability", None, "Importance Ranking Stability"),
    "agreement": ("mean_reference_agreement_mean", "mean_reference_agreement_std", "Mean-Reference Agreement"),
}

COMPARISONS = [
    ("Prior: Linear, Model: V1 → V2", "linear_v1", "linear_v2"),
    ("Model: V2, Prior: Linear, Importance: Without → With", "linear_v2_no_imp", "linear_v2"),
    ("Model: V2, Importance: Without, Prior: Linear → SCM", "linear_v2_no_imp", "scm_v2_no_imp"),
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 8,
    "legend.fontsize": 9,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
})


def load_results():
    data = {}

    for model, folder in MODELS.items():
        path = ROOT / folder / SUMMARY_PATH

        if not path.is_file():
            raise FileNotFoundError(f"Missing summary: {path}")

        df = pd.read_csv(path)

        if df["dataset"].duplicated().any():
            raise ValueError(f"Duplicate datasets in {path}")

        df = df.set_index("dataset")
        available = [name for name in DATASETS if name in df.index]
        missing = [name for name in DATASETS if name not in df.index]

        print(f"[OK] {model}: {len(available)}/{len(DATASETS)} datasets")

        if missing:
            print(f"     Missing: {', '.join(missing)}")

        data[model] = df.reindex(list(DATASETS))

    return data


def get_paired_values(data, model_a, model_b, metric):
    mean_col, std_col, _ = METRICS[metric]

    mean_a = data[model_a][mean_col].to_numpy(dtype=float)
    mean_b = data[model_b][mean_col].to_numpy(dtype=float)

    if std_col is not None:
        std_a = data[model_a][std_col].to_numpy(dtype=float)
        std_b = data[model_b][std_col].to_numpy(dtype=float)
    else:
        std_a = np.full(len(DATASETS), np.nan)
        std_b = np.full(len(DATASETS), np.nan)

    valid = np.isfinite(mean_a) & np.isfinite(mean_b)

    return mean_a, std_a, mean_b, std_b, valid


def get_axis_limits(data, metric):
    values = []

    for row, (_, model_a, model_b) in enumerate(COMPARISONS):
        if row >= 1 and metric != "prediction":
            continue

        mean_a, std_a, mean_b, std_b, valid = get_paired_values(data, model_a, model_b, metric)

        for means, stds in [(mean_a, std_a), (mean_b, std_b)]:
            available = np.isfinite(means)
            means = means[available]
            stds = np.nan_to_num(stds[available], nan=0.0)

            values.extend(means - stds)
            values.extend(means + stds)

    if not values:
        return (0, 1) if metric == "prediction" else (-1, 1)

    vmin, vmax = min(values), max(values)
    pad = max(0.05 * (vmax - vmin), 0.025)

    return vmin - pad, vmax + pad


def plot_point(ax, x, y, std, model):
    if np.isfinite(std):
        ax.errorbar(
            x, y, xerr=std, fmt="none",
            ecolor=COLORS[model], elinewidth=1.1,
            capsize=2.2, capthick=0.9, alpha=0.8, zorder=3,
        )

    ax.plot(
        x, y, marker=MARKERS[model], color=COLORS[model],
        markersize=4.5, markerfacecolor="white",
        markeredgewidth=1.1, linestyle="none", zorder=4,
    )


def plot_panel(ax, data, model_a, model_b, metric, xlim, show_labels):
    mean_a, std_a, mean_b, std_b, valid = get_paired_values(data, model_a, model_b, metric)
    y = np.arange(len(DATASETS))

    for i in range(len(DATASETS)):
        has_a = np.isfinite(mean_a[i])
        has_b = np.isfinite(mean_b[i])

        if has_a and has_b:
            ax.plot([mean_a[i], mean_b[i]], [y[i], y[i]],
                    color="#A0A0A0", linewidth=1.2, zorder=2)

        if has_a:
            plot_point(ax, mean_a[i], y[i], std_a[i], model_a)

        if has_b:
            plot_point(ax, mean_b[i], y[i], std_b[i], model_b)

    # Panel formatting
    ax.set_xlim(*xlim)
    ax.set_ylim(len(DATASETS) - 0.5, -0.5)
    ax.set_yticks(y)
    ax.set_yticklabels([DISPLAY_NAMES.get(name, name) for name in DATASETS] if show_labels else [""] * len(DATASETS))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))

    ax.grid(axis="x", color="#E4E7EB", linewidth=0.8)
    ax.grid(axis="y", color="#EEEEEE", linewidth=0.5)
    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_color("#B5B5B5")
        spine.set_linewidth(0.8)

    ax.tick_params(axis="x", colors="#555555", length=3, width=0.7)
    ax.tick_params(axis="y", colors="#555555", length=0)

    print(f"[Paired] {model_a} vs {model_b} | {metric}: {valid.sum()}/{len(DATASETS)}")


def plot_comparison():
    data = load_results()
    limits = {metric: get_axis_limits(data, metric) for metric in METRICS}

    fig, axes = plt.subplots(3, 3, figsize=(14.5, 17.0))

    for row, (comparison, model_a, model_b) in enumerate(COMPARISONS):
        for col, metric in enumerate(METRICS):
            ax = axes[row, col]

            if row >= 1 and metric != "prediction":
                ax.set_axis_off()
                continue

            plot_panel(
                ax, data, model_a, model_b, metric,
                xlim=limits[metric], show_labels=(col == 0),
            )

            if row == 0:
                ax.set_title(METRICS[metric][2], fontsize=11, fontweight="semibold", pad=10)

    fig.subplots_adjust(left=0.20, right=0.985, top=0.92, bottom=0.055, wspace=0.13, hspace=0.25)

    # Row headings
    for row, (comparison, _, _) in enumerate(COMPARISONS):
        pos = axes[row, 0].get_position()
        fig.text(
            0.20, pos.y1 + (0.045 if row == 0 else 0.018),
            f"({chr(97 + row)}) {comparison}",
            fontsize=12, fontweight="semibold", ha="left",
        )

    # One shared legend for all models
    legend_handles = [
        Line2D(
            [0], [0], color=COLORS[model], marker=MARKERS[model],
            markersize=5.5, linestyle="none", markeredgewidth=1.1,
            markerfacecolor="white", label=LABELS[model],
        )
        for model in ("linear_v1", "linear_v2", "linear_v2_no_imp", "scm_v2_no_imp")
    ]

    axes[1, 1].legend(
        handles=legend_handles, loc="center",
        ncol=1, frameon=False, fontsize=11,
        handlelength=2.0, labelspacing=1.5,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "real_world_openml_classification_additional_comparison.pdf"

    fig.savefig(out_path, format="pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    plot_comparison()
