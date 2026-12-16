from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


ROOT = Path("results/training")
OUT_DIR = Path("results/figures")
SUMMARY_PATH = "openml_eval/real_eval_metrics_summary.csv"
PAIRED_PATH = Path("results/evaluation/real_world_importance_paired_difference.csv")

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
    "linear_v2": "linear_classification_w_imp_start0.3_epoch4_v2",
    "scm_v2": "scm_classification_mi_w_imp_start0.3_epoch4_v2",
    "scm_v1": "scm_classification_mi_w_imp_start0.3_epoch4_v1",
}

LABELS = {
    "linear_v2": "Linear V2 (IMP)",
    "scm_v2": "SCM V2 (MI)",
    "scm_v1": "SCM V1 (MI)",
    "scm_v2_no_imp": "SCM V2 (No IMP)",
}

COLORS = {
    "linear_v2": "#326B8C",
    "scm_v2": "#39846D",
    "scm_v1": "#7665A7",
    "scm_v2_no_imp": "#777777",
}

MARKERS = {
    "linear_v2": "o",
    "scm_v2": "s",
    "scm_v1": "^",
    "scm_v2_no_imp": "D",
}

METRICS = {
    "prediction": ("prediction_mean", "prediction_std", "Prediction (Accuracy)"),
    "stability": ("importance_ranking_stability", None, "Importance Ranking Stability"),
    "agreement": ("mean_reference_agreement_mean", "mean_reference_agreement_std", "Mean-Reference Agreement"),
}

COMPARISONS = [
    ("Model: V2, Prior: Linear → SCM", "linear_v2", "scm_v2"),
    ("Prior: SCM, Model: V1 → V2", "scm_v1", "scm_v2"),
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


def get_limits(pairs, default=(0, 1)):
    values = []

    for means, stds in pairs:
        available = np.isfinite(means)
        means = means[available]
        stds = np.nan_to_num(stds[available], nan=0.0)

        values.extend(means - stds)
        values.extend(means + stds)

    if not values:
        return default

    vmin, vmax = min(values), max(values)
    pad = max(0.05 * (vmax - vmin), 0.025)

    return vmin - pad, vmax + pad


def get_axis_limits(data, metric):
    pairs = []

    for _, model_a, model_b in COMPARISONS:
        mean_a, std_a, mean_b, std_b, _ = get_paired_values(data, model_a, model_b, metric)
        pairs.extend([(mean_a, std_a), (mean_b, std_b)])

    return get_limits(pairs, default=(0, 1) if metric == "prediction" else (-1, 1))


def plot_point(ax, x, y, std, model):
    if np.isfinite(std):
        ax.errorbar(x, y, xerr=std, fmt="none", ecolor=COLORS[model], elinewidth=1.1, capsize=2.2, capthick=0.9, alpha=0.8, zorder=3)

    ax.plot(x, y, marker=MARKERS[model], color=COLORS[model], markersize=4.5,
            markerfacecolor="white" if model != "scm_v2" else COLORS[model],
            markeredgewidth=1.1, linestyle="none", zorder=4)


def format_panel(ax, xlim, show_labels):
    y = np.arange(len(DATASETS))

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


def plot_paired_panel(ax, mean_a, std_a, mean_b, std_b, model_a, model_b, xlim, show_labels):
    for i in range(len(DATASETS)):
        has_a = np.isfinite(mean_a[i])
        has_b = np.isfinite(mean_b[i])

        if has_a and has_b:
            ax.plot([mean_a[i], mean_b[i]], [i, i], color="#A0A0A0", linewidth=1.2, zorder=2)

        if has_a:
            plot_point(ax, mean_a[i], i, std_a[i], model_a)

        if has_b:
            plot_point(ax, mean_b[i], i, std_b[i], model_b)

    format_panel(ax, xlim, show_labels)


def get_legend_handles(models):
    return [
        Line2D([0], [0], color=COLORS[model], marker=MARKERS[model],
               markersize=5.5, linestyle="none", markeredgewidth=1.1,
               markerfacecolor=COLORS[model] if model == "scm_v2" else "white",
               label=LABELS[model])
        for model in models
    ]


def plot_comparison():
    data = load_results()
    limits = {metric: get_axis_limits(data, metric) for metric in METRICS}

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 11.5))

    for row, (comparison, model_a, model_b) in enumerate(COMPARISONS):
        for col, metric in enumerate(METRICS):
            ax = axes[row, col]

            mean_a, std_a, mean_b, std_b, valid = get_paired_values(data, model_a, model_b, metric)

            plot_paired_panel(ax, mean_a, std_a, mean_b, std_b, model_a, model_b,
                              xlim=limits[metric], show_labels=(col == 0))

            if row == 0:
                ax.set_title(METRICS[metric][2], fontsize=11, fontweight="semibold", pad=10)

            print(f"[Paired] {model_a} vs {model_b} | {metric}: {valid.sum()}/{len(DATASETS)}")

    fig.subplots_adjust(left=0.20, right=0.985, top=0.89, bottom=0.09, wspace=0.13, hspace=0.25)

    for row, (comparison, _, _) in enumerate(COMPARISONS):
        pos = axes[row, 0].get_position()
        fig.text(0.20, pos.y1 + (0.055 if row == 0 else 0.018),
                 f"({chr(97 + row)}) {comparison}", fontsize=12, fontweight="semibold", ha="left")

    fig.legend(handles=get_legend_handles(("linear_v2", "scm_v1", "scm_v2")),
               loc="lower center", bbox_to_anchor=(0.59, 0.02), ncol=3, frameon=False,
               fontsize=11, handlelength=2.0, columnspacing=2.0)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "real_world_openml_classification_comparison.pdf"

    fig.savefig(out_path, format="pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

    print(f"\nSaved: {out_path}")


def plot_importance_comparison():
    if not PAIRED_PATH.is_file():
        raise FileNotFoundError(f"Missing paired summary: {PAIRED_PATH}")

    df = pd.read_csv(PAIRED_PATH)

    if df["dataset"].duplicated().any():
        raise ValueError(f"Duplicate datasets in {PAIRED_PATH}")

    missing = [name for name in DATASETS if name not in df["dataset"].values]

    if missing:
        print(f"[WARNING] Missing paired results: {', '.join(missing)}")

    df = df.set_index("dataset").reindex(list(DATASETS))

    mean_wo = df["accuracy_wo_imp_mean"].to_numpy(dtype=float)
    std_wo = df["accuracy_wo_imp_std"].to_numpy(dtype=float)
    mean_w = df["accuracy_w_imp_mean"].to_numpy(dtype=float)
    std_w = df["accuracy_w_imp_std"].to_numpy(dtype=float)
    delta_mean = df["delta_accuracy_mean"].to_numpy(dtype=float)
    delta_std = df["delta_accuracy_std"].to_numpy(dtype=float)
    correlation = df["accuracy_correlation"].to_numpy(dtype=float)

    prediction_xlim = get_limits([(mean_wo, std_wo), (mean_w, std_w)])

    available = np.isfinite(delta_mean)

    if available.any():
        delta_extent = np.abs(delta_mean[available]) + np.nan_to_num(delta_std[available], nan=0.0)
        delta_limit = max(float(delta_extent.max()) * 1.10, 0.025)
    else:
        delta_limit = 0.1

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 6.5))

    # Panel 1: Prediction accuracy
    plot_paired_panel(axes[0], mean_wo, std_wo, mean_w, std_w, "scm_v2_no_imp", "scm_v2",
                      xlim=prediction_xlim, show_labels=True)

    axes[0].set_title("Prediction (Accuracy)", fontsize=11, fontweight="semibold", pad=10)

    # Panel 2: Paired accuracy difference
    ax = axes[1]
    ax.axvline(0, color="#888888", linestyle="--", linewidth=1.0, zorder=2)

    for i in range(len(DATASETS)):
        if not np.isfinite(delta_mean[i]):
            continue

        if np.isfinite(delta_std[i]):
            ax.errorbar(delta_mean[i], i, xerr=delta_std[i], fmt="none", ecolor="#326B8C",
                        elinewidth=1.1, capsize=2.2, capthick=0.9, alpha=0.8, zorder=3)

        ax.plot(delta_mean[i], i, marker="o", color="#326B8C", markersize=4.5, linestyle="none", zorder=4)

    format_panel(ax, (-delta_limit, delta_limit), show_labels=False)
    ax.set_title("Paired Accuracy Difference", fontsize=11, fontweight="semibold", pad=10)
    ax.set_xlabel(r"$\Delta$ Accuracy (With IMP $-$ Without IMP)")

    # Panel 3: Paired accuracy correlation
    ax = axes[2]
    ax.axvline(0, color="#888888", linestyle="--", linewidth=1.0, zorder=2)

    for i in range(len(DATASETS)):
        if np.isfinite(correlation[i]):
            ax.plot(correlation[i], i, marker="o", color="#7665A7", markersize=4.5, linestyle="none", zorder=4)

    format_panel(ax, (-1, 1), show_labels=False)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_title("Paired Accuracy Correlation", fontsize=11, fontweight="semibold", pad=10)
    ax.set_xlabel("Pearson Correlation")

    fig.subplots_adjust(left=0.20, right=0.985, top=0.87, bottom=0.15, wspace=0.13)

    fig.text(0.20, 0.965, "Model: V2, Prior: SCM, Importance: Without → With",
             fontsize=12, fontweight="semibold", ha="left")

    legend_handles = get_legend_handles(("scm_v2_no_imp", "scm_v2"))
    legend_handles.append(Line2D([0], [0], color="#326B8C", marker="o", markersize=5.5,
                                 linestyle="none", label=r"$\Delta$ Accuracy"))
    legend_handles.append(Line2D([0], [0], color="#7665A7", marker="o", markersize=5.5,
                                 linestyle="none", label="Accuracy Correlation"))

    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.59, 0.02),
               ncol=4, frameon=False, fontsize=11, handlelength=2.0, columnspacing=1.5)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "real_world_openml_classification_importance_comparison.pdf"

    fig.savefig(out_path, format="pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

    print(f"\nSaved: {out_path}")


def plot_accuracy_variability_comparison():
    models = {
        "scm_v2_no_imp": "scm_classification_imp_weight0_epoch4_v2",
        "scm_v2": "scm_classification_mi_w_imp_start0.3_epoch4_v2",
    }

    settings = {
        "Both Vary": "real_eval_30repeats_summary.csv",
        "Fixed Split": "real_eval_30repeats_fixed_split_summary.csv",
        "Fixed Feature Order": "real_eval_30repeats_fixed_feature_order_summary.csv",
    }

    data = {}
    pairs = []

    for setting, filename in settings.items():
        data[setting] = {}

        for model, folder in models.items():
            path = ROOT / folder / "openml_eval" / filename
            if not path.is_file():
                raise FileNotFoundError(f"Missing summary: {path}")
            df = pd.read_csv(path)
            df = df.set_index("dataset").reindex(list(DATASETS))
            means = df["accuracy_mean"].to_numpy(dtype=float)
            stds = df["accuracy_std"].to_numpy(dtype=float)
            data[setting][model] = (means, stds)
            pairs.append((means, stds))

    # Shared x-axis limits across all three panels
    xlim = get_limits(pairs)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 6.5))
    for col, setting in enumerate(settings):
        mean_wo, std_wo = data[setting]["scm_v2_no_imp"]
        mean_w, std_w = data[setting]["scm_v2"]

        plot_paired_panel(
            axes[col], mean_wo, std_wo, mean_w, std_w,
            "scm_v2_no_imp", "scm_v2", xlim=xlim, show_labels=(col == 0),
        )

        axes[col].set_title(setting, fontsize=11, fontweight="semibold", pad=10)
        axes[col].set_xlabel("Accuracy")

        mean_std_wo = np.nanmean(std_wo)
        mean_std_w = np.nanmean(std_w)

        axes[col].text(
            0.5, -0.15, rf"$\bar{{\sigma}}_{{\mathrm{{acc}}}}$: {mean_std_wo:.4f} (No IMP) | {mean_std_w:.4f} (MI)",
            transform=axes[col].transAxes, ha="center", va="top", fontsize=10,
        )

    fig.subplots_adjust(left=0.20, right=0.985, top=0.87, bottom=0.22, wspace=0.13)
    fig.text(
        0.20, 0.965, "Prediction Accuracy under Different Evaluation Settings",
        fontsize=12, fontweight="semibold", ha="left",
    )

    fig.legend(
        handles=get_legend_handles(("scm_v2_no_imp", "scm_v2")), loc="lower center",
        bbox_to_anchor=(0.59, 0.02), ncol=2, frameon=False, fontsize=11,
        handlelength=2.0, columnspacing=2.0,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "real_world_openml_accuracy_variability.pdf"
    fig.savefig(out_path, format="pdf", bbox_inches="tight", pad_inches=0.08,)
    plt.close(fig)
    print(f"\nSaved: {out_path}")

if __name__ == "__main__":
    plot_comparison()
    plot_importance_comparison()
    plot_accuracy_variability_comparison()