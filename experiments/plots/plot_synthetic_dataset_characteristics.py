from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from matplotlib.ticker import MaxNLocator


DATA_PATH = Path("results/evaluation/synthetic_dataset_characteristics.csv")
OUT_DIR = Path("results/figures")

CHARACTERISTICS = {
    "feature_dependency": "Feature Dependency",
    "mean_target_mi": "Mean Target MI",
    "mi_concentration": "MI Concentration",
    "n_samples": "Sample Size",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
})


def main():
    df = pd.read_csv(DATA_PATH)

    y = df["delta_accuracy"].to_numpy(dtype=float)
    y_limit = max(np.abs(y[np.isfinite(y)]).max() * 1.15, 0.01)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), sharey=True)

    for i, (column, label) in enumerate(CHARACTERISTICS.items()):
        ax = axes.flat[i]

        x = df[column].to_numpy(dtype=float)
        valid = np.isfinite(x) & np.isfinite(y)
        x_valid, y_valid = x[valid], y[valid]

        if np.unique(x_valid).size > 1 and np.unique(y_valid).size > 1:
            rho, p_value = spearmanr(x_valid, y_valid)
        else:
            rho, p_value = np.nan, np.nan

        ax.axhline(0, color="#888888", linestyle="--", linewidth=1.0, zorder=2)
        ax.scatter(x_valid, y_valid, color="#326B8C", s=14, alpha=0.35, edgecolors="none", zorder=3)

        ax.set_title(f"({chr(97 + i)}) {label}", fontsize=11, fontweight="semibold", pad=10)
        ax.set_xlabel(label)
        ax.set_ylim(-y_limit, y_limit)

        if i % 2 == 0:
            ax.set_ylabel(r"$\Delta$ Accuracy")

        annotation = rf"Spearman $\rho$ = {rho:.3f}" if np.isfinite(rho) else "Spearman correlation undefined"

        ax.text(0.97, 0.96, annotation, transform=ax.transAxes,
                ha="right", va="top", fontsize=9)

        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="both", color="#E4E7EB", linewidth=0.8)
        ax.set_axisbelow(True)

        for spine in ax.spines.values():
            spine.set_color("#B5B5B5")
            spine.set_linewidth(0.8)

        ax.tick_params(axis="both", colors="#555555", length=3, width=0.7)

        print(f"{label:25s} | n={valid.sum():4d} | Spearman rho={rho:+.4f} | p={p_value:.4f}")

    fig.subplots_adjust(left=0.10, right=0.98, top=0.94, bottom=0.09, wspace=0.22, hspace=0.35)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "synthetic_dataset_characteristics.pdf"

    fig.savefig(out_path, format="pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()