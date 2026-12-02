
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


INPUT = Path("results/evaluation/importance_characteristics_summary.csv")
OUTPUT = Path("results/figures/importance_characteristics.pdf")

METHODS = ["gradient", "eigen_top1", "eigen_90", "mi", "marginal", "permutation"]
METHOD_LABELS = ["Grad.", "Eig-1", "Eig-90", "MI", "Marg.", "Perm."]
TASK_TYPES = ["Regression", "2 classes", "3 classes", "4 classes"]

COLOR_TOP1 = "#777777"
COLOR_TOP3 = "#D97849"
COLOR_NONZERO = "#555555"


def draw_points(ax, x, mean, std, color, label=None):
    mean, std = np.asarray(mean), np.asarray(std)
    lower = np.minimum(std, mean)
    upper = np.minimum(std, 1 - mean)
    return ax.errorbar(x, mean, yerr=[lower, upper], fmt="o", color=color, markersize=4.5,
                       elinewidth=1.1, capsize=2, capthick=1.1, label=label, zorder=3)



df = pd.read_csv(INPUT).set_index(["task_type", "method"])

fig, axes = plt.subplots(2, 4, figsize=(10, 5), sharex=True, sharey=True)
fig.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.22, hspace=0.12, wspace=0.04)

x = np.arange(len(METHODS))

for col, task_type in enumerate(TASK_TYPES):
    data = df.loc[[(task_type, method) for method in METHODS]]
    ax_top, ax_bottom = axes[:, col]

    draw_points(ax_top, x, data["top1_mean"], data["top1_std"], COLOR_TOP1, "Top-1" if col == 0 else None)
    draw_points(ax_top, x, data["top3_mean"], data["top3_std"], COLOR_TOP3, "Top-3" if col == 0 else None)
    draw_points(ax_bottom, x, data["nonzero_ratio_mean"], data["nonzero_ratio_std"], COLOR_NONZERO)

    ax_top.set_title(task_type, fontsize=11, pad=10)

    for ax in (ax_top, ax_bottom):
        ax.set_box_aspect(0.75)
        ax.set_xlim(-0.5, len(METHODS) - 0.5)
        ax.set_ylim(0, 1)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.grid(axis="y", color="#E5E5E5", linewidth=0.9)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", labelsize=9)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.6)
            spine.set_color("#AAAAAA")

    ax_bottom.set_xticks(x)
    ax_bottom.set_xticklabels(METHOD_LABELS, rotation=45, ha="right", fontsize=9)

    if col > 0:
        ax_top.tick_params(axis="y", labelleft=False)
        ax_bottom.tick_params(axis="y", labelleft=False)

axes[0, 0].set_ylabel("Top-1 / Top-3", fontsize=10)
axes[1, 0].set_ylabel("Nonzero Ratio", fontsize=10)

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=2, frameon=False, fontsize=10)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT, bbox_inches="tight")
fig.savefig(OUTPUT.with_suffix(".png"), dpi=300, bbox_inches="tight")
plt.show()
