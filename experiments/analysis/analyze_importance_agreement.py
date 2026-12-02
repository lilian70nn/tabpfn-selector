
import json
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from tqdm import tqdm


INPUT = Path("results/evaluation/importance_task_results.csv")
SUMMARY = Path("results/evaluation/importance_agreement_summary.csv")
OUTPUT = Path("results/figures/importance_agreement.pdf")

METHODS = ["gradient", "eigen_top1", "eigen_90", "mi", "marginal", "permutation"]
LABELS = ["Grad.", "Eig-1", "Eig-90", "MI", "Marg.", "Perm."]
TASK_TYPES = ["Regression", "2 classes", "3 classes", "4 classes"]
THRESHOLD = 1e-8


def compare(a, b):
    ra, rb = rankdata(a), rankdata(b)
    spearman = float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 0 and rb.std() > 0 else np.nan

    ia, ib = np.argsort(-a, kind="stable"), np.argsort(-b, kind="stable")
    valid = a[ia[2]] > THRESHOLD and b[ib[2]] > THRESHOLD
    if len(a) > 3:
        valid &= a[ia[2]] != a[ia[3]] and b[ib[2]] != b[ib[3]]
    overlap = len(set(ia[:3]) & set(ib[:3])) / 3 if valid else np.nan
    return spearman, overlap


df = pd.read_csv(INPUT)
rows = []
groups = df.groupby(["task_type", "task_id"], sort=False)

for (task_type, task_id), group in tqdm(groups, total=groups.ngroups, desc="Agreement"):
    scores = {}
    for item in group.itertuples(index=False):
        if item.method in METHODS and item.status == "ok" and isinstance(item.scores, str):
            scores[item.method] = np.asarray(json.loads(item.scores), dtype=float)

    for method_a, method_b in combinations(METHODS, 2):
        if method_a not in scores or method_b not in scores:
            continue
        a, b = scores[method_a], scores[method_b]
        if len(a) != len(b) or len(a) < 3 or not np.isfinite(a).all() or not np.isfinite(b).all():
            continue

        spearman, overlap = compare(a, b)
        rows.append({"task_type": task_type, "task_id": task_id, "method_a": method_a, "method_b": method_b,
                     "spearman": spearman, "top3_overlap": overlap})

results = pd.DataFrame(rows)
summary = results.groupby(["task_type", "method_a", "method_b"], sort=False).agg(
    spearman_mean=("spearman", "mean"), spearman_std=("spearman", "std"), n_spearman=("spearman", "count"),
    top3_mean=("top3_overlap", "mean"), top3_std=("top3_overlap", "std"), n_top3=("top3_overlap", "count")
).reset_index()

SUMMARY.parent.mkdir(parents=True, exist_ok=True)
summary.to_csv(SUMMARY, index=False)

fig, axes = plt.subplots(2, 4, figsize=(11, 5.5))
fig.subplots_adjust(left=0.13, right=0.89, top=0.89, bottom=0.13, wspace=0.12, hspace=0.20)

for col, task_type in enumerate(TASK_TYPES):
    data = summary[summary["task_type"] == task_type]
    spearman_matrix, top3_matrix = np.eye(6), np.eye(6)

    for item in data.itertuples(index=False):
        i, j = METHODS.index(item.method_a), METHODS.index(item.method_b)
        spearman_matrix[i, j] = spearman_matrix[j, i] = item.spearman_mean
        top3_matrix[i, j] = top3_matrix[j, i] = item.top3_mean

    im_s = axes[0, col].imshow(spearman_matrix, cmap="RdBu", vmin=-1, vmax=1)
    im_t = axes[1, col].imshow(top3_matrix, cmap="Blues", vmin=0, vmax=1)
    axes[0, col].set_title(task_type, fontsize=11, pad=9)

    for row in range(2):
        ax = axes[row, col]
        ax.set_xticks(range(6), LABELS if row == 1 else [""] * 6)
        ax.set_yticks(range(6), LABELS if col == 0 else [""] * 6)
        ax.tick_params(axis="both", length=0, labelsize=8)
        if row == 1:
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
            spine.set_color("#AAAAAA")

fig.text(0.025, 0.68, "Spearman Correlation", rotation=90, va="center", fontsize=11)
fig.text(0.025, 0.28, "Top-3 Overlap", rotation=90, va="center", fontsize=11)

cax1 = fig.add_axes([0.91, 0.58, 0.014, 0.26])
cax2 = fig.add_axes([0.91, 0.20, 0.014, 0.26])
fig.colorbar(im_s, cax=cax1).ax.tick_params(labelsize=8)
fig.colorbar(im_t, cax=cax2).ax.tick_params(labelsize=8)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT, bbox_inches="tight")
fig.savefig(OUTPUT.with_suffix(".png"), dpi=300, bbox_inches="tight")
plt.show()

print("\n=== Agreement Between Methods ===")
print(summary.round(4).to_string(index=False))
print(f"\nSaved: {SUMMARY}")
print(f"Saved: {OUTPUT}")
