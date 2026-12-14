from pathlib import Path
import pandas as pd


PATH = Path("results/evaluation/synthetic_dataset_characteristics.csv")

df = pd.read_csv(PATH)

characteristics = [
    "feature_dependency",
    "mean_target_mi",
    "mi_concentration",
    "n_samples",
    "n_features",
    "n_classes",
]

metrics = [
    "accuracy_wo_imp",
    "accuracy_w_imp",
    "delta_accuracy",
]

corr = df[characteristics + metrics].corr(method="spearman")
corr = corr.loc[characteristics, metrics]

print("\nSpearman correlation:")
print(corr.round(4).to_string())