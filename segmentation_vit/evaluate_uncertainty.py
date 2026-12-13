from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

FILES = {
    ("ColonBench", "CE"): Path("/dss/dsshome1/07/ra58bim2/mtl_data/segmentation/vit_gastronet_dino_ce_colonbench/multiseed/predictions.csv"),
    ("ColonBench", "EDL"): Path("/dss/dsshome1/07/ra58bim2/mtl_data/segmentation/vit_gastronet_dino_edl_colonbench/multiseed/predictions.csv"),
    ("HyperKvasir", "CE"): Path("/dss/dsshome1/07/ra58bim2/mtl_data/segmentation/vit_gastronet_dino_ce_polyp/multiseed/predictions.csv"),
    ("HyperKvasir", "EDL"): Path("/dss/dsshome1/07/ra58bim2/mtl_data/segmentation/vit_gastronet_dino_edl_polyp/multiseed/predictions.csv"),
}

OUT = Path("/dss/dsshome1/07/ra58bim2/mtl_data/segmentation/uncertainty_results")
OUT.mkdir(parents=True, exist_ok=True)

THRESHOLDS = [0.3, 0.5, 0.7]
results = []

for (dataset, method), path in FILES.items():
    df = pd.read_csv(path)

    required = {"seed", "image", "dice", "iou", "entropy"}
    assert required.issubset(df.columns), f"{path}: Missing columns {required - set(df.columns)}"
    assert df["seed"].nunique() == 5, f"{path}: Expected five seeds"
    assert not df.duplicated(["seed", "image"]).any(), f"{path}: Duplicate records"
    assert np.isfinite(df[["dice", "iou", "entropy"]]).all().all(), f"{path}: Invalid values"
    assert df["dice"].between(0, 1).all(), f"{path}: Invalid Dice values"

    image_sets = df.groupby("seed")["image"].apply(set)
    assert all(images == image_sets.iloc[0] for images in image_sets), f"{path}: Different validation images across seeds"

    print(f"\n===== {dataset} | {method} =====")

    for seed, group in df.groupby("seed"):
        dice = group["dice"].to_numpy()
        entropy = group["entropy"].to_numpy()
        error = 1.0 - dice
        n = len(group)

        # Spearman correlation between uncertainty and segmentation error
        rho = spearmanr(entropy, error).statistic

        # Risk-coverage: retain low-uncertainty images first
        order = np.argsort(entropy, kind="stable")
        risk = np.cumsum(error[order]) / np.arange(1, n + 1)
        aurc = risk.mean()

        # Oracle and excess AURC
        oracle_risk = np.cumsum(np.sort(error)) / np.arange(1, n + 1)
        excess_aurc = aurc - oracle_risk.mean()

        row = {
            "dataset": dataset, "method": method, "seed": seed, "n_images": n,
            "mean_dice": dice.mean(), "mean_iou": group["iou"].mean(),
            "mean_entropy": entropy.mean(), "spearman": rho,
            "aurc": aurc, "excess_aurc": excess_aurc,
        }

        # Segmentation failure detection
        for threshold in THRESHOLDS:
            failures = (dice < threshold).astype(int)
            row[f"auroc_{threshold}"] = roc_auc_score(failures, entropy) if np.unique(failures).size == 2 else np.nan
            row[f"failure_rate_{threshold}"] = failures.mean()

        results.append(row)
        print(f"Seed {seed}: Dice={dice.mean():.4f}, Entropy={entropy.mean():.4f}, Spearman={rho:.4f}, AURC={aurc:.4f}, AUROC@0.5={row['auroc_0.5']:.4f}")

# Save individual seed results
results = pd.DataFrame(results)
results.to_csv(OUT / "uncertainty_by_seed.csv", index=False)

# Calculate mean and sample standard deviation across five seeds
metrics = ["mean_dice", "mean_iou", "mean_entropy", "spearman", "aurc", "excess_aurc"]
metrics += [f"auroc_{t}" for t in THRESHOLDS]
metrics += [f"failure_rate_{t}" for t in THRESHOLDS]

summary = results.groupby(["dataset", "method"], sort=False)[metrics].agg(["mean", "std", "count"])
summary.columns = ["_".join(col) for col in summary.columns]
summary.reset_index().to_csv(OUT / "uncertainty_mean_sd.csv", index=False)

# Print final results
print("\n========== FINAL RESULTS ==========")

for (dataset, method), group in results.groupby(["dataset", "method"], sort=False):
    print(f"\n{dataset} | {method}")
    for metric in metrics:
        values = group[metric]
        print(f"{metric:25s}: {values.mean():.4f} ± {values.std():.4f} (n={values.count()})")

print(f"\nSaved: {OUT / 'uncertainty_by_seed.csv'}")
print(f"Saved: {OUT / 'uncertainty_mean_sd.csv'}")