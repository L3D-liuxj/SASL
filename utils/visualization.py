import matplotlib.pyplot as plt
plt.switch_backend('Agg')
from matplotlib.ticker import MaxNLocator
import os
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import csv
from datetime import datetime


def plot_observed_vs_predicted(csv_path, data_type, save_name="scatter.png"):
    """Plot observed versus predicted AGB with publication-style formatting."""
    save_dir = os.path.dirname(csv_path)
    save_path = os.path.join(save_dir, save_name)

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.titlesize": 20,
        "axes.labelsize": 20,
        "xtick.labelsize": 20,
        "ytick.labelsize": 20,
        "legend.fontsize": 18,
        "mathtext.fontset": "dejavuserif",
        "mathtext.rm": "Times New Roman",
    })

    df = pd.read_csv(csv_path)
    y_true = df["true_agb"].values
    y_pred = df["pred_agb"].values

    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    y_true_mean = np.mean(y_true)
    rrmse = rmse / y_true_mean * 100.0

    plt.figure(figsize=(8, 8), dpi=150)
    plt.scatter(y_true, y_pred, color="#4C72B0", alpha=0.7, s=60)

    min_val = min(np.min(y_true), np.min(y_pred))
    max_val = max(np.max(y_true), np.max(y_pred))
    lims = [min_val, max_val]
    plt.plot(lims, lims, "--", c="black", lw=1.8, label="1:1 line")

    plt.xlabel("Observed AGB (Mg/ha)")
    plt.ylabel("Predicted AGB (Mg/ha)")
    plt.title(f"Predicted result for {data_type}")

    text_info = (
        f"N = {len(y_true)}\n"
        f"$\\mathrm{{R}}^2$ = {r2:.4f}\n"
        f"RMSE = {rmse:.4f}\n"
        f"MAE = {mae:.4f}"
    )
    plt.text(
        0.04, 0.96, text_info,
        transform=plt.gca().transAxes,
        va="top",
        fontsize=18,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.7)
    )

    ax = plt.gca()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.grid(alpha=0.3, linestyle="--")
    plt.legend(loc="lower right")
    plt.tight_layout()

    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()


def save_predictions(args, dataset_name, plot_names, true_agb, pred_agb,
                     csv_dir=None, partitions=None):
    """Save predictions with original dataset partitions."""
    os.makedirs(csv_dir, exist_ok=True)
    csv_path = os.path.join(csv_dir, "predictions.csv")


    if partitions is None:
        partitions = ["unknown"] * len(plot_names)

    if not (len(plot_names) == len(true_agb) == len(pred_agb) == len(partitions)):
        raise ValueError("Prediction and partition lengths do not match.")

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["plot_name", "true_agb", "pred_agb", "partition"])

        for name, true_value, pred_value, partition in zip(
            plot_names, true_agb, pred_agb, partitions
        ):
            writer.writerow([
                name,
                float(true_value),
                float(pred_value),
                partition,
            ])

    plot_observed_vs_predicted(
        csv_path=csv_path,
        data_type=dataset_name,
        save_name="scatter.png",
    )
    return csv_path


