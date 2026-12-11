import numpy as np
from .dataset import ForestPlotDataset, read_split


def get_label_stats(args):
    if args.label_trans != "label2mean_sd":
        return None, None
    labels = read_split(args.dataroot, "synthetic", "train").agb.to_numpy(dtype=float)
    mean, std = float(labels.mean()), float(labels.std())
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
        raise ValueError("Synthetic training AGB must be finite with positive standard deviation.")
    return mean, std
