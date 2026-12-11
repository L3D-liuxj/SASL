from typing import Union
import numpy as np
import torch


def transform_label(label, mode="raw", mean=None, std=None):
    """Transform AGB labels."""
    if np.isnan(label):
        return np.float32(label)

    if mode in {None, "raw"}:
        return np.float32(label)

    if mode == "label2log":
        return np.float32(label_trans_by_log(np.float32(label)))

    if mode == "label2mean_sd":
        if mean is None or std is None:
            raise ValueError("label_mean and label_std are required for label2mean_sd.")
        return np.float32(label_trans_by_mean_sd(np.float32(label), mean, std))

    raise ValueError(f"Unsupported label transformation mode: {mode}")


def inverse_transform_label(
    label,
    mode="raw",
    mean=None,
    std=None,
):
    """Inverse-transform AGB labels."""
    if mode in {None, "raw"}:
        return label

    if mode == "label2log":
        return label_inv_trans_by_log(label)

    if mode == "label2mean_sd":
        if mean is None or std is None:
            raise ValueError("label_mean and label_std are required for label2mean_sd.")
        return label_inv_trans_by_mean_sd(label, mean, std)

    raise ValueError(f"Unsupported label transformation mode: {mode}")


def label_trans_by_log(
    y: Union[np.ndarray, torch.Tensor],
    eps: float = 1e-6,
):
    """Log transformation: y_log = log(y + eps)."""
    if isinstance(y, torch.Tensor):
        return torch.log(y + eps)
    return np.log(y + eps)


def label_inv_trans_by_log(
    y_log: Union[np.ndarray, torch.Tensor],
    eps: float = 1e-6,
):
    """Inverse log transformation: y = exp(y_log) - eps."""
    if isinstance(y_log, torch.Tensor):
        return torch.exp(y_log) - eps
    return np.exp(y_log) - eps


def label_trans_by_mean_sd(
    y: Union[np.ndarray, torch.Tensor],
    mean: float,
    std: float,
):
    """Z-score transformation: z = (y - mean) / std."""
    if isinstance(y, torch.Tensor):
        return (y - mean) / std
    return (np.asarray(y) - mean) / std


def label_inv_trans_by_mean_sd(
    z: Union[np.ndarray, torch.Tensor],
    mean: float,
    std: float,
):
    """Inverse z-score transformation: y = z * std + mean."""
    if isinstance(z, torch.Tensor):
        return z * std + mean
    return np.asarray(z) * std + mean