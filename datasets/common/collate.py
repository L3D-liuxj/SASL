
import torch


def collate_pointcloud(batch):
    """Collate point-cloud samples into a unified base batch."""
    coord = torch.stack([
        torch.as_tensor(item["coord"], dtype=torch.float32)
        for item in batch
    ], dim=0)

    feat = torch.stack([
        torch.as_tensor(item["feat"], dtype=torch.float32)
        for item in batch
    ], dim=0)

    height = torch.stack([
        torch.as_tensor(item["height"], dtype=torch.float32)
        for item in batch
    ], dim=0)

    result = {
        "coord": coord,
        "feat": feat,
        "height": height,
        "plot_name": [item["plot_name"] for item in batch],
    }


    if "label" in batch[0]:
        for key in ("label", "label_raw"):
            result[key] = torch.stack([item[key] for item in batch])
    return result
