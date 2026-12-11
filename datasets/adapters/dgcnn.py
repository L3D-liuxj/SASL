
import torch


class DGCNNInputAdapter:
    """Convert the unified point-cloud batch to DGCNN input format.

    Input:
        batch["coord"]: [B, N, 3]

    Output:
        x: [B, 3, N]
    """

    def __call__(self, batch):
        coord = batch["coord"]

        return coord.transpose(1, 2).contiguous()

