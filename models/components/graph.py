
import torch


def knn(x, k):
    """Return k-nearest-neighbor indices for point features.

    Args:
        x: [B, C, N]

    Returns:
        idx: [B, N, K]
    """
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x ** 2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)
    idx = pairwise_distance.topk(k=k, dim=-1)[1]
    return idx


def get_graph_feature(x, args, k=20, idx=None):
    """Construct EdgeConv graph features.

    Args:
        x: [B, C, N]
        args: Training configuration with ``cuda`` attribute.
        k: Number of nearest neighbors.
        idx: Optional precomputed KNN indices.

    Returns:
        feature: [B, 2C, N, K]
    """
    batch_size, num_dims, num_points = x.size()
    x = x.view(batch_size, num_dims, num_points)

    if idx is None:
        idx = knn(x, k=k)

    device = x.device
    idx_base = torch.arange(batch_size, device=device).view(-1, 1, 1) * num_points
    idx = (idx + idx_base).view(-1)

    x = x.transpose(2, 1).contiguous()  # [B, N, C]
    neighbor = x.view(batch_size * num_points, num_dims)[idx, :]
    neighbor = neighbor.view(batch_size, num_points, k, num_dims)

    center = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)

    # EdgeConv feature = relative feature + center feature.
    feature = torch.cat((neighbor - center, center), dim=3)
    feature = feature.permute(0, 3, 1, 2).contiguous()  # [B, 2C, N, K]

    return feature