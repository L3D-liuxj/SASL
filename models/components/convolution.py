
import torch
import torch.nn as nn


def l2_norm(x, axis=1):
    """L2-normalize features along the specified dimension."""
    norm = torch.norm(x, 2, axis, True)
    return torch.div(x, norm)


class Conv2DBlock(nn.Module):
    """2D convolution block used by DGCNN-style backbones.

    Input:
        [B, Cin, N, K]

    Output:
        [B, Cout, N, K]
    """
    def __init__(self, in_channels, out_channels, kernel_size,
                 num_points=1024, activation="relu", bias=True, k_Neighbor=None):
        super().__init__()
        if activation == "relu":
            act = nn.ReLU(inplace=True)
        elif activation == "leakyrelu":
            act = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        else:
            raise ValueError(f"Unsupported activation: {activation}")
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias),
            # nn.BatchNorm2d(out_channels),
            # nn.InstanceNorm2d(out_channels),
            # TransNorm2d(out_channels),
            nn.LayerNorm([out_channels, num_points, k_Neighbor]),
            act
        )

    def forward(self, x):
        return self.conv(x)


class PointNetConv(nn.Module):
    """Point-wise convolution block used by PointNet.

    Input:
        [B, Cin, N, 1]

    Output:
        [B, Cout, N, 1]
    """
    def __init__(self, in_channels, out_channels, kernel_size=1, activation="relu", bias=True):
        super().__init__()
        if activation == "relu":
            act = nn.ReLU(inplace=True)
        elif activation == "leakyrelu":
            act = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        else:
            raise ValueError(f"Unsupported activation: {activation}")
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias),
            nn.BatchNorm2d(out_channels),
            act
        )

    def forward(self, x):
        return self.conv(x)


class FCBlock(nn.Module):
    """Fully-connected feature block.

    Input:
        [B, Cin]

    Output:
        [B, Cout]
    """
    def __init__(self, in_channels, out_channels, bn=False,
                 activation="relu", bias=True, l2_normalize=True):
        super().__init__()
        self.l2_normalize = l2_normalize
        if activation == "relu":
            act = nn.ReLU(inplace=True)
        elif activation == "leakyrelu":
            act = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        else:
            raise ValueError(f"Unsupported activation: {activation}")
        layers = [nn.Linear(in_channels, out_channels, bias=bias)]
        if bn:
            layers.append(nn.LayerNorm(out_channels))
        layers.append(act)
        self.fc = nn.Sequential(*layers)

    def forward(self, x):
        if self.l2_normalize:
            x = l2_norm(x, axis=1)
        return self.fc(x)


# Backward-compatible aliases.
conv_2d = Conv2DBlock
fc_layer = FCBlock