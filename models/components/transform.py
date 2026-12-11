
import torch
import torch.nn as nn
from models.components.convolution import Conv2DBlock,  FCBlock


# class TransformNet(nn.Module):
#     """Learn a point-wise feature transformation matrix.
#
#     Input:
#         [B, Cin, N, K]
#
#     Output:
#         [B, Kout, Kout]
#
#     The network follows the transformation module used in DGCNN/PointNet-style
#     architectures and initializes the final transformation around identity.
#     """
#
#     def __init__(self, args, in_channels, out_dim=3):
#         super().__init__()
#         self.args = args
#         self.out_dim = out_dim
#
#         activation = "leakyrelu" if args.model == "dgcnn" else "relu"
#         bias = False if args.model == "dgcnn" else True
#
#         self.conv1 = Conv2DBlock(
#             in_channels, 64, kernel_size=1,
#             num_points=args.num_points,
#             activation=activation, bias=bias
#         )
#         self.conv2 = Conv2DBlock(
#             64, 128, kernel_size=1,
#             num_points=args.num_points,
#             activation=activation, bias=bias
#         )
#         self.conv3 = Conv2DBlock(
#             128, 1024, kernel_size=1,
#             num_points=args.num_points,
#             activation=activation, bias=bias
#         )
#
#         self.fc1 = FCBlock(
#             1024, 512, activation=activation,
#             bias=bias, bn=True
#         )
#         self.fc2 = FCBlock(
#             512, 256, activation=activation,
#             bias=bias, bn=True
#         )
#         self.fc3 = nn.Linear(256, out_dim * out_dim)
#
#     def forward(self, x):
#         # [B, Cin, N, K] -> [B, 64, N, K]
#         x = self.conv1(x)
#         # [B, 64, N, K] -> [B, 128, N, K]
#         x = self.conv2(x)
#
#         if self.args.model == "dgcnn":
#             x = x.max(dim=-1, keepdim=False)[0]
#             x = x.unsqueeze(dim=3)  # [B, 128, N, 1]
#
#         # [B, 128, N, 1/K] -> [B, 1024, N, 1/K]
#         x = self.conv3(x)
#
#         # Global max pooling: [B, 1024, N, 1] -> [B, 1024]
#         x = torch.max(x, dim=2, keepdim=False)[0]
#         x = x.view(x.size(0), -1)
#
#         # [B, 1024] -> [B, 512] -> [B, 256]
#         x = self.fc1(x)
#         x = self.fc2(x)
#
#         # [B, 256] -> [B, out_dim * out_dim]
#         x = self.fc3(x)
#
#         identity = torch.eye(
#             self.out_dim,
#             device=x.device,
#             dtype=x.dtype
#         ).view(1, self.out_dim * self.out_dim)
#
#         x = x + identity
#         x = x.view(x.size(0), self.out_dim, self.out_dim)
#
#         return x

class TransformNet(nn.Module):
    """ Input (XYZ) Transform Net, input is BxNx3 gray image
        Return: Transformation matrix of size 3xK """

    def __init__(self, args, in_ch, out=3, k_Neighbor=1):
        super().__init__()
        self.K = out
        self.args = args
        self.k_Neighbor = k_Neighbor


        activation = 'leakyrelu' if args.model == 'dgcnn' else 'relu'

        bias = False if args.model == 'dgcnn' else True

        self.conv2d1 = Conv2DBlock(in_ch, 64, kernel_size=1, num_points=self.args.num_points, activation=activation, bias=bias,k_Neighbor=self.k_Neighbor)
        self.conv2d2 = Conv2DBlock(64, 128, kernel_size=1, num_points=self.args.num_points, activation=activation, bias=bias,k_Neighbor=self.k_Neighbor)
        self.conv2d3 = Conv2DBlock(128, 1024, kernel_size=1, num_points=self.args.num_points, activation=activation, bias=bias,k_Neighbor=self.k_Neighbor)
        self.fc1 = FCBlock(1024, 512, activation=activation, bias=bias, bn=True)
        self.fc2 = FCBlock(512, 256, activation=activation, bn=True)
        self.fc3 = nn.Linear(256, out * out)

    def forward(self, x):
        device = torch.device("cuda:" + str(x.get_device()) if self.args.cuda else "cpu")

        x = self.conv2d1(x)
        x = self.conv2d2(x)
        if self.args.model == "dgcnn":
            x = x.max(dim=-1, keepdim=False)[0]
            x = torch.unsqueeze(x, dim=3)
        x = self.conv2d3(x)
        x, _ = torch.max(x, dim=2, keepdim=False)
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)

        iden = torch.eye(self.K).view(1, self.K * self.K).repeat(x.size(0), 1)
        iden = iden.to(device)
        x = x + iden
        x = x.view(x.size(0), self.K, self.K)
        return x

# Backward-compatible alias.
transform_net = TransformNet