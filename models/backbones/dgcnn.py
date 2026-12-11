
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.components.graph import get_graph_feature
from models.components.convolution import Conv2DBlock
from models.components.transform import TransformNet


class DGCNNBackbone(nn.Module):
    """Dynamic Graph CNN backbone for point-cloud feature extraction.

    Reference:
        Wang et al., Dynamic Graph CNN for Learning on Point Clouds,
        ACM Transactions on Graphics (TOG), 2019.
        https://github.com/WangYueFt/dgcnn

    Input:
        x: [B, C, N]

    Output:
        global_feat: [B, 1024]
        local_feat: [B, 512, N]
    """

    def __init__(self, args, input_channels=3):
        super().__init__()
        self.args = args
        self.k = getattr(args, "k", 20)
        self.input_channels = input_channels
        self.feature_dim = 1024
        self.point_feat_dim = 512

        self.input_transform_net = TransformNet(args, 6, 3, k_Neighbor=self.k)
        self.conv1 = Conv2DBlock(input_channels * 2, 64, kernel_size=1, num_points=args.num_points, activation="leakyrelu", bias=False, k_Neighbor=self.k)
        self.conv2 = Conv2DBlock(64 * 2, 64, kernel_size=1, num_points=args.num_points, activation="leakyrelu", bias=False, k_Neighbor=self.k)
        self.conv3 = Conv2DBlock(64 * 2, 128, kernel_size=1, num_points=args.num_points, activation="leakyrelu", bias=False, k_Neighbor=self.k)
        self.conv4 = Conv2DBlock(128 * 2, 256, kernel_size=1, num_points=args.num_points, activation="leakyrelu", bias=False, k_Neighbor=self.k)

        self.conv5 = nn.Conv1d(512, 512, kernel_size=1, bias=False)
        self.bn5 = nn.BatchNorm1d(512)
        self.act5 = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        # Input: [B,C,N]
        batch_size = x.size(0)

        x = self.conv1(get_graph_feature(x, self.args, k=self.k))
        x1 = x.max(dim=-1)[0]  # [B,64,N]

        x = self.conv2(get_graph_feature(x1, self.args, k=self.k))
        x2 = x.max(dim=-1)[0]  # [B,64,N]

        x = self.conv3(get_graph_feature(x2, self.args, k=self.k))
        x3 = x.max(dim=-1)[0]  # [B,128,N]

        x = self.conv4(get_graph_feature(x3, self.args, k=self.k))
        x4 = x.max(dim=-1)[0]  # [B,256,N]

        x_cat = torch.cat((x1, x2, x3, x4), dim=1)
        # [B,512,N]
        x = self.act5(self.bn5(self.conv5(x_cat)))
        # [B,512,N]

        max_feat = F.adaptive_max_pool1d(x, 1).view(batch_size, -1)
        # [B,512]

        avg_feat = F.adaptive_avg_pool1d(x, 1).view(batch_size, -1)
        # [B,512]

        global_feat = torch.cat((max_feat, avg_feat), dim=1)
        # [B,1024]

        return global_feat, x