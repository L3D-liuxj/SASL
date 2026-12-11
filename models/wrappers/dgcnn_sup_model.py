
import torch
import torch.nn as nn
from models.backbones.dgcnn import DGCNNBackbone
from models.heads.regression import AGBRegressor
from datasets.adapters import build_input_adapter

class DGCNNModel(nn.Module):
    def __init__(self, args, input_channels=3):
        super().__init__()
        self.args = args
        self.feature_dim = 1024
        self.backbone = DGCNNBackbone(args, input_channels=input_channels)
        self.input_adapter = build_input_adapter(args)

        self.agb_head = AGBRegressor(args, self.feature_dim, 1)

    def forward(self, x):
        x = self.input_adapter(x)
        # batch_size, _, num_points = x.shape
        global_feat, local_feat = self.backbone(x)
        outputs = {}
        outputs["agb_reg"] = self.agb_head(global_feat)
        return outputs