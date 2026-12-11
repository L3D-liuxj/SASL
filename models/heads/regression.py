
import torch.nn as nn
from models.components.convolution import FCBlock


class AGBRegressor(nn.Module):
    """AGB regression head.

    Input:
        [B, Cin]

    Output:
        [B, 1]
    """

    def __init__(self, args, input_dim, output_dim=1):
        super().__init__()

        if args.model == "dgcnn":
            activation = "leakyrelu"
            bias = True
        else:
            activation = "relu"
            bias = False

        self.mlp1 = FCBlock(input_dim, 512, bias=bias,activation=activation, bn=True, l2_normalize=False)
        self.dropout1 = nn.Dropout(p=args.dropout)
        self.mlp2 = FCBlock(512, 256,bias=True,activation=activation,bn=True,l2_normalize=False)
        self.dropout2 = nn.Dropout(p=args.dropout)
        self.output = nn.Linear(256, output_dim)

    def forward(self, x):
        # [B, Cin] -> [B, 512]
        x = self.dropout1(self.mlp1(x))
        # [B, 512] -> [B, 256]
        x = self.dropout2(self.mlp2(x))
        # [B, 256] -> [B, 1]
        return self.output(x)


# Backward-compatible alias.
agb_regressor = AGBRegressor