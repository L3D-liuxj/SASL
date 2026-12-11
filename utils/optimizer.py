
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR,OneCycleLR

def get_param_groups(model,base_lr,block_lr):
    """Create parameter groups with a smaller learning rate for backbone blocks."""
    default_params=[]
    block_params=[]

    for name,param in model.named_parameters():
        if not param.requires_grad:
            continue

        if "block" in name:
            block_params.append(param)
        else:
            default_params.append(param)

    return [
        {"params":default_params,"lr":base_lr},
        {"params":block_params,"lr":block_lr},
    ]


def build_optimizer(model,args,steps_per_epoch):
    if args.model in [
        
        "dgcnn_ssl", "dgcnn_sup",
        
    ]:
        if args.optimizer=="SGD":
            optimizer=optim.SGD(model.parameters(),lr=args.lr,momentum=args.momentum,weight_decay=args.wd)
            scheduler=CosineAnnealingLR(optimizer,args.epochs)
        elif args.optimizer=="Adam":
            optimizer=optim.Adam(model.parameters(),lr=args.lr,weight_decay=args.wd)
            scheduler=CosineAnnealingLR(optimizer,T_max=args.epochs,eta_min=1e-6)
        elif args.optimizer=="AdamW":
            optimizer=optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.wd)
            scheduler=CosineAnnealingLR(optimizer,args.epochs)
        else:
            raise ValueError(f"Unsupported optimizer: {args.optimizer}")
    else:
        raise ValueError(f"Unsupported model: {args.model}")
    return optimizer,scheduler