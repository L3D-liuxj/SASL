import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from configs.default import parse_args
from datasets.dataset import ForestPlotDataset
from datasets.factory import get_label_stats
from datasets.common.collate import collate_pointcloud
from models.factory import build_model
from trainers.trainer import Trainer
from utils.device import setup_device
from utils.logging import IOStream


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_loader(args, domain, partition):
    dataset = ForestPlotDataset(args, domain, partition)
    training = partition == "train"
    loader = DataLoader(dataset, batch_size=args.batch_size if training else args.test_batch_size,
                        shuffle=training, drop_last=training, num_workers=args.num_workers,
                        collate_fn=collate_pointcloud)
    if not len(loader):
        raise ValueError(f"No batches in {domain}/{partition}; check data and batch size.")
    return loader


def run_experiment(args):
    set_seed(args.seed)
    device = setup_device(args)
    args.label_mean, args.label_std = get_label_stats(args)
    io = IOStream(args)
    io.save_config()
    io.cprint(vars(args))
    src = build_loader(args, "synthetic", "train")
    trgt = build_loader(args, "unlabeled_real", "train") if args.train_mode == "ssl" else None
    src_val = build_loader(args, "synthetic", "val") if args.validation in ("synthetic", "both") else None
    trgt_val = build_loader(args, "labeled_real", "val") if args.validation in ("real", "both") else None
    model = build_model(args).to(device)
    if args.cuda and len(args.gpus) > 1:
        model = nn.DataParallel(model, device_ids=args.gpus)
    trainer = Trainer(args, model, src, trgt, src_val, trgt_val, io, device)
    trainer.train()
    io.cprint("Training completed.")
    io.close()


if __name__ == "__main__":
    run_experiment(parse_args())
