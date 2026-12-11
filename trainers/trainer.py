import csv
from pathlib import Path
import torch.nn as nn
from tqdm import tqdm
from torch.optim.lr_scheduler import OneCycleLR
from trainers.train_step import run_source_step, run_target_step
from trainers.evaluator import Evaluator
from utils.optimizer import build_optimizer

class Trainer:
    """Main training loop for source-target AGB regression."""

    def __init__(self,args,model,src_train_loader,trgt_train_loader,
                 src_val_loader,trgt_val_loader,io,device,):
        self.args = args
        self.model = model
        self.src_train_loader = src_train_loader
        self.trgt_train_loader = trgt_train_loader
        self.src_val_loader = src_val_loader
        self.trgt_val_loader = trgt_val_loader
        self.io = io
        self.device = device

        self.cls_criterion = nn.CrossEntropyLoss()

        self.reg_criterion = nn.MSELoss()


        self.evaluator = Evaluator(args=args,io=io,device=device,
            criterion_reg=self.reg_criterion)

        if args.train_mode == "sup":
            train_steps_per_epoch = len(src_train_loader)
        else:
            train_steps_per_epoch = min(len(src_train_loader), len(trgt_train_loader))
        self.optimizer, self.scheduler = build_optimizer(model,args,train_steps_per_epoch)

        self.start_epoch = 0
        if args.resume:
            self.start_epoch = self.io.load_checkpoint(model, self.optimizer, self.scheduler)

    def train(self):
        history_path = Path(self.io.path) / "train_metrics.csv"
        with history_path.open("a" if self.args.resume else "w", newline="") as f:
            writer = csv.writer(f)
            if not self.args.resume:
                writer.writerow(["epoch", "domain", "partition", "metric", "value"])

            for epoch in range(self.start_epoch, self.args.epochs):
                src, trgt = self.train_epoch(epoch + 1, None)

                for domain, losses in (("synthetic", src), ("unlabeled_real", trgt)):
                    writer.writerows(
                        (epoch + 1, domain, "train",
                         k.replace("_acc", "_cls_acc") if k.endswith("_acc") else f"{k}_loss", v)
                        for k, v in losses.items()
                    )

                for domain, loader, name in (("synthetic", self.src_val_loader, "Source"),
                                             ("labeled_real", self.trgt_val_loader, "Target")):
                    if loader is not None:
                        _, loss, metrics, *_ = self.evaluator.agb_evaluate(
                            loader, self.model, name, "Val", epoch + 1
                        )
                        writer.writerows(
                            (epoch + 1, domain, "val", k, v)
                            for k, v in {"AGB_loss": loss, **metrics}.items()
                        )

                f.flush()
                if self.args.save_every and (epoch + 1) % self.args.save_every == 0:
                    self.io.save_checkpoint(self.model, self.optimizer, self.scheduler, epoch)

        self.io.save_model(self.model)

    def train_epoch(self, epoch, lookup):
        """Train one epoch with paired source-target batches."""
        self.model.train()
        src_losses = {}
        trgt_losses = {}


        if self.args.train_mode == "sup":

            train_iter = tqdm(self.src_train_loader, desc=f"Epoch {epoch} Train", leave=True,ascii=True)
            total_steps = len(self.src_train_loader)
            trgt_stats = {}
        else:

            total_steps = min(len(self.src_train_loader), len(self.trgt_train_loader))
            train_iter = tqdm(
                zip(self.src_train_loader, self.trgt_train_loader),
                total=total_steps,
                desc=f"Epoch {epoch} Train",
                leave=True,
                ascii=True
            )

        for batch_idx, batch_data in enumerate(train_iter, 1):
            self.optimizer.zero_grad()


            alpha = 0

            if self.args.train_mode == "sup":
                src_batch = batch_data

                src_stats = run_source_step(
                    batch=src_batch,
                    model=self.model,
                    args=self.args,
                    lookup=lookup,
                    criterion=self.cls_criterion,
                    criterion_reg=self.reg_criterion,
                    device=self.device,
                    alpha=0
                )
            else:

                src_batch, trgt_batch = batch_data
                src_stats = run_source_step(
                    batch=src_batch,
                    model=self.model,
                    args=self.args,
                    lookup=lookup,
                    criterion=self.cls_criterion,
                    criterion_reg=self.reg_criterion,
                    device=self.device,
                    alpha=alpha,
                )

                trgt_stats = run_target_step(
                    batch=trgt_batch,
                    model=self.model,
                    args=self.args,
                    lookup=lookup,
                    criterion=self.cls_criterion,
                    device=self.device,
                    alpha=alpha,
                )

            self.optimizer.step()
            if isinstance(self.scheduler, OneCycleLR):
                self.scheduler.step()


            for key, value in src_stats.items():
                src_losses[key] = src_losses.get(key, 0.0) + value
            for key, value in trgt_stats.items():
                trgt_losses[key] = trgt_losses.get(key, 0.0) + value


        batch_size = self.args.batch_size
        src_losses = {key: value / (total_steps * batch_size) for key, value in src_losses.items()}
        if self.args.train_mode in ["ssl"]:
            trgt_losses = {key: value / (total_steps * batch_size) for key, value in trgt_losses.items()}

        if not isinstance(self.scheduler, OneCycleLR):
            self.scheduler.step()

        lr = self.optimizer.param_groups[0]["lr"]
        self.io.print_loss_progress("Source", "Trn", epoch, src_losses, lr)
        if self.args.train_mode in ["ssl"]:
            self.io.print_loss_progress("Target", "Trn", epoch, trgt_losses, lr)
        return src_losses, trgt_losses
