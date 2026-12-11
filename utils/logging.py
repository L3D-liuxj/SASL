
import datetime
import os

import numpy as np
import torch
import yaml

class IOStream:
    """Handle experiment logging and model checkpoint I/O."""

    def __init__(self,args, log_name="train.log"):
        self.args=args
        self.path=os.path.join(args.out_path,args.exp_name)
        os.makedirs(self.path,exist_ok=True)

        self.log_path = os.path.join(self.path, log_name)
        self.f=open(self.log_path,"a",encoding="utf-8")

    def cprint(self,text):
        """Print a message to screen and append it to the log file."""
        timestamp=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if isinstance(text,dict):
            lines=[""]
            for key,value in text.items():
                if isinstance(value,(np.floating,np.integer)):
                    value=float(value)
                if isinstance(value,(float,int)):
                    lines.append(f"  {key:12s}: {value:.6f}")
                else:
                    lines.append(f"  {key:12s}: {value}")
            text="\n".join(lines)

        message=f"{timestamp}: {text}"
        print(message)
        self.f.write(message+"\n")
        self.f.flush()

    def close(self):
        """Close the log file."""
        if not self.f.closed:
            self.f.close()

    def save_model(self, model):
        path = os.path.join(self.path, "model_final.pth")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.model_state(model), path)
        self.cprint(f"Model saved to: {path}")

    @staticmethod
    def model_state(model):
        return (model.module if isinstance(model, torch.nn.DataParallel) else model).state_dict()

    def save_checkpoint(self, model, optimizer, scheduler, epoch):
        checkpoint_dir = os.path.join(self.path, "checkpoints")
        os.makedirs(checkpoint_dir, exist_ok=True)

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model_state(model),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict()
        }

        torch.save(checkpoint, os.path.join(checkpoint_dir, f"epoch_{epoch + 1:03d}.pt"))
        torch.save(checkpoint, os.path.join(checkpoint_dir, "latest.pt"))

    def load_checkpoint(self, model, optimizer, scheduler):
        path = os.path.join(self.path, "checkpoints", "latest.pt")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        target = model.module if isinstance(model, torch.nn.DataParallel) else model
        target.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        return checkpoint["epoch"] + 1

    def print_agb_progress(self,domain_set,partition,epoch,print_losses,true,pred,metrics_dict,):
        """Print AGB regression metrics and training losses."""
        outstr=f"{partition} - {domain_set} {epoch}"

        r2=metrics_dict["R2"]
        rmse=metrics_dict["RMSE"]
        mae=metrics_dict["MAE"]
        mape=metrics_dict["MAPE(%)"]
        rrmse=metrics_dict["rRMSE(%)"]

        outstr+=(
            f", R2: {r2:.4f}, "
            f"RMSE: {rmse:.4f}, "
            f"MAE: {mae:.4f}, "
            f"MAPE: {mape:.2f}%, "
            f"rRMSE: {rrmse:.2f}%"
        )

        for loss_name,loss_value in print_losses.items():
            outstr+=f", {loss_name} loss: {loss_value:.4f}"

        self.cprint(outstr)
        return r2

    def print_loss_progress(self, domain_set, partition, epoch, print_losses, lr):
        """Print training losses and optional accuracies."""
        outstr = f"{partition} - {domain_set} {epoch}"

        for loss_name, loss_value in print_losses.items():
            if loss_name.endswith("_acc"):
                continue

            outstr += f", {loss_name} loss: {loss_value:.4f}"

            acc_name = f"{loss_name}_acc"
            if acc_name in print_losses:
                outstr += f"({print_losses[acc_name]:.3f})"

        outstr += f", lr: {lr:.8f}"
        self.cprint(outstr)

    def save_config(self):
        """Save experiment configuration to YAML."""

        def to_serializable(value):
            if isinstance(value, dict):
                return {k: to_serializable(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [to_serializable(v) for v in value]
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, np.generic):
                return value.item()
            if isinstance(value, torch.Tensor):
                return value.detach().cpu().tolist()
            return value

        config = to_serializable(vars(self.args))
        config_path = os.path.join(self.path, "config.yaml")
        with open(config_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)