import numpy as np
import sklearn.metrics as metrics
import torch
from datasets.common.label_trans import inverse_transform_label


class Evaluator:
    """Evaluate AGB regression performance."""

    def __init__(self, args, io,device, criterion_reg):
        self.args = args
        self.io = io
        self.device = device
        self.criterion_reg = criterion_reg

    def agb_evaluate(self, loader, model, set_type="Target", partition="Val", epoch=0,print_metric=True):
        """Evaluate one dataset split and return predictions and regression metrics."""
        count = 0
        total_loss = 0.0
        test_pred, test_true, plot_name_all = [], [], []
        model.eval()
        with torch.no_grad():
            for batch in loader:
                batch = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}
                label = batch["label"].reshape(-1)
                label_raw = batch["label_raw"].reshape(-1)
                plot_names = batch["plot_name"]
                batch_size = label.shape[0]
                if set_type == "Source":
                    batch["condition"] = "Synthetic"
                else:
                    batch["condition"] = "Real"
                outputs = model(batch)
                reg_loss = self.criterion_reg(outputs["agb_reg"], label.unsqueeze(1))
                loss = self.args.Reg_weight * reg_loss.mean()
                total_loss += loss.item() * batch_size
                pred_agb = inverse_transform_label(
                    outputs["agb_reg"].squeeze(1),
                    self.args.label_trans,
                    self.args.label_mean,
                    self.args.label_std,
                )
                test_true.append(label_raw.cpu().numpy())
                test_pred.append(pred_agb.cpu().numpy())
                plot_name_all.extend(plot_names)
                count += batch_size
        test_true = np.concatenate(test_true)
        test_pred = np.concatenate(test_pred)
        avg_loss = total_loss / count
        mae = metrics.mean_absolute_error(test_true, test_pred)
        rmse = np.sqrt(metrics.mean_squared_error(test_true, test_pred))
        r2 = metrics.r2_score(test_true, test_pred)
        rrmse = rmse / np.mean(test_true) * 100
        mape = np.mean(np.abs(test_true - test_pred) / (test_true + 1e-6)) * 100
        test_metrics = {
            "R2": r2,
            "RMSE": rmse,
            "MAE": mae,
            "MAPE(%)": mape,
            "rRMSE(%)": rrmse,
        }
        if print_metric:
            self.io.print_agb_progress(
                set_type,
                partition,
                epoch,
                {"agb_reg": avg_loss},
                test_true,
                test_pred,
                test_metrics,
            )
        return r2, avg_loss, test_metrics, plot_name_all, test_true, test_pred