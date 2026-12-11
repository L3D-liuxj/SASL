import argparse
from pathlib import Path
from types import SimpleNamespace
import torch
import yaml
from datetime import datetime
import pandas as pd
from torch.utils.data import DataLoader
from datasets.dataset import ForestPlotDataset
from datasets.common.collate import collate_pointcloud
from models.factory import build_model
from trainers.evaluator import Evaluator
from utils.device import setup_device
from utils.logging import IOStream
from utils.visualization import save_predictions

def parse_sample_seeds(value):
    """Parse a single seed, a seed list, or an inclusive seed range."""
    value = str(value).strip().strip("[]")
    try:
        if "-" in value:
            start, end = map(int, value.split("-"))
            seeds = list(range(start, end + 1))
        else:
            seeds = [int(seed.strip()) for seed in value.split(",")]
        if not seeds or any(seed < 0 or seed > 2**32 - 1 for seed in seeds):
            raise ValueError
        return list(dict.fromkeys(seeds))
    except ValueError:
        raise argparse.ArgumentTypeError(
            "Expected a seed, a seed list [42,45], or a seed range [0-100]."
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataroot", default=None)
    parser.add_argument("--gpus", nargs="+", type=int, default=[0])
    parser.add_argument("--domain", choices=["synthetic", "real"], default="real")
    parser.add_argument("--sample-seed", type=parse_sample_seeds, default=[42])
    cli = parser.parse_args()
    args = SimpleNamespace(**yaml.safe_load(Path(cli.config).read_text()))
    args.gpus = cli.gpus
    if cli.dataroot: args.dataroot = cli.dataroot
    device = setup_device(args)
    args.out_path = str(Path(cli.config).resolve().parent.parent)
    args.exp_name = Path(cli.config).resolve().parent.name
    output = Path(args.out_path) / args.exp_name / "test" / cli.domain / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=True)
    io = IOStream(args, str(output.resolve() / "test.log"))
    model = build_model(args).to(device)
    state = torch.load(cli.checkpoint, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state.get("model_state_dict", state))
    model.load_state_dict({k.removeprefix("module."): v for k,v in state.items()}, strict=True)
    evaluator = Evaluator(args, io, device, torch.nn.MSELoss())
    results = []
    io.cprint(f"Sampling seeds: {cli.sample_seed}")
    for sample_seed in cli.sample_seed:
        seed_output = output / f"seed_{sample_seed}"
        seed_output.mkdir(parents=True, exist_ok=True)
        io.cprint(f"Test with sample seed: {sample_seed}")
        dataset = ForestPlotDataset(args, "labeled_real" if cli.domain == "real" else cli.domain,
                                    "test", sample_seed=sample_seed)
        loader = DataLoader(dataset, batch_size=args.test_batch_size, num_workers=args.num_workers,
                            collate_fn=collate_pointcloud)
        _, _, metrics, names, truth, pred = evaluator.agb_evaluate(
            loader, model, "Source" if cli.domain == "synthetic" else "Target", "Test")
        save_predictions(args, cli.domain, names, truth, pred, csv_dir=seed_output,
                         partitions=["test"] * len(names))
        pd.DataFrame([metrics]).to_csv(seed_output / "metrics.csv", index=False)
        results.append({"sample_seed": sample_seed, **metrics})
        io.cprint(metrics)
    if len(results) > 1:
        table = pd.DataFrame(results)
        table.to_csv(output / "multi_seed_metrics.csv", index=False)
        summary = table.drop(columns="sample_seed").agg(["mean", "std"])
        summary.to_csv(output / "multi_seed_summary.csv", index_label="statistic")
        io.cprint("\n" + summary.to_string())
    io.close()

if __name__ == "__main__":
    main()
