import torch

def setup_device(args, io=None):
    """Configure the computation device and CUDA settings."""
    args.cuda = args.gpus[0] >= 0 and torch.cuda.is_available()
    device = torch.device(f"cuda:{args.gpus[0]}" if args.cuda else "cpu")
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if args.cuda:
        torch.cuda.manual_seed_all(args.seed)
        if io is not None:
            io.cprint(f"Using GPUs {args.gpus}, {torch.cuda.device_count()} devices available")
    elif io is not None:
        io.cprint("Using CPU")
    return device