from .dgcnn import DGCNNInputAdapter

def build_input_adapter(args):
    # Register input adapters for other point-cloud backbones here.
    return DGCNNInputAdapter()
