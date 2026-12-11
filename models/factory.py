
from typing import Dict, Type, Callable
import torch.nn as nn

_MODEL_REGISTRY: Dict[str, str] = {
    "dgcnn_ssl": "models.wrappers.dgcnn_ssl_model.DGCNNModel",

    "dgcnn_sup": "models.wrappers.dgcnn_sup_model.DGCNNModel",
}

def register_model(name: str) -> Callable[[Type[nn.Module]], Type[nn.Module]]:
    def decorator(cls: Type[nn.Module]) -> Type[nn.Module]:
        if not issubclass(cls, nn.Module):
            raise TypeError(f"Class {cls.__name__} must inherit from torch.nn.Module.")
        if name in _MODEL_REGISTRY:
            raise KeyError(f"Model name '{name}' is already registered.")
        _MODEL_REGISTRY[name] = cls
        return cls
    return decorator

def _load_model_class(model_path: str) -> Type[nn.Module]:
    import importlib
    module_name, class_name = model_path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, class_name)

def build_model(args) -> nn.Module:
    model_name = args.model.lower()
    if model_name not in _MODEL_REGISTRY:
        raise NotImplementedError(
            f"Model '{model_name}' is not registered. "
            f"Available models: {list(_MODEL_REGISTRY.keys())}"
        )
    model_class = _MODEL_REGISTRY[model_name]
    if isinstance(model_class, str):
        model_class = _load_model_class(model_class)
    return model_class(args)