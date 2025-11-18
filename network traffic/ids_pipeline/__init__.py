"""PyTorch-based IDS training pipeline."""

from .config import Config, load_config
from .train import train_main

__all__ = ["Config", "load_config", "train_main"]
