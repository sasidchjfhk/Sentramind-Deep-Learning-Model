#!/usr/bin/env python
"""
Script for self-supervised pre-training of the IDS model.

This script pre-trains the tabular feature extractor on unlabeled network traffic data
using contrastive learning. This helps the model learn robust representations
before fine-tuning on labeled attack data.
"""

import argparse
import os
import sys

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ids_pipeline.config import load_config
from ids_pipeline.contrastive import ContrastivePretrainer
from ids_pipeline.data import TabularPreprocessor
from ids_pipeline.models import TabularBackbone
from ids_pipeline.advanced_models import TabNetBackbone, AdvancedIDSModel
from ids_pipeline.utils import get_device, set_random_seed


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Pre-train IDS model with contrastive learning")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    return parser.parse_args()


def load_unlabeled_data(config):
    """
    Load unlabeled data for pre-training.
    
    Args:
        config: Configuration object
    
    Returns:
        DataLoader for unlabeled data
    """
    # Use the path from pretraining config if provided, otherwise use the main data path
    data_path = config.pretraining.unlabeled_data_path or config.data.train_csv
    
    # Load data and preprocess it
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} samples from {data_path}")
    
    # Create a preprocessor
    preprocessor = TabularPreprocessor(config.data)
    
    # Select features and preprocess
    features = preprocessor.fit_transform(df)
    print(f"Extracted {features.shape[1]} features")
    
    # Convert to tensor
    feature_tensor = torch.from_numpy(features).float()
    
    # Create a dataset and dataloader
    dataset = TensorDataset(feature_tensor)
    
    # Use the batch size from pretraining config
    batch_size = config.pretraining.batch_size
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        pin_memory=True,
    )


def create_feature_extractor(input_dim, config):
    """
    Create a feature extractor model based on configuration.
    
    Args:
        input_dim: Dimension of input features
        config: Configuration object
        
    Returns:
        Feature extractor model
    """
    # Check if TabNet is enabled
    if config.model.tabnet.enabled:
        print("Creating TabNet feature extractor")
        model = TabNetBackbone(input_dim, config.model)
        return model
    else:
        print("Creating standard tabular backbone")
        model = TabularBackbone(input_dim, config.model)
        return model


def main() -> None:
    """Main entry point for pre-training."""
    args = parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Ensure pretraining is enabled
    if not config.pretraining.enabled:
        print("Pretraining is not enabled in the config. Set pretraining.enabled to true.")
        return
        
    # Set random seed
    set_random_seed(config.training.random_seed)
    
    # Get device
    device = get_device(config.training.device)
    print(f"Using device: {device}")
    
    # Load unlabeled data
    dataloader = load_unlabeled_data(config)
    
    # Get feature dimension from the first batch
    input_dim = next(iter(dataloader))[0].shape[1]
    
    # Create feature extractor
    feature_extractor = create_feature_extractor(input_dim, config)
    
    # Set up pre-trainer
    pretrainer = ContrastivePretrainer(
        config=config,
        feature_extractor=feature_extractor,
        feature_dim=feature_extractor.out_dim if hasattr(feature_extractor, "out_dim") else input_dim,
        projection_dim=config.pretraining.projection_dim,
        device=device,
    )
    
    # Create output directory
    save_dir = os.path.join(config.logging.log_dir, f"{config.logging.experiment_name}_pretrained")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "pretrained_model.pt")
    
    # Run pre-training
    print(f"Starting pre-training for {config.pretraining.epochs} epochs")
    pretrained_extractor = pretrainer.pretrain(
        train_loader=dataloader,
        save_path=save_path,
    )
    
    print(f"Pre-training completed. Model saved to {save_path}")
    print("You can now fine-tune the model using the following in your config:")
    print("pretraining:")
    print(f"  enabled: false  # Disable pretraining during fine-tuning")
    print(f"  pretrained_path: {save_path}  # Path to the pretrained model")


if __name__ == "__main__":
    main()
