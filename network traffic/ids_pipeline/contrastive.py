"""
Self-supervised pre-training with contrastive learning for IDS.

This module implements:
1. Contrastive learning using SimCLR approach
2. Feature augmentation for network traffic data
3. Pre-training pipeline to learn representations from unlabeled data
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .config import Config
from .utils import get_device, set_random_seed


class NetworkFlowAugmenter:
    """
    Data augmentation for network flow features.
    
    Implements various augmentations specific to network traffic:
    - Feature masking (simulating missing fields)
    - Feature jittering (small perturbations to continuous values)
    - Feature swapping (swapping values between similar features)
    """
    
    def __init__(
        self,
        mask_prob: float = 0.1,
        jitter_scale: float = 0.01,
        swap_prob: float = 0.05,
        feature_groups: Optional[List[List[int]]] = None,
    ):
        """
        Initialize the augmenter.
        
        Args:
            mask_prob: Probability of masking each feature
            jitter_scale: Scale of normal noise to add (relative to feature std)
            swap_prob: Probability of swapping within feature groups
            feature_groups: List of lists containing indices of related features
                           that can be reasonably swapped
        """
        self.mask_prob = mask_prob
        self.jitter_scale = jitter_scale
        self.swap_prob = swap_prob
        self.feature_groups = feature_groups or []
        
    def augment(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply augmentation to a batch of features.
        
        Args:
            x: Input tensor of shape [batch_size, feature_dim]
            
        Returns:
            Augmented tensor of the same shape
        """
        x_aug = x.clone()
        batch_size, feature_dim = x.shape
        
        # 1. Feature masking
        if self.mask_prob > 0:
            mask = torch.rand_like(x) < self.mask_prob
            x_aug[mask] = 0.0
        
        # 2. Feature jittering
        if self.jitter_scale > 0:
            # Calculate std per feature across the batch
            std_per_feature = torch.std(x, dim=0, keepdim=True).clamp(min=1e-6)
            noise = torch.randn_like(x) * std_per_feature * self.jitter_scale
            x_aug = x_aug + noise
        
        # 3. Feature swapping within groups
        if self.swap_prob > 0 and self.feature_groups:
            for group in self.feature_groups:
                if len(group) < 2:
                    continue
                    
                # Decide which samples will have features swapped
                swap_mask = torch.rand(batch_size) < self.swap_prob
                
                if not swap_mask.any():
                    continue
                    
                # For each sample that needs swapping
                for sample_idx in swap_mask.nonzero(as_tuple=True)[0]:
                    # Randomly select two features to swap
                    feat_idx1, feat_idx2 = np.random.choice(group, size=2, replace=False)
                    # Swap them
                    x_aug[sample_idx, feat_idx1], x_aug[sample_idx, feat_idx2] = (
                        x_aug[sample_idx, feat_idx2].item(),
                        x_aug[sample_idx, feat_idx1].item(),
                    )
        
        return x_aug


class SimCLRLoss(nn.Module):
    """
    SimCLR contrastive loss function.
    
    Implementation of the NT-Xent (normalized temperature-scaled cross entropy) loss
    used in SimCLR: https://arxiv.org/abs/2002.05709
    """
    
    def __init__(self, temperature: float = 0.5, batch_size: int = 0):
        """
        Initialize the loss function.
        
        Args:
            temperature: Temperature parameter (controls sharpness of distribution)
            batch_size: Used for handling the case where batch_size is reduced on last batch
        """
        super().__init__()
        self.temperature = temperature
        self.batch_size = batch_size
        self.criterion = nn.CrossEntropyLoss(reduction="sum")
        
    def forward(self, z_i: torch.Tensor, z_j: torch.Tensor) -> torch.Tensor:
        """
        Compute the contrastive loss between two augmented views.
        
        Args:
            z_i: Embeddings from first augmented view [batch_size, embed_dim]
            z_j: Embeddings from second augmented view [batch_size, embed_dim]
            
        Returns:
            Contrastive loss value
        """
        batch_size = z_i.shape[0]
        if self.batch_size > 0 and self.batch_size != batch_size:
            # Handle last batch which might be smaller
            self.batch_size = batch_size
            
        # Normalize the embeddings
        z_i = F.normalize(z_i, dim=1)
        z_j = F.normalize(z_j, dim=1)
        
        # Concatenate the two views
        representations = torch.cat([z_i, z_j], dim=0)
        
        # Compute similarity matrix
        similarity_matrix = torch.matmul(representations, representations.T) / self.temperature
        
        # Remove diagonal (self-similarity) and convert to exp
        sim_i_j = torch.diag(similarity_matrix, batch_size)
        sim_j_i = torch.diag(similarity_matrix, -batch_size)
        
        # Create positive pairs
        positives = torch.cat([sim_i_j, sim_j_i], dim=0)
        
        # Create mask for negative samples (everything except the diagonal)
        mask = ~torch.eye(batch_size * 2, device=similarity_matrix.device, dtype=torch.bool)
        
        # Remove self-similarity and reshape
        negatives = similarity_matrix[mask].reshape(batch_size * 2, -1)
        
        # Create targets (positive pair indices)
        targets = torch.zeros(batch_size * 2, device=similarity_matrix.device, dtype=torch.long)
        
        # Compute the NT-Xent loss
        logits = torch.cat([positives.unsqueeze(1), negatives], dim=1)
        loss = self.criterion(logits, targets)
        
        # Normalize by the number of positive pairs
        loss = loss / (2 * batch_size)
        
        return loss


class ContrastivePretrainer:
    """
    Contrastive pre-training pipeline for IDS models.
    
    This class handles self-supervised pre-training of the feature extractors
    using contrastive learning on unlabeled data.
    """
    
    def __init__(
        self,
        config: Config,
        feature_extractor: nn.Module,
        feature_dim: int,
        projection_dim: int = 128,
        device: Optional[torch.device] = None,
    ):
        """
        Initialize the pre-trainer.
        
        Args:
            config: Configuration object
            feature_extractor: Feature extraction part of the model to pre-train
            feature_dim: Dimension of the features extracted by feature_extractor
            projection_dim: Dimension of the projection head for contrastive learning
            device: Device to train on
        """
        self.config = config
        self.feature_extractor = feature_extractor
        self.device = device or get_device(config.training.device)
        
        # Move feature extractor to device
        self.feature_extractor.to(self.device)
        
        # Create projection head (used only during pre-training)
        self.projection_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, projection_dim)
        ).to(self.device)
        
        # Set up augmenter
        self.augmenter = NetworkFlowAugmenter(
            mask_prob=config.pretraining.mask_prob,
            jitter_scale=config.pretraining.jitter_scale,
            swap_prob=config.pretraining.swap_prob
        )
        
        # Set up loss function
        self.criterion = SimCLRLoss(
            temperature=config.pretraining.temperature,
            batch_size=config.training.batch_size
        )
        
    def pretrain(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        save_path: Optional[str] = None,
    ) -> nn.Module:
        """
        Pre-train the feature extractor.
        
        Args:
            train_loader: DataLoader for unlabeled training data
            val_loader: Optional DataLoader for validation data
            save_path: Path to save the pre-trained model
            
        Returns:
            Pre-trained feature extractor
        """
        # Set up optimizer
        optimizer = optim.AdamW(
            list(self.feature_extractor.parameters()) + list(self.projection_head.parameters()),
            lr=self.config.pretraining.lr,
            weight_decay=self.config.pretraining.weight_decay,
        )
        
        # Set up learning rate scheduler
        if self.config.pretraining.use_lr_scheduler:
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=self.config.pretraining.epochs,
                eta_min=self.config.pretraining.min_lr,
            )
        else:
            scheduler = None
        
        # Set up gradient scaler for mixed precision
        scaler = GradScaler(enabled=self.config.training.mixed_precision)
        
        # Training loop
        best_val_loss = float("inf")
        patience_counter = 0
        
        for epoch in range(1, self.config.pretraining.epochs + 1):
            # Training
            self.feature_extractor.train()
            self.projection_head.train()
            train_loss = 0.0
            num_batches = 0
            
            pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{self.config.pretraining.epochs} [Pretrain]")
            for batch in pbar:
                # Get features (ignore labels if present)
                if isinstance(batch, dict):
                    x = batch["features"].to(self.device)
                else:
                    x = batch[0].to(self.device)
                
                # Create two augmented views
                x_i = self.augmenter.augment(x)
                x_j = self.augmenter.augment(x)
                
                optimizer.zero_grad()
                
                with autocast(enabled=self.config.training.mixed_precision):
                    # Extract features
                    h_i = self.feature_extractor(x_i)
                    h_j = self.feature_extractor(x_j)
                    
                    # Project to contrastive space
                    z_i = self.projection_head(h_i)
                    z_j = self.projection_head(h_j)
                    
                    # Compute contrastive loss
                    loss = self.criterion(z_i, z_j)
                
                # Backward pass with gradient scaling
                scaler.scale(loss).backward()
                
                # Gradient clipping
                if self.config.training.grad_clip_norm is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        list(self.feature_extractor.parameters()) + list(self.projection_head.parameters()),
                        self.config.training.grad_clip_norm
                    )
                
                # Update weights
                scaler.step(optimizer)
                scaler.update()
                
                train_loss += loss.item()
                num_batches += 1
                pbar.set_postfix({"train_loss": train_loss / num_batches})
            
            train_loss /= num_batches
            
            # Validation
            val_loss = None
            if val_loader is not None:
                val_loss = self._validate(val_loader)
                print(f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")
                
                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    
                    # Save best model
                    if save_path:
                        os.makedirs(os.path.dirname(save_path), exist_ok=True)
                        torch.save(
                            {
                                "feature_extractor": self.feature_extractor.state_dict(),
                                "projection_head": self.projection_head.state_dict(),
                                "epoch": epoch,
                                "val_loss": val_loss,
                            },
                            save_path
                        )
                else:
                    patience_counter += 1
                    if patience_counter >= self.config.pretraining.patience:
                        print(f"Early stopping at epoch {epoch}")
                        break
            else:
                print(f"Epoch {epoch}: train_loss={train_loss:.4f}")
                
                # Save latest model
                if save_path and epoch % self.config.pretraining.save_every == 0:
                    os.makedirs(os.path.dirname(save_path), exist_ok=True)
                    torch.save(
                        {
                            "feature_extractor": self.feature_extractor.state_dict(),
                            "projection_head": self.projection_head.state_dict(),
                            "epoch": epoch,
                        },
                        save_path.replace(".pt", f"_epoch{epoch}.pt")
                    )
            
            # Update learning rate
            if scheduler:
                scheduler.step()
        
        # Load best model if available
        if save_path and os.path.exists(save_path):
            checkpoint = torch.load(save_path)
            self.feature_extractor.load_state_dict(checkpoint["feature_extractor"])
        
        return self.feature_extractor
        
    @torch.no_grad()
    def _validate(self, val_loader: DataLoader) -> float:
        """
        Validate the model.
        
        Args:
            val_loader: DataLoader for validation data
            
        Returns:
            Validation loss
        """
        self.feature_extractor.eval()
        self.projection_head.eval()
        
        val_loss = 0.0
        num_batches = 0
        
        for batch in val_loader:
            # Get features (ignore labels if present)
            if isinstance(batch, dict):
                x = batch["features"].to(self.device)
            else:
                x = batch[0].to(self.device)
            
            # Create two augmented views
            x_i = self.augmenter.augment(x)
            x_j = self.augmenter.augment(x)
            
            # Extract features
            h_i = self.feature_extractor(x_i)
            h_j = self.feature_extractor(x_j)
            
            # Project to contrastive space
            z_i = self.projection_head(h_i)
            z_j = self.projection_head(h_j)
            
            # Compute contrastive loss
            loss = self.criterion(z_i, z_j)
            
            val_loss += loss.item()
            num_batches += 1
        
        return val_loss / num_batches


def extract_tabular_backbone(model: nn.Module) -> nn.Module:
    """
    Extract the tabular backbone from a model for pre-training.
    
    Args:
        model: The full IDS model
        
    Returns:
        The tabular feature extractor part of the model
    """
    # Check if it's our advanced model
    if hasattr(model, "tabular_branch") and model.tabular_branch is not None:
        return model.tabular_branch
    
    # Fall back for the original model
    try:
        from .models import TabularBackbone
        from .advanced_models import TabNetBackbone
        
        if isinstance(model.tabular_branch, TabNetBackbone):
            return model.tabular_branch.encoder
        elif isinstance(model.tabular_branch, TabularBackbone):
            return model.tabular_branch.net
    except (ImportError, AttributeError):
        pass
    
    # Return the full model if we can't extract a specific backbone
    return model
