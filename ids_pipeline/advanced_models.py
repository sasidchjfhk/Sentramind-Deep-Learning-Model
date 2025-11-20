from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_tabnet.tab_network import TabNetEncoder

from .config import ModelConfig


class TabNetBackbone(nn.Module):
    """TabNet backbone for tabular features with interpretability."""
    
    def __init__(self, in_dim: int, cfg: ModelConfig) -> None:
        super().__init__()
        tabnet_config = cfg.tabnet
        
        # TabNet encoder - the core component of TabNet
        self.encoder = TabNetEncoder(
            input_dim=in_dim,
            output_dim=tabnet_config.output_dim,
            n_d=tabnet_config.n_d,
            n_a=tabnet_config.n_a,
            n_steps=tabnet_config.n_steps,
            gamma=tabnet_config.gamma,
            n_independent=tabnet_config.n_independent,
            n_shared=tabnet_config.n_shared,
            momentum=tabnet_config.momentum,
            mask_type=tabnet_config.mask_type,
        )
        
        self.out_dim = tabnet_config.n_d
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through TabNet.
        
        Args:
            x: Input tensor of shape [batch_size, feature_dim]
        
        Returns:
            tuple: (output, attention_masks)
                - output: The encoded features
                - attention_masks: Feature attention masks for interpretability
        """
        output, attention_masks = self.encoder(x)
        return output, attention_masks


class TemporalConvNet(nn.Module):
    """Temporal Convolutional Network for sequence features."""
    
    def __init__(self, input_dim: int, cfg: ModelConfig) -> None:
        super().__init__()
        tcn_cfg = cfg.tcn
        
        # Temporal convolution layers with residual connections
        layers = []
        num_channels = [tcn_cfg.num_channels] * tcn_cfg.num_levels
        kernel_size = tcn_cfg.kernel_size
        
        for i in range(tcn_cfg.num_levels):
            dilation = 2 ** i
            in_channels = input_dim if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            
            layers.append(
                TemporalBlock(
                    in_channels, 
                    out_channels,
                    kernel_size,
                    stride=1,
                    dilation=dilation,
                    padding=(kernel_size - 1) * dilation,
                    dropout=tcn_cfg.dropout
                )
            )
        
        self.network = nn.Sequential(*layers)
        self.out_dim = num_channels[-1]
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through TCN.
        
        Args:
            x: Input tensor of shape [batch_size, seq_len, feature_dim]
        
        Returns:
            torch.Tensor: Output tensor of shape [batch_size, out_dim]
        """
        # TCN expects [batch, channels, seq_len]
        x = x.transpose(1, 2)
        output = self.network(x)
        # Global average pooling over sequence dimension
        output = torch.mean(output, dim=2)
        return output


class TemporalBlock(nn.Module):
    """Temporal block with residual connection for TCN."""
    
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        kernel_size: int, 
        stride: int, 
        dilation: int, 
        padding: int, 
        dropout: float = 0.2
    ) -> None:
        super().__init__()
        
        self.conv1 = nn.utils.weight_norm(
            nn.Conv1d(
                in_channels, 
                out_channels, 
                kernel_size,
                stride=stride, 
                padding=padding, 
                dilation=dilation
            )
        )
        
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)
        
        self.conv2 = nn.utils.weight_norm(
            nn.Conv1d(
                out_channels, 
                out_channels, 
                kernel_size,
                stride=stride, 
                padding=padding, 
                dilation=dilation
            )
        )
        
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)
        
        self.net = nn.Sequential(
            self.conv1, self.relu1, self.dropout1,
            self.conv2, self.relu2, self.dropout2
        )
        
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        self.relu = nn.ReLU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with residual connection."""
        residual = x
        out = self.net(x)
        
        if self.downsample is not None:
            residual = self.downsample(x)
            
        return self.relu(out + residual)


class CrossModalAttention(nn.Module):
    """Cross-modal attention mechanism for fusing features from different branches."""
    
    def __init__(self, feature_dims: Dict[str, int], attention_dim: int = 128) -> None:
        super().__init__()
        
        self.feature_dims = feature_dims
        self.attention_dim = attention_dim
        
        # Project each modality to a common attention space
        self.projections = nn.ModuleDict({
            name: nn.Linear(dim, attention_dim)
            for name, dim in feature_dims.items()
        })
        
        # Query, key, value projections for cross-attention
        self.query_projs = nn.ModuleDict({
            name: nn.Linear(attention_dim, attention_dim)
            for name in feature_dims.keys()
        })
        
        self.key_projs = nn.ModuleDict({
            name: nn.Linear(attention_dim, attention_dim)
            for name in feature_dims.keys()
        })
        
        self.value_projs = nn.ModuleDict({
            name: nn.Linear(attention_dim, attention_dim)
            for name in feature_dims.keys()
        })
        
        # Output projections
        self.out_projs = nn.ModuleDict({
            name: nn.Linear(attention_dim, dim)
            for name, dim in feature_dims.items()
        })
        
        self.out_dim = sum(feature_dims.values())
    
    def forward(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Apply cross-modal attention to fuse features.
        
        Args:
            features: Dictionary of features from different branches
                      {name: tensor of shape [batch_size, feature_dim]}
        
        Returns:
            torch.Tensor: Fused features
        """
        if not all(name in self.feature_dims for name in features.keys()):
            raise ValueError(f"Expected features: {self.feature_dims.keys()}, got: {features.keys()}")
        
        # Project all features to common attention space
        proj_features = {
            name: self.projections[name](features[name])
            for name in features.keys()
        }
        
        # Cross-attention for each modality
        attended_features = {}
        
        for target_name in features.keys():
            queries = self.query_projs[target_name](proj_features[target_name])
            
            # Collect attention from all other modalities
            cross_attended = []
            
            for source_name in features.keys():
                if source_name != target_name:
                    keys = self.key_projs[source_name](proj_features[source_name])
                    values = self.value_projs[source_name](proj_features[source_name])
                    
                    # Compute attention scores
                    scores = torch.matmul(queries, keys.transpose(-2, -1)) / (self.attention_dim ** 0.5)
                    attention_weights = F.softmax(scores, dim=-1)
                    
                    # Apply attention
                    attended = torch.matmul(attention_weights, values)
                    cross_attended.append(attended)
            
            if cross_attended:
                # Average attention from all other modalities
                avg_attended = torch.stack(cross_attended).mean(dim=0)
                
                # Residual connection
                attended_features[target_name] = self.out_projs[target_name](avg_attended + proj_features[target_name])
            else:
                # If no other modalities, pass through
                attended_features[target_name] = self.out_projs[target_name](proj_features[target_name])
        
        # Concatenate all attended features
        return torch.cat([attended_features[name] for name in features.keys()], dim=1)


class AdvancedIDSModel(nn.Module):
    """
    Advanced IDS model with TabNet, TCN, and cross-modal attention.
    
    This model implements the architecture described in the strategic guide:
    - TabNet for tabular features
    - TCN for temporal features
    - CNN for payload features
    - Cross-modal attention for feature fusion
    - Multi-head outputs for different tasks
    """
    
    def __init__(
        self,
        tabular_dim: int,
        model_cfg: ModelConfig,
        sequence_input_dim: Optional[int] = None,
        payload_enabled: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = model_cfg
        
        # Feature extractors
        self.tabular_branch = None
        self.sequence_branch = None
        self.cnn_branch = None
        
        feature_dims = {}
        
        # TabNet for tabular features
        if model_cfg.tabnet.enabled and tabular_dim > 0:
            self.tabular_branch = TabNetBackbone(tabular_dim, model_cfg)
            feature_dims["tabular"] = self.tabular_branch.out_dim
        
        # TCN for sequential features
        if model_cfg.tcn.enabled and sequence_input_dim is not None:
            self.sequence_branch = TemporalConvNet(sequence_input_dim, model_cfg)
            feature_dims["sequence"] = self.sequence_branch.out_dim
        
        # CNN for payload features
        if model_cfg.cnn.enabled and payload_enabled:
            from .models import CNNBackbone  # Import from existing models
            self.cnn_branch = CNNBackbone(model_cfg)
            feature_dims["payload"] = self.cnn_branch.out_dim
        
        if not feature_dims:
            raise ValueError("At least one model branch must be enabled.")
        
        # Cross-modal attention fusion
        if len(feature_dims) > 1 and model_cfg.use_cross_attention:
            self.fusion = CrossModalAttention(feature_dims, model_cfg.attention_dim)
            fusion_output_dim = self.fusion.out_dim
        else:
            self.fusion = None
            fusion_output_dim = sum(feature_dims.values())
        
        # Task heads
        heads = {}
        
        if model_cfg.use_binary_head:
            heads["binary"] = nn.Linear(fusion_output_dim, 1)
            
        if model_cfg.use_multiclass_head:
            heads["multiclass"] = nn.Linear(fusion_output_dim, model_cfg.num_classes)
            
        if model_cfg.aux_protocol_head:
            heads["protocol"] = nn.Linear(fusion_output_dim, model_cfg.aux_heads_dim.get("protocol", 10))
            
        if model_cfg.aux_service_head:
            heads["service"] = nn.Linear(fusion_output_dim, model_cfg.aux_heads_dim.get("service", 20))
            
        if model_cfg.aux_anomaly_head:
            heads["anomaly"] = nn.Linear(fusion_output_dim, 1)
            
        self.heads = nn.ModuleDict(heads)
        
        # Store the feature attention masks for interpretability
        self.feature_masks = None
    
    def forward(
        self,
        features: Optional[torch.Tensor] = None,
        sequence: Optional[torch.Tensor] = None,
        payload: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the model.
        
        Args:
            features: Tabular features [batch_size, feature_dim]
            sequence: Sequential features [batch_size, seq_len, seq_feat_dim]
            payload: Payload features (byte indices) [batch_size, payload_len]
        
        Returns:
            Dict[str, torch.Tensor]: Dictionary of outputs from different heads
        """
        branch_features = {}
        
        # Process each branch
        if self.tabular_branch is not None and features is not None:
            tabular_output, attention_masks = self.tabular_branch(features)
            if isinstance(tabular_output, (list, tuple)):
                tabular_output = torch.stack(tabular_output, dim=0).mean(dim=0)
            branch_features["tabular"] = tabular_output
            self.feature_masks = attention_masks  # Store for interpretability
            
        if self.sequence_branch is not None and sequence is not None:
            branch_features["sequence"] = self.sequence_branch(sequence)
            
        if self.cnn_branch is not None and payload is not None:
            branch_features["payload"] = self.cnn_branch(payload)
            
        if not branch_features:
            raise ValueError("No inputs provided for enabled branches.")
        
        # Apply cross-modal attention if enabled
        if self.fusion is not None and len(branch_features) > 1:
            z = self.fusion(branch_features)
        else:
            # Simple concatenation
            z = torch.cat(list(branch_features.values()), dim=1)
        
        # Apply task heads
        outputs = {}
        for name, head in self.heads.items():
            outputs[name] = head(z)
            
        return outputs
    
    def get_feature_importance(self) -> Optional[torch.Tensor]:
        """
        Get feature importance from TabNet.
        
        Returns:
            Optional[torch.Tensor]: Feature masks if TabNet was used, else None
        """
        return self.feature_masks
