from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class DataConfig:
    train_csv: str
    val_csv: Optional[str] = None
    test_csv: Optional[str] = None
    timestamp_col: str = "timestamp"
    label_col: str = "label"
    benign_label: str = "BENIGN"
    id_cols: List[str] = field(default_factory=lambda: ["flow_id"])
    feature_cols: Optional[List[str]] = None
    numeric_cols: Optional[List[str]] = None
    categorical_cols: Optional[List[str]] = None
    drop_cols: List[str] = field(default_factory=list)
    na_fill_value: float = 0.0
    standardize: bool = True
    time_aware_split: bool = True
    train_frac: float = 0.6
    val_frac: float = 0.2
    test_frac: float = 0.2
    corr_threshold: float = 0.95


@dataclass
class ModelBranchConfig:
    enabled: bool = True
    hidden_dims: List[int] = field(default_factory=lambda: [256, 128])
    dropout: float = 0.3


@dataclass
class SequenceBranchConfig(ModelBranchConfig):
    rnn_type: str = "gru"  # or "lstm"
    rnn_hidden_dim: int = 128
    num_layers: int = 1
    bidirectional: bool = True
    attention: bool = True
    max_seq_len: int = 50


@dataclass
class CnnBranchConfig(ModelBranchConfig):
    num_filters: int = 64
    kernel_sizes: List[int] = field(default_factory=lambda: [3, 5, 7])
    max_len: int = 256
    embedding_dim: int = 16


@dataclass
class TabNetConfig(ModelBranchConfig):
    output_dim: int = 128
    n_d: int = 64  # Dimension of decision prediction layer
    n_a: int = 64  # Dimension of attention embedding
    n_steps: int = 5  # Number of steps in the architecture
    gamma: float = 1.5  # Scaling factor for attention
    n_independent: int = 2  # Number of independent GLU layers
    n_shared: int = 2  # Number of shared GLU layers
    momentum: float = 0.3  # Ghost batch normalization momentum
    mask_type: str = "sparsemax"  # Type of mask function


@dataclass
class TCNConfig(ModelBranchConfig):
    num_channels: int = 64  # Number of channels in TCN
    kernel_size: int = 3  # Kernel size
    num_levels: int = 4  # Number of levels (determines receptive field)


@dataclass
class ModelConfig:
    num_classes: int = 2
    tabular: ModelBranchConfig = field(default_factory=ModelBranchConfig)
    tabnet: TabNetConfig = field(default_factory=TabNetConfig)
    sequence: SequenceBranchConfig = field(default_factory=SequenceBranchConfig)
    tcn: TCNConfig = field(default_factory=TCNConfig)
    cnn: CnnBranchConfig = field(default_factory=CnnBranchConfig)
    
    use_cross_attention: bool = True
    attention_dim: int = 128
    
    use_binary_head: bool = True
    use_multiclass_head: bool = True
    aux_protocol_head: bool = False
    aux_service_head: bool = False
    aux_anomaly_head: bool = False
    aux_heads_dim: Dict[str, int] = field(default_factory=lambda: {"protocol": 10, "service": 20})


@dataclass
class PreprocessingConfig:
    window_size: str = "5min"
    max_payload_bytes: int = 256
    use_graph_features: bool = False
    use_payload_features: bool = True
    variance_threshold: float = 0.0
    correlation_threshold: float = 0.95
    importance_method: str = "random_forest"  # or "shap"
    top_k_features: int = 100
    critical_features: List[str] = field(default_factory=list)
    scaling_method: str = "standard"  # or "minmax", "robust"


@dataclass
class PretrainingConfig:
    enabled: bool = False
    epochs: int = 100
    batch_size: int = 256
    lr: float = 1e-4
    weight_decay: float = 1e-5
    min_lr: float = 1e-6
    use_lr_scheduler: bool = True
    patience: int = 10
    save_every: int = 10
    projection_dim: int = 128
    temperature: float = 0.5
    mask_prob: float = 0.1
    jitter_scale: float = 0.01
    swap_prob: float = 0.05
    feature_groups: List[List[int]] = field(default_factory=list)
    unlabeled_data_path: Optional[str] = None


@dataclass
class TrainingConfig:
    batch_size: int = 128
    max_epochs: int = 50
    lr: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adamw"  # or "sgd"
    grad_clip_norm: Optional[float] = 5.0
    early_stopping_patience: int = 5
    swa_start_epoch: Optional[int] = 10
    mixed_precision: bool = True
    focal_loss_gamma: float = 2.0
    focal_loss_alpha: float = 0.25
    label_smoothing: float = 0.0
    class_weight_power: float = 0.0  # 0 disables
    mixup_alpha: float = 0.0  # 0 disables
    device: str = "cuda"  # or "cpu"
    num_workers: int = 4
    random_seed: int = 42


@dataclass
class LoggingConfig:
    log_dir: str = "runs"
    experiment_name: str = "ids_experiment"
    save_best_model: bool = True
    save_every_epoch: bool = False


@dataclass
class Config:
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig = field(default_factory=TrainingConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    pretraining: PretrainingConfig = field(default_factory=PretrainingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    extra: Dict[str, Any] = field(default_factory=dict)


def load_config(path: str) -> Config:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    # Handle nested configs with care - first create the default configs
    # `train_csv` is required for DataConfig, so provide a temporary value
    # that will be overwritten from the YAML section below.
    data_cfg = DataConfig(train_csv="")
    model_cfg = ModelConfig()
    training_cfg = TrainingConfig()
    preprocessing_cfg = PreprocessingConfig()
    pretraining_cfg = PretrainingConfig()
    logging_cfg = LoggingConfig()
    
    # Then update with values from the YAML
    if "data" in raw:
        for k, v in raw["data"].items():
            if hasattr(data_cfg, k):
                setattr(data_cfg, k, v)
    
    if "model" in raw:
        model_raw = raw["model"]
        # Handle nested model configs
        for branch in ["tabular", "tabnet", "sequence", "tcn", "cnn"]:
            if branch in model_raw:
                branch_cfg = getattr(model_cfg, branch)
                for k, v in model_raw[branch].items():
                    if hasattr(branch_cfg, k):
                        setattr(branch_cfg, k, v)
                        
        # Handle top-level model configs
        for k, v in model_raw.items():
            if k not in ["tabular", "tabnet", "sequence", "tcn", "cnn"] and hasattr(model_cfg, k):
                setattr(model_cfg, k, v)
    
    if "training" in raw:
        for k, v in raw["training"].items():
            if hasattr(training_cfg, k):
                setattr(training_cfg, k, v)

    if "preprocessing" in raw:
        for k, v in raw["preprocessing"].items():
            if hasattr(preprocessing_cfg, k):
                setattr(preprocessing_cfg, k, v)
    
    if "pretraining" in raw:
        for k, v in raw["pretraining"].items():
            if hasattr(pretraining_cfg, k):
                setattr(pretraining_cfg, k, v)
    
    if "logging" in raw:
        for k, v in raw["logging"].items():
            if hasattr(logging_cfg, k):
                setattr(logging_cfg, k, v)

    extra_keys = {
        k: v
        for k, v in raw.items()
        if k not in {"data", "model", "training", "logging", "pretraining", "preprocessing"}
    }

    return Config(
        data=data_cfg,
        model=model_cfg,
        training=training_cfg,
        preprocessing=preprocessing_cfg,
        pretraining=pretraining_cfg,
        logging=logging_cfg,
        extra=extra_keys,
    )
