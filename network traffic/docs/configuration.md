# Configuration Reference - `configs/advanced_model.yaml`

This document summarizes the main configuration blocks used by the advanced
IDS pipeline.

## 1. Data

```yaml
data:
  train_csv: "data/flows.csv"
  val_csv: null
  test_csv: null
  timestamp_col: "timestamp"
  label_col: "label"
  benign_label: "BENIGN"
  id_cols: ["flow_id"]
  feature_cols: null
  drop_cols: []
  na_fill_value: 0.0
  standardize: true
  time_aware_split: true
  train_frac: 0.6
  val_frac: 0.2
  test_frac: 0.2
  corr_threshold: 0.95
```

- **train_csv / val_csv / test_csv**: paths to CSV files with flows.
  - If `val_csv` / `test_csv` are null, a time-aware split is performed
    on `train_csv` using `timestamp_col`.
- **label_col**: column containing attack/benign label.
- **benign_label**: value in `label_col` considered benign.
- **corr_threshold**: correlation-based pruning inside `TabularPreprocessor`.

## 2. Preprocessing (advanced feature engineering)

```yaml
preprocessing:
  window_size: "5min"
  max_payload_bytes: 256
  use_graph_features: false
  use_payload_features: true
  variance_threshold: 0.01
  correlation_threshold: 0.95
  importance_method: "random_forest"  # or "shap"
  top_k_features: 100
  critical_features:
    - pkt_rate
    - byte_rate
    - iat_mean
    - syn_count
    - failed_conn
    - conn_rate
  scaling_method: "standard"         # "standard", "minmax", "robust"
```

Used mainly by `IDSPreprocessor` and `scripts/prepare_data.py` /
`ids_pipeline/preprocessing.py`.

## 3. Model

```yaml
model:
  num_classes: 2

  tabnet:
    enabled: true
    output_dim: 128
    n_d: 64
    n_a: 64
    n_steps: 5
    gamma: 1.5
    n_independent: 2
    n_shared: 2
    momentum: 0.3
    mask_type: "sparsemax"

  tabular:
    enabled: false
    hidden_dims: [256, 128]
    dropout: 0.3

  tcn:
    enabled: false
    num_channels: 64
    kernel_size: 3
    num_levels: 4
    dropout: 0.2

  sequence:
    enabled: false
    rnn_type: "gru"
    rnn_hidden_dim: 128
    num_layers: 1
    bidirectional: true
    attention: true
    max_seq_len: 50

  cnn:
    enabled: false
    num_filters: 64
    kernel_sizes: [3, 5, 7]
    max_len: 256
    embedding_dim: 16

  use_cross_attention: true
  attention_dim: 128

  use_binary_head: true
  use_multiclass_head: true
  aux_protocol_head: false
  aux_service_head: false
  aux_anomaly_head: false
  aux_heads_dim:
    protocol: 10
    service: 20
```

- Enable/disable branches depending on available modalities.
- `use_cross_attention`: activates cross-modal attention fusion in
  `AdvancedIDSModel`.

## 4. Self-supervised pretraining

```yaml
pretraining:
  enabled: false
  epochs: 100
  batch_size: 256
  lr: 1e-4
  weight_decay: 1e-5
  min_lr: 1e-6
  use_lr_scheduler: true
  patience: 10
  save_every: 10
  projection_dim: 128
  temperature: 0.5
  mask_prob: 0.1
  jitter_scale: 0.01
  swap_prob: 0.05
  unlabeled_data_path: null
```

Controls the SimCLR-style contrastive pretraining implemented in
`ids_pipeline.contrastive` and used by `scripts/pretrain.py`.

## 5. Training

```yaml
training:
  batch_size: 128
  max_epochs: 50
  lr: 0.001
  weight_decay: 0.0001
  optimizer: "adamw"
  grad_clip_norm: 5.0
  early_stopping_patience: 5
  swa_start_epoch: 10
  mixed_precision: true

  focal_loss_gamma: 2.0
  focal_loss_alpha: 0.25
  label_smoothing: 0.1
  class_weight_power: 0.5
  mixup_alpha: 0.2

  device: "cuda"
  num_workers: 4
  random_seed: 42
```

- Focal loss / label smoothing / class weights handle imbalance.
- MixUp provides regularization for tabular features.
- SWA (Stochastic Weight Averaging) is configured via `swa_start_epoch`.

## 6. Logging

```yaml
logging:
  log_dir: "runs"
  experiment_name: "ids_advanced_model"
  save_best_model: true
  save_every_epoch: false
```

The training script writes checkpoints and metrics under
`runs/{experiment_name}/`.

## 7. Cross-dataset evaluation (optional)

You can add a `cross_datasets` mapping either under `data:` (if you extend
`DataConfig`) or in the top-level YAML (then it will be available under
`config.extra['cross_datasets']`):

```yaml
cross_datasets:
  unsw_nb15: "data/unsw_nb15/test.csv"
  nsl_kdd: "data/nsl_kdd/test.csv"
```

The `ComprehensiveEvaluator` will automatically attempt to evaluate on these
if paths exist.

## 8. Monitoring & drift (external)

Monitoring configuration is handled by `ids_pipeline.monitoring` and
`scripts/monitor.py`, which operate on prediction CSVs and ground-truth
labels outside of this YAML. You can integrate thresholds into your own
config if desired, but the provided utilities use sensible defaults.
