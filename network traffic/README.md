# Advanced Network IDS Training Pipeline (PyTorch)

This project implements a **production-grade training pipeline for a Network Intrusion Detection System (IDS)** in PyTorch.

It is designed to support:

- High-quality **data ingestion and validation**.
- Advanced **feature engineering** for network flows.
- **Multi-head, multi-branch deep models** for tabular, sequential, and payload data.
- **Imbalance-aware training** (focal loss, class weights, MixUp).
- Robust **evaluation, logging, and experiment management** hooks.

The current implementation focuses on **tabular flow-level data** (e.g., from CICIDS/UNSW/CTU datasets converted to CSV) and is structured to be extended towards PCAP parsing, graph-based models, and more.

---

## 1. Project Structure

```text
network traffic/
├── configs/
│   └── example.yaml          # Main training configuration
├── ids_pipeline/
│   ├── __init__.py
│   ├── config.py             # Config dataclasses + YAML loader
│   ├── data.py               # Data ingestion, time-aware splits, preprocessing
│   ├── models.py             # Multi-branch IDS model (tabular/sequence/CNN)
│   ├── losses.py             # Focal loss, label smoothing, class weights helper
│   ├── metrics.py            # Binary & multiclass evaluation metrics
│   ├── train.py              # Training & evaluation loop (SWA, early stopping)
│   └── utils.py              # Seeds, device selection, MixUp, experiment dirs
├── scripts/
│   └── train.py              # CLI entrypoint for training
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation (this file)
```

---

## 2. Installation

### 2.1. Python environment

Create and activate a virtual environment (recommended):

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate
```

### 2.2. Install dependencies

From the `network traffic/` directory:

```bash
pip install -r requirements.txt
```

This installs:

- `torch` – core deep learning library.
- `pandas`, `numpy` – data handling.
- `scikit-learn` – preprocessing and metrics.
- `PyYAML` – config parsing.

You may additionally install libraries for PCAP/graphs/experiment tracking as you extend the project (e.g., `scapy`, `torch-geometric`, `mlflow`, `wandb`, etc.).

---

## 3. Data Format and Preparation

The current pipeline expects **tabular flow-level data** in CSV format.

### 3.1. Required columns

By default, `configs/example.yaml` assumes a single CSV file:

```yaml
data:
  train_csv: "data/flows.csv"     # Full dataset (train/val/test split done by time)
  val_csv: null
  test_csv: null
  timestamp_col: "timestamp"
  label_col: "label"
  benign_label: "BENIGN"
```

Expected columns in `data/flows.csv`:

- **`timestamp`**
  - A sortable timestamp (numeric or string) used for time-aware splitting.
- **`label`**
  - Attack type label as string, e.g., `BENIGN`, `DDoS`, `PortScan`, etc.
- **Other numeric feature columns**
  - Any number of flow-level features (e.g., `flow_duration`, `pkt_fwd`, `pkt_bwd`, byte counts, inter-arrival stats, etc.).

Optional but recommended:

- **`flow_id`** or equivalent ID – can be listed in `data.id_cols` and dropped from features.

### 3.2. Feature selection & preprocessing

`ids_pipeline/data.py` implements a **TabularPreprocessor** that:

- Chooses feature columns as:
  - All columns except `label_col`, `timestamp_col`, and any `drop_cols`.
- Applies **numeric-only selection**.
- Fills missing values with `DataConfig.na_fill_value` (default: `0.0`).
- Removes **zero-variance features**.
- Removes features with **high correlation** above `corr_threshold` (default: `0.95`).
- Optionally applies **standardization** (`standardize: true`).

You can control this in `configs/example.yaml` under `data`:

```yaml
data:
  feature_cols: null       # Or explicit list of columns
  drop_cols: []            # e.g., ["flow_id"]
  na_fill_value: 0.0
  standardize: true
  corr_threshold: 0.95
```

### 3.3. Time-aware splitting

If `val_csv` and `test_csv` are `null`, the project performs a **time-aware split** on `train_csv`:

- Sorts by `timestamp_col`.
- Uses `train_frac`, `val_frac`, `test_frac` (default: `0.6/0.2/0.2`) to split sequentially.
- This respects **concept drift** and avoids temporal data leakage.

You can also provide explicit `val_csv` and `test_csv` paths if you have pre-split datasets.

### 3.4. Labels and hierarchy

From the training set, the pipeline derives:

- **Multiclass labels** (`y_multiclass`): all unique values of `label` -> integer indices.
- **Binary labels** (`y_binary`): `0` for `benign_label`, `1` for any other label.

The same class mapping (from the train set) is applied to val/test, ensuring consistent label indices.

---

## 4. Configuration

Configuration is managed in YAML and mapped to Python dataclasses in `ids_pipeline/config.py`.

### 4.1. DataConfig

Key fields (see `DataConfig`):

- `train_csv`, `val_csv`, `test_csv`
- `timestamp_col`, `label_col`, `benign_label`
- `feature_cols`, `drop_cols`, `na_fill_value`
- `standardize`, `time_aware_split`, `train_frac`, `val_frac`, `test_frac`
- `corr_threshold`

### 4.2. ModelConfig

The model supports multiple branches and heads (in `ids_pipeline/models.py`):

```yaml
model:
  num_classes: 2              # Overridden based on data
  tabular:
    enabled: true
    hidden_dims: [256, 128]
    dropout: 0.3
  sequence:
    enabled: false            # Set true when you add sequence inputs
  cnn:
    enabled: false            # Set true when you add payload inputs
  use_binary_head: true
  use_multiclass_head: true
  aux_protocol_head: false
  aux_service_head: false
  aux_anomaly_head: false
```

- **Tabular branch**
  - MLP with configurable layer sizes and dropout.
- **Sequence branch** (GRU/LSTM with attention)
  - For packet-level/time-series features (to be wired in when data is available).
- **CNN branch**
  - 1D CNN over byte sequences for payloads (to be wired in when payload features exist).
- **Heads**
  - Binary: benign vs attack.
  - Multiclass: specific attack type.
  - Optional auxiliary tasks: protocol/service/anomaly.

### 4.3. TrainingConfig

Controls training hyperparameters:

```yaml
training:
  batch_size: 128
  max_epochs: 50
  lr: 0.001
  weight_decay: 0.0001
  optimizer: "adamw"           # or "sgd"
  grad_clip_norm: 5.0
  early_stopping_patience: 5
  swa_start_epoch: 10
  mixed_precision: true

  focal_loss_gamma: 2.0
  focal_loss_alpha: 0.25
  label_smoothing: 0.0
  class_weight_power: 0.0      # >0 to enable class weighting
  mixup_alpha: 0.0             # >0 to enable MixUp

  device: "cuda"               # "cpu" or "cuda"
  num_workers: 4
  random_seed: 42
```

Features:

- **Imbalance handling**
  - Focal loss for binary head (gamma, alpha).
  - Optional class weights for multiclass head derived from class frequencies.
  - MixUp on tabular features.
- **Stability & generalization**
  - Gradient clipping.
  - Early stopping.
  - Stochastic Weight Averaging (SWA).
  - Mixed precision training.

### 4.4. LoggingConfig

Controls experiment output directory and saving behavior:

```yaml
logging:
  log_dir: "runs"
  experiment_name: "ids_experiment"
  save_best_model: true
  save_every_epoch: false
```

Experiments are stored in timestamped subdirectories under `log_dir`.

---

## 5. Training & Evaluation

### 5.1. Run training

From `network traffic/`:

```bash
python scripts/train.py --config configs/example.yaml
```

What happens:

1. Config is parsed into dataclasses.
2. Data is loaded and split (time-aware by default).
3. Features are preprocessed and standardized.
4. Model, optimizer, and losses are constructed.
5. Training loop runs for up to `max_epochs` with:
   - Focal loss / class weights / MixUp.
   - Mixed precision.
   - Early stopping.
   - Optional SWA.
6. At each epoch, training & validation loss and metrics are printed.
7. Best model (by validation loss) is saved.
8. Final evaluation is performed on the test set.

### 5.2. Outputs

Within `runs/`, a new directory is created per run, e.g.:

```text
runs/
└── ids_experiment_20251117_183000/
    ├── best_model.pt
    └── results.json
```

- **`best_model.pt`**
  - Contains `model_state_dict` and the `config` used.
- **`results.json`**
  - Contains:
    - Best validation loss.
    - Test loss.
    - Test metrics (binary + multiclass).
    - Per-epoch history with loss and metrics.
    - Class names (label mapping).

### 5.3. Metrics

Metrics are computed using `sklearn`:

- **Binary** (benign vs attack):
  - Precision, recall, F1.
  - AUROC.
  - AUPRC.
- **Multiclass** (attack type):
  - Macro precision/recall/F1 (treats all classes equally).
  - Weighted precision/recall/F1 (accounts for class imbalance).

---

## 6. Extending the Pipeline

The codebase is intentionally modular to support advanced IDS research and production features.

### 6.1. Multi-source datasets

To combine multiple datasets (e.g., CICIDS2017, UNSW-NB15, CTU-13):

- Write a preprocessing script to:
  - Normalize feature and label names across datasets.
  - Add columns like `dataset_id` and `attack_family`.
  - Concatenate into a unified `data/flows.csv`.
- Later, `dataset_id` or `attack_family` can be used as **auxiliary tasks** in the model.

### 6.2. Packet-level & sequential modeling

To use the **sequence branch**:

1. Add per-flow sequential features (e.g., packet time series) to your dataset.
2. Extend `IDSTabularDataset` to also return a tensor `sequence` of shape `[seq_len, feat_dim]`.
3. In `IDSModel.forward`, pass `sequence=...` when calling the model.
4. Enable the sequence branch in YAML:

   ```yaml
   model:
     sequence:
       enabled: true
       rnn_type: "gru"        # or "lstm"
       rnn_hidden_dim: 128
       num_layers: 1
       bidirectional: true
       attention: true
       max_seq_len: 50
   ```

### 6.3. Payload (byte-level) modeling

To use the **CNN branch** on packet payloads:

1. Extract the first N bytes of payload per flow/connection.
2. Convert bytes to integer indices `[0–255]` and store them in the dataset.
3. Extend `IDSTabularDataset` to produce a `payload` tensor.
4. Enable the CNN branch in YAML and pass `payload=...` to `IDSModel`.

### 6.4. Multi-task learning

The model already supports additional heads:

- `aux_protocol_head`
- `aux_service_head`
- `aux_anomaly_head`

To activate multi-task learning:

1. Add corresponding label columns to your CSV (e.g., `protocol`, `service`, `anomaly_score_label`).
2. Extend the dataset and training loop to compute losses for these heads.
3. Use a **weighted loss combination** to trade off tasks.

### 6.5. Imbalance handling & augmentation

Beyond what’s already present (focal loss, class weights, MixUp), you can:

- Integrate **SMOTE/ADASYN** with `imblearn` to oversample minority classes.
- Perform **cluster-based undersampling** on benign flows.
- Add a GAN-based generator to create synthetic attack samples and merge them with real data before training.

### 6.6. PCAP and graph-based models

To move towards PCAP and graph modeling as described in your long-term plan:

- Add a **PCAP-to-CSV** pipeline (e.g., with `scapy` or `tshark`) that outputs the flow-level features consumed here.
- Build a **graph construction** step (hosts as nodes, flows as edges) and add a GNN model (GCN/GAT) whose embeddings are concatenated with the existing branches.

---

## 7. Experiment Tracking & Production

While the current code writes metrics and models to disk, it is easy to hook into ML platforms:

- **MLflow / Weights & Biases**
  - Wrap `train_main` to log:
    - Hyperparameters.
    - Per-epoch metrics.
    - Artifacts (best model, results.json).
- **Model registry and A/B testing**
  - Use MLflow model registry or W&B artifacts to manage versions.
  - Deploy multiple versions and compare detection rate / false positive rate.

For deployment:

- Save a **preprocessing object** (e.g., `TabularPreprocessor`) alongside the model.
- Expose a `predict.py` or REST API that:
  - Applies the same feature pipeline.
  - Runs the model in eval mode.
  - Returns binary + multiclass predictions and scores.

---

## 8. Getting Started Quickly

1. Prepare `data/flows.csv` with `timestamp`, `label`, and numeric features.
2. Adjust `configs/example.yaml` to match your column names and hardware.
3. Run:

   ```bash
   python scripts/train.py --config configs/example.yaml
   ```

4. Inspect `runs/` for metrics and saved models.
5. Iterate on features, architecture, and configuration to reach your desired IDS performance.

---

## 9. Future Work Ideas

- Integrate PCAP parsing and per-packet feature extraction.
- Add sequence and CNN branches for temporal and payload modeling.
- Implement graph-based GNN branch for coordinated attack detection.
- Add active learning / online learning components for continuous adaptation.
- Build automated drift detection and retraining pipelines.

This repository gives you a solid, extensible foundation for building an advanced, research- and production-ready network IDS in PyTorch.
