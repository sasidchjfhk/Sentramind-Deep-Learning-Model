# Advanced Network IDS Training Pipeline

This project implements a **production-grade Network Intrusion Detection System (IDS)** with state-of-the-art deep learning architectures, self-supervised learning, and advanced MLOps capabilities.

## 1. Overview & Architecture

The system follows the advanced architecture outlined in the strategic guide, implementing:

- **TabNet & Cross-Modal Attention**: State-of-the-art tabular learning with interpretable feature selection
- **Self-Supervised Pre-training**: Contrastive learning for unlabeled traffic data
- **Explainability**: SHAP integration for prediction interpretability
- **Monitoring & Drift Detection**: Performance tracking and concept drift detection
- **Inference API**: Production-ready model serving

![Architecture Overview](docs/architecture.png)

## 2. Core Components

### 2.1. Advanced Model Architecture

```python
from ids_pipeline.advanced_models import AdvancedIDSModel, TabNetBackbone, CrossModalAttention
```

The architecture implements:

1. **Multi-Modal Feature Extractors**:
   - **TabNet**: Feature selection attention mechanism optimized for tabular data
   - **TCN**: Temporal Convolutional Network for sequence data
   - **CNN**: For raw payload processing

2. **Cross-Modal Attention Fusion**:
   - Enables branches to attend to each other's features
   - Creates richer representations than naive concatenation

3. **Multi-Head Outputs**:
   - Binary detection (benign vs attack)
   - Multiclass attack classification
   - Optional auxiliary tasks (protocol, service, anomaly prediction)

### 2.2. Self-Supervised Pre-training

```python
from ids_pipeline.contrastive import ContrastivePretrainer, NetworkFlowAugmenter
```

The self-supervised learning implementation includes:

1. **SimCLR Contrastive Learning**:
   - NT-Xent loss for feature representation learning
   - Learn from unlabeled network traffic

2. **Network Traffic Augmentation**:
   - Feature masking
   - Jittering (controlled noise)
   - Feature group swapping

3. **Feature Projection Head**:
   - MLP projection for contrastive space

### 2.3. Explainability & Trust

```python
from ids_pipeline.explainability import ModelExplainer, extract_and_visualize_attention
```

The explainability components include:

1. **SHAP Integration**:
   - Feature importance for individual predictions
   - Waterfall plots for visualization
   - Text explanations for analyst review

2. **Attention Visualization**:
   - TabNet feature masks visualization
   - Cross-modal attention visualization

### 2.4. Model Monitoring & Drift Detection

```python
from ids_pipeline.monitoring import MetricsTracker, DistributionMonitor
```

The monitoring system provides:

1. **Performance Metrics**:
   - Precision, recall, F1, ROC AUC, PR AUC
   - False positive/negative rates
   - Metrics trending over time

2. **Drift Detection**:
   - Feature distribution drift via KL divergence
   - Prediction distribution monitoring
   - Alert generation for significant drift

3. **HTML Dashboard**:
   - Visual metrics reporting
   - Drift visualization
   - Alert history

### 2.5. Model Serving

```python
from scripts.predict import predict
```

The inference API provides:

1. **Batch Prediction**:
   - Load model and preprocessing pipeline
   - Run inference on new data
   - Output predictions and probabilities

2. **Explanation Generation**:
   - SHAP explanations for predictions
   - Feature importance visualizations

## 3. Using The Pipeline

### 3.1. Installation

```bash
pip install -r requirements.txt
```

Requirements include:
- PyTorch
- pandas, numpy, scikit-learn
- pytorch-tabnet
- SHAP
- Matplotlib, seaborn
- Tensorboard

### 3.2. Self-Supervised Pre-training

First, pre-train the model on unlabeled traffic data:

```bash
python scripts/pretrain.py --config configs/advanced_model.yaml
```

This will:
1. Load unlabeled data from the path specified in config
2. Apply network traffic augmentation
3. Train the feature extractor with contrastive learning
4. Save the pre-trained model to `runs/[experiment_name]_pretrained/pretrained_model.pt`

### 3.3. Supervised Training

After pre-training, fine-tune on labeled attack data:

```bash
python scripts/train.py --config configs/advanced_model.yaml
```

Configure in `advanced_model.yaml`:
```yaml
pretraining:
  enabled: false
  pretrained_path: "runs/ids_experiment_pretrained/pretrained_model.pt"
```

The training process will:
1. Load the pre-trained weights
2. Fine-tune on labeled data with advanced loss functions
3. Generate explainability artifacts
4. Save the model and metrics

### 3.4. Inference & Prediction

Run the model on new data:

```bash
python scripts/predict.py --model runs/ids_advanced_model/best_model.pt --data new_flows.csv --output predictions.csv --explain
```

This will:
1. Load the trained model and preprocessing pipeline
2. Run inference on the new data
3. Generate predictions and explanations
4. Save results to CSV

### 3.5. Monitoring

Track model performance and detect drift:

```bash
python scripts/monitor.py --config configs/advanced_model.yaml --data labeled_flows.csv --predictions predictions.csv --output monitoring
```

Add `--set-reference` when first establishing baseline distributions.

This will:
1. Compute performance metrics
2. Detect distribution drift
3. Generate alerts for significant changes
4. Create an HTML dashboard

## 4. Configuration

The `advanced_model.yaml` provides extensive configuration options:

```yaml
model:
  # TabNet configuration
  tabnet:
    enabled: true
    output_dim: 128
    n_d: 64  # Decision prediction dimension
    n_a: 64  # Attention embedding dimension
    n_steps: 5
    
  # TCN for sequential data
  tcn:
    enabled: false
    num_channels: 64
    num_levels: 4
    
  # Cross-modal attention
  use_cross_attention: true
  attention_dim: 128
  
  # Multi-task heads
  use_binary_head: true
  use_multiclass_head: true
  aux_protocol_head: false
  aux_service_head: false

# Self-supervised pre-training
pretraining:
  enabled: true
  epochs: 100
  temperature: 0.5
  mask_prob: 0.1
  jitter_scale: 0.01
  
# Imbalance handling
training:
  focal_loss_gamma: 2.0
  focal_loss_alpha: 0.25
  label_smoothing: 0.1
  class_weight_power: 0.5
  mixup_alpha: 0.2
```

## 5. Advanced Features in Depth

### 5.1. TabNet Architecture

The TabNet implementation provides:

- **Feature Selection Masks**: Learn which features are important for each decision step
- **Sparsity Regularization**: Ensure model focuses on relevant features
- **Interpretability**: Visualization of selected features

![TabNet Architecture](docs/tabnet.png)

### 5.2. Contrastive Pre-training

The contrastive learning approach offers:

- **Self-supervised Representation**: Learn from unlabeled traffic data
- **Augmentation Strategy**: Network-specific perturbations
- **Robust Feature Extraction**: Better generalization to new attack types

![Contrastive Learning](docs/contrastive.png)

### 5.3. Cross-modal Attention

The cross-attention mechanism enables:

- **Feature Interaction**: Different feature types (tabular, sequential, payload) attend to each other
- **Context-aware Learning**: Each modality is enhanced with information from others
- **Interpretable Attention**: Visualize which modalities are important for predictions

### 5.4. Drift Detection

The distribution monitoring allows:

- **Early Warning**: Detect dataset shift before performance degrades
- **Feature-level Insights**: Identify which features are drifting most
- **Automated Alerts**: Get notified of significant distribution changes

## 6. Extension Points

The codebase is designed with clear extension points for future enhancements:

### 6.1. Additional Model Branches

To add a new branch (e.g., GNN for graph data):

1. Create a new backbone class in `advanced_models.py`
2. Add a configuration class in `config.py`
3. Update `AdvancedIDSModel.__init__` to instantiate the new branch
4. Enable it in your YAML config

### 6.2. Multi-task Learning

To add new auxiliary tasks:

1. Add a new head in `AdvancedIDSModel.__init__`
2. Update `aux_heads_dim` in the config
3. Modify the data loader to include labels for the new task
4. Add a loss function in `train.py`

### 6.3. Enhanced Monitoring

To add more advanced monitoring:

1. Extend `MetricsTracker` with new metrics
2. Add custom visualization functions
3. Update the HTML report template in `monitor.py`

### 6.4. PCAP Integration

To process raw PCAP files:

1. Create a `pcap_processor.py` module that extracts features
2. Update data loading to handle PCAP inputs
3. Implement feature extraction for payload and sequence data

### 6.5. GAN-based Data Augmentation

For synthetic attack generation:

1. Implement a conditional GAN in a new module
2. Create a data generator that yields synthetic samples
3. Integrate with the training loop

## 7. References

- [TabNet: Attentive Interpretable Tabular Learning](https://arxiv.org/abs/1908.07442)
- [A Simple Framework for Contrastive Learning of Visual Representations](https://arxiv.org/abs/2002.05709)
- [SHAP: A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874)
- [Temporal Convolutional Networks](https://arxiv.org/abs/1803.01271)
- [Attention is All You Need](https://arxiv.org/abs/1706.03762)

## 8. License

This project is licensed under the MIT License - see the LICENSE file for details.
