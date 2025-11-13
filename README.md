# CIC-MalMem-2022 Malware Detection System

A comprehensive neural network-based malware detection system using memory analysis features from the CIC-MalMem-2022 dataset. This system can classify malware into different categories (Spyware, Ransomware, Trojan) and distinguish them from benign samples.

## 🚀 Features

- **Advanced Neural Network Architecture**: Multi-layer perceptron with attention mechanism
- **Comprehensive Data Preprocessing**: Feature engineering, outlier removal, and normalization
- **Multiple Model Types**: Single model and ensemble approaches
- **Robust Training Pipeline**: Early stopping, learning rate scheduling, and focal loss
- **Extensive Evaluation**: Confusion matrices, ROC curves, and classification reports
- **Model Interpretability**: Feature importance analysis and attention visualization
- **Real-time Analysis**: Model confidence analysis and adversarial robustness testing

## 📊 Dataset

The CIC-MalMem-2022 dataset contains memory analysis features extracted using the Volatility framework:

- **55 Features**: Process lists, DLL lists, handles, modules, services, callbacks
- **4 Classes**: Benign, Spyware, Ransomware, Trojan Horse
- **Memory Dumps**: Real-world malware samples in debug mode
- **Balanced Dataset**: Representative samples from each malware family

### Feature Categories

1. **Process Analysis** (`pslist.*`): Process information and statistics
2. **DLL Analysis** (`dlllist.*`): Dynamic link library information
3. **Handle Analysis** (`handles.*`): System handle information
4. **Module Analysis** (`ldrmodules.*`, `modules.*`): Loaded module information
5. **Injection Detection** (`malfind.*`): Code injection indicators
6. **Process View** (`psxview.*`): Cross-view process analysis
7. **Service Analysis** (`svcscan.*`): Windows service information
8. **Callback Analysis** (`callbacks.*`): System callback information

## 🛠 Installation

1. **Clone the repository**:
```bash
git clone <repository-url>
cd malware-detection
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Prepare your data**:
   - Place your CSV files in the project directory
   - Ensure files contain the required 55 features
   - Filename should indicate malware type (e.g., "Spyware-...", "Ransomware-...")

## 🚀 Quick Start

### Basic Training

```bash
python main.py --mode train --epochs 50 --batch_size 32
```

### Advanced Training with Analysis

```bash
python main.py --mode train \
    --epochs 100 \
    --batch_size 64 \
    --learning_rate 0.001 \
    --model_type single \
    --use_attention \
    --analyze_model
```

### Ensemble Training

```bash
python main.py --mode train \
    --model_type ensemble \
    --epochs 150 \
    --analyze_model
```

### Model Evaluation

```bash
python main.py --mode evaluate \
    --model_path models/best_model.pth
```

## 📋 Command Line Arguments

### Data Parameters
- `--data_dir`: Directory containing CSV files (default: current directory)
- `--test_size`: Test set proportion (default: 0.2)
- `--val_size`: Validation set proportion (default: 0.1)
- `--batch_size`: Training batch size (default: 32)
- `--remove_outliers`: Remove statistical outliers (default: True)

### Model Parameters
- `--model_type`: Model type - 'single' or 'ensemble' (default: single)
- `--hidden_dims`: Hidden layer sizes (default: [512, 256, 128])
- `--dropout_rate`: Dropout probability (default: 0.3)
- `--use_attention`: Enable attention mechanism (default: True)
- `--use_batch_norm`: Enable batch normalization (default: True)

### Training Parameters
- `--epochs`: Number of training epochs (default: 100)
- `--learning_rate`: Initial learning rate (default: 0.001)
- `--weight_decay`: L2 regularization strength (default: 1e-4)
- `--use_focal_loss`: Use focal loss for class imbalance (default: True)
- `--patience`: Early stopping patience (default: 15)

### Analysis Parameters
- `--analyze_model`: Perform comprehensive model analysis (default: False)
- `--device`: Training device - 'cuda' or 'cpu' (default: auto-detect)
- `--seed`: Random seed for reproducibility (default: 42)

## 🏗 Architecture

### Neural Network Design

```
Input (55 features)
    ↓
Batch Normalization
    ↓
Attention Layer (optional)
    ↓
Hidden Layer 1 (512 neurons)
    ↓ ReLU + Dropout
Hidden Layer 2 (256 neurons)
    ↓ ReLU + Dropout
Hidden Layer 3 (128 neurons)
    ↓ ReLU + Dropout
Output Layer (4 classes)
    ↓
Softmax
```

### Key Components

1. **Attention Mechanism**: Self-attention for feature importance weighting
2. **Batch Normalization**: Stable training and faster convergence
3. **Dropout Regularization**: Prevents overfitting
4. **Focal Loss**: Handles class imbalance effectively
5. **Early Stopping**: Prevents overfitting with patience mechanism

## 📈 Model Performance

### Expected Results

- **Accuracy**: 95%+ on balanced datasets
- **F1-Score**: 0.94+ macro average
- **Training Time**: 5-15 minutes on GPU
- **Inference Speed**: <1ms per sample

### Evaluation Metrics

- Classification accuracy
- Precision, Recall, F1-score per class
- Confusion matrix
- ROC-AUC curves
- Model calibration plots
- Feature importance rankings

## 📁 Project Structure

```
malware-detection/
├── main.py                 # Main execution script
├── data_preprocessor.py    # Data loading and preprocessing
├── malware_detector.py     # Neural network architectures
├── trainer.py              # Training pipeline
├── model_analyzer.py       # Model analysis and interpretation
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── models/                # Saved model checkpoints
├── results/               # Training results and plots
├── analysis_results/      # Model analysis outputs
└── logs/                  # Training logs
```

## 🔍 Model Analysis Features

### Feature Importance Analysis
- **Attention Weights**: Direct attention mechanism analysis
- **Gradient-based**: Input gradient magnitude analysis
- **Permutation**: Feature permutation importance

### Visualization Tools
- **t-SNE/PCA**: Learned feature embeddings
- **Confusion Matrix**: Detailed classification results
- **ROC Curves**: Multi-class performance analysis
- **Calibration Plots**: Model confidence analysis

### Robustness Testing
- **Adversarial Examples**: FGSM attack resistance
- **Confidence Analysis**: Prediction uncertainty quantification
- **Cross-validation**: Model stability assessment

## 🎯 Usage Examples

### 1. Basic Malware Detection

```python
from data_preprocessor import MalwareDataPreprocessor
from malware_detector import create_model
from trainer import MalwareTrainer

# Load and preprocess data
preprocessor = MalwareDataPreprocessor('data/')
X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.preprocess_data()

# Create data loaders
train_loader, val_loader, test_loader = preprocessor.create_data_loaders(
    X_train, X_val, X_test, y_train, y_val, y_test
)

# Create and train model
model = create_model(input_dim=55, num_classes=4)
trainer = MalwareTrainer(model)
history = trainer.train(train_loader, val_loader, num_epochs=50)

# Evaluate
results = trainer.evaluate(test_loader)
```

### 2. Custom Architecture

```python
# Create custom model
model = create_model(
    input_dim=55,
    num_classes=4,
    hidden_dims=[1024, 512, 256, 128],
    dropout_rate=0.4,
    use_attention=True
)
```

### 3. Model Analysis

```python
from model_analyzer import ModelAnalyzer

# Analyze trained model
analyzer = ModelAnalyzer(model, preprocessor)

# Feature importance
importance_df = analyzer.analyze_feature_importance(test_loader, method='attention')

# Visualize embeddings
embeddings = analyzer.visualize_embeddings(test_loader, method='tsne')

# Confidence analysis
confidence_df = analyzer.analyze_model_confidence(test_loader)
```

## 🔧 Customization

### Adding New Features

1. **Modify `data_preprocessor.py`**:
   - Update `feature_engineering()` method
   - Add new feature extraction logic

2. **Update Model Architecture**:
   - Modify `malware_detector.py`
   - Adjust input dimensions

### Custom Loss Functions

```python
# In trainer.py
class CustomLoss(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, predictions, targets):
        # Custom loss implementation
        return loss
```

### New Model Architectures

```python
# In malware_detector.py
class CustomMalwareDetector(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        # Custom architecture
    
    def forward(self, x):
        # Forward pass
        return output
```

## 📊 Performance Optimization

### GPU Acceleration
- Automatic CUDA detection
- Mixed precision training support
- Batch size optimization

### Memory Efficiency
- Gradient checkpointing
- Data loader optimization
- Model pruning support

### Training Speed
- Learning rate scheduling
- Early stopping
- Efficient data preprocessing

## 🐛 Troubleshooting

### Common Issues

1. **CUDA Out of Memory**:
   - Reduce batch size: `--batch_size 16`
   - Use gradient checkpointing
   - Enable mixed precision

2. **Poor Performance**:
   - Increase model capacity: `--hidden_dims 1024 512 256`
   - Adjust learning rate: `--learning_rate 0.0001`
   - Enable attention: `--use_attention`

3. **Overfitting**:
   - Increase dropout: `--dropout_rate 0.5`
   - Add weight decay: `--weight_decay 1e-3`
   - Reduce model size

4. **Class Imbalance**:
   - Enable focal loss: `--use_focal_loss`
   - Adjust class weights
   - Use stratified sampling

## 📚 References

1. **CIC-MalMem-2022 Dataset**: [Dataset Information]
2. **Volatility Framework**: Memory forensics toolkit
3. **PyTorch Documentation**: Deep learning framework
4. **Attention Mechanisms**: "Attention Is All You Need" paper
5. **Focal Loss**: "Focal Loss for Dense Object Detection" paper

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- CIC (Canadian Institute for Cybersecurity) for the dataset
- Volatility Foundation for the memory analysis framework
- PyTorch team for the deep learning framework
- Open source community for various tools and libraries

## 📞 Support

For questions, issues, or contributions:
- Create an issue on GitHub
- Check the troubleshooting section
- Review the documentation

---

**Happy Malware Hunting! 🛡️**
#   S e n t r a m i n d - D e e p - L e a r n i n g - M o d e l  
 