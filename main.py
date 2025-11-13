#!/usr/bin/env python3
"""
CIC-MalMem-2022 Malware Detection System
Advanced Neural Network for Memory-based Malware Classification

This script provides a complete pipeline for training and evaluating
neural networks on the CIC-MalMem-2022 dataset for malware detection.
"""

import argparse
import os
import sys
import torch
import numpy as np
from datetime import datetime

from data_preprocessor import MalwareDataPreprocessor
from malware_detector import create_model
from trainer import MalwareTrainer
from model_analyzer import ModelAnalyzer

def setup_directories():
    """Create necessary directories for outputs"""
    directories = ['models', 'results', 'analysis_results', 'logs']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)

def train_model(args):
    """Train the malware detection model"""
    print("=" * 60)
    print("CIC-MalMem-2022 Malware Detection Training")
    print("=" * 60)
    
    # Setup directories
    setup_directories()
    
    # Set random seeds for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Data preprocessing
    print("\n1. Loading and preprocessing data...")
    preprocessor = MalwareDataPreprocessor(args.data_dir)
    
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.preprocess_data(
        test_size=args.test_size,
        val_size=args.val_size,
        remove_outliers=args.remove_outliers
    )
    
    # Save fitted preprocessor snapshot for inference
    try:
        import pickle
        preproc_snapshot = {
            'scaler': preprocessor.scaler,
            'label_encoder': preprocessor.label_encoder,
            'feature_names': preprocessor.feature_names,
            'class_names': preprocessor.class_names,
        }
        with open(os.path.join('models', 'preprocessor.pkl'), 'wb') as f:
            pickle.dump(preproc_snapshot, f)
    except Exception as e:
        print(f"Warning: Failed to save preprocessor snapshot: {e}")
    
    # Create data loaders
    train_loader, val_loader, test_loader = preprocessor.create_data_loaders(
        X_train, X_val, X_test, y_train, y_val, y_test, 
        batch_size=args.batch_size
    )
    
    # Get dataset info
    feature_info = preprocessor.get_feature_importance_data()
    input_dim = X_train.shape[1]
    num_classes = len(np.unique(y_train))
    
    print(f"Dataset Statistics:")
    print(f"  - Input features: {input_dim}")
    print(f"  - Number of classes: {num_classes}")
    print(f"  - Class names: {feature_info['class_names']}")
    print(f"  - Training samples: {len(X_train)}")
    print(f"  - Validation samples: {len(X_val)}")
    print(f"  - Test samples: {len(X_test)}")
    
    # Create model
    print(f"\n2. Creating {args.model_type} model...")
    model = create_model(
        input_dim=input_dim,
        num_classes=num_classes,
        model_type=args.model_type,
        hidden_dims=args.hidden_dims,
        dropout_rate=args.dropout_rate,
        use_attention=args.use_attention,
        use_batch_norm=args.use_batch_norm
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model created with {total_params:,} trainable parameters")
    
    # Create trainer
    trainer = MalwareTrainer(model, device=args.device)
    
    # Train model
    print(f"\n3. Training model for {args.epochs} epochs...")
    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        use_focal_loss=args.use_focal_loss,
        patience=args.patience,
        save_dir='models'
    )
    
    # Plot training history
    print("\n4. Plotting training history...")
    trainer.plot_training_history(save_dir='results')
    
    # Evaluate model
    print("\n5. Evaluating model on test set...")
    results = trainer.evaluate(
        test_loader, 
        class_names=feature_info['class_names'],
        save_dir='results'
    )
    
    print(f"\nFinal Results:")
    print(f"  - Test Accuracy: {results['accuracy']:.4f}")
    print(f"  - Macro F1-Score: {results['classification_report']['macro avg']['f1-score']:.4f}")
    print(f"  - Weighted F1-Score: {results['classification_report']['weighted avg']['f1-score']:.4f}")
    
    # Model analysis (if requested)
    if args.analyze_model:
        print("\n6. Performing model analysis...")
        analyzer = ModelAnalyzer(model, preprocessor, device=args.device)
        analyzer.create_comprehensive_report(test_loader, save_dir='analysis_results')
    
    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print("Check the 'models', 'results', and 'analysis_results' directories for outputs.")
    print("=" * 60)
    
    return model, preprocessor, results

def evaluate_model(args):
    """Evaluate a pre-trained model"""
    print("=" * 60)
    print("Model Evaluation Mode")
    print("=" * 60)
    
    # Load preprocessor and data
    preprocessor = MalwareDataPreprocessor(args.data_dir)
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.preprocess_data()
    _, _, test_loader = preprocessor.create_data_loaders(
        X_train, X_val, X_test, y_train, y_val, y_test, 
        batch_size=args.batch_size
    )
    
    # Load model
    checkpoint = torch.load(args.model_path, map_location=args.device)
    
    # Recreate model architecture
    input_dim = X_train.shape[1]
    num_classes = len(np.unique(y_train))
    
    model = create_model(
        input_dim=input_dim,
        num_classes=num_classes,
        model_type=args.model_type
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Evaluate
    trainer = MalwareTrainer(model, device=args.device)
    feature_info = preprocessor.get_feature_importance_data()
    
    results = trainer.evaluate(
        test_loader,
        class_names=feature_info['class_names'],
        save_dir='evaluation_results'
    )
    
    print(f"Evaluation Results:")
    print(f"  - Test Accuracy: {results['accuracy']:.4f}")
    
    return results

def main():
    """Main function with argument parsing"""
    parser = argparse.ArgumentParser(
        description="CIC-MalMem-2022 Malware Detection System",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Mode selection
    parser.add_argument('--mode', choices=['train', 'evaluate'], default='train',
                       help='Mode: train new model or evaluate existing model')
    
    # Data parameters
    parser.add_argument('--data_dir', type=str, default='.',
                       help='Directory containing the CSV data files')
    parser.add_argument('--test_size', type=float, default=0.2,
                       help='Proportion of data for testing')
    parser.add_argument('--val_size', type=float, default=0.1,
                       help='Proportion of training data for validation')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--remove_outliers', action='store_true', default=True,
                       help='Remove outliers from the dataset')
    
    # Model parameters
    parser.add_argument('--model_type', choices=['single', 'ensemble'], default='single',
                       help='Type of model to train')
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[512, 256, 128],
                       help='Hidden layer dimensions')
    parser.add_argument('--dropout_rate', type=float, default=0.3,
                       help='Dropout rate')
    parser.add_argument('--use_attention', action='store_true', default=True,
                       help='Use attention mechanism')
    parser.add_argument('--use_batch_norm', action='store_true', default=True,
                       help='Use batch normalization')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='Weight decay for regularization')
    parser.add_argument('--use_focal_loss', action='store_true', default=True,
                       help='Use focal loss for class imbalance')
    parser.add_argument('--patience', type=int, default=15,
                       help='Early stopping patience')
    
    # Analysis parameters
    parser.add_argument('--analyze_model', action='store_true', default=False,
                       help='Perform comprehensive model analysis')
    
    # System parameters
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use for training')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    
    # Evaluation parameters
    parser.add_argument('--model_path', type=str, default='models/best_model.pth',
                       help='Path to pre-trained model for evaluation')
    
    args = parser.parse_args()
    
    # Print configuration
    print(f"Configuration:")
    for arg, value in vars(args).items():
        print(f"  {arg}: {value}")
    print()
    
    # Execute based on mode
    if args.mode == 'train':
        model, preprocessor, results = train_model(args)
    elif args.mode == 'evaluate':
        results = evaluate_model(args)
    
    return results

if __name__ == "__main__":
    try:
        results = main()
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\nError: {e}")
        sys.exit(1)
