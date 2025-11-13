#!/usr/bin/env python3
"""
Demo script for CIC-MalMem-2022 Malware Detection System
This script demonstrates the basic functionality with a quick training run.
"""

import torch
import numpy as np
import pandas as pd
from data_preprocessor import MalwareDataPreprocessor
from malware_detector import create_model
from trainer import MalwareTrainer

def run_demo():
    """Run a quick demo of the malware detection system"""
    
    print("🛡️  CIC-MalMem-2022 Malware Detection Demo")
    print("=" * 50)
    
    # Check if data files exist
    import os
    csv_files = [f for f in os.listdir('.') if f.endswith('.csv')]
    
    if not csv_files:
        print("❌ No CSV files found in current directory!")
        print("Please ensure you have the dataset files (Output1.csv, output2.csv, output3.csv)")
        return
    
    print(f"📁 Found {len(csv_files)} CSV files: {csv_files}")
    
    try:
        # 1. Data Preprocessing
        print("\n1️⃣  Loading and preprocessing data...")
        preprocessor = MalwareDataPreprocessor('.')
        
        X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.preprocess_data(
            test_size=0.2, val_size=0.1, remove_outliers=True
        )
        
        print(f"   ✅ Data loaded successfully!")
        print(f"   📊 Training samples: {len(X_train)}")
        print(f"   📊 Validation samples: {len(X_val)}")
        print(f"   📊 Test samples: {len(X_test)}")
        print(f"   📊 Features: {X_train.shape[1]}")
        
        # Create data loaders
        train_loader, val_loader, test_loader = preprocessor.create_data_loaders(
            X_train, X_val, X_test, y_train, y_val, y_test, batch_size=16
        )
        
        # Get dataset info
        feature_info = preprocessor.get_feature_importance_data()
        input_dim = X_train.shape[1]
        num_classes = len(np.unique(y_train))
        
        print(f"   🏷️  Classes: {feature_info['class_names']}")
        
        # 2. Model Creation
        print("\n2️⃣  Creating neural network model...")
        model = create_model(
            input_dim=input_dim,
            num_classes=num_classes,
            model_type='single',
            hidden_dims=[256, 128, 64],  # Smaller for demo
            dropout_rate=0.3,
            use_attention=True
        )
        
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"   ✅ Model created with {total_params:,} parameters")
        
        # 3. Quick Training
        print("\n3️⃣  Training model (quick demo - 10 epochs)...")
        trainer = MalwareTrainer(model)
        
        history = trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=10,  # Quick demo
            learning_rate=0.001,
            weight_decay=1e-4,
            use_focal_loss=True,
            patience=5,
            save_dir='demo_models'
        )
        
        print("   ✅ Training completed!")
        
        # 4. Evaluation
        print("\n4️⃣  Evaluating model...")
        results = trainer.evaluate(
            test_loader,
            class_names=feature_info['class_names'],
            save_dir='demo_results'
        )
        
        print(f"\n🎯 Demo Results:")
        print(f"   📈 Test Accuracy: {results['accuracy']:.4f}")
        print(f"   📈 Macro F1-Score: {results['classification_report']['macro avg']['f1-score']:.4f}")
        
        # 5. Feature Analysis (if attention is available)
        print("\n5️⃣  Analyzing feature importance...")
        if hasattr(model, 'get_feature_importance'):
            try:
                from model_analyzer import ModelAnalyzer
                analyzer = ModelAnalyzer(model, preprocessor)
                
                importance_df = analyzer.analyze_feature_importance(
                    test_loader, method='attention', top_k=10
                )
                
                print("   ✅ Feature importance analysis completed!")
                print(f"   🔍 Top 5 most important features:")
                for i, (_, row) in enumerate(importance_df.head(5).iterrows()):
                    print(f"      {i+1}. {row['feature']}: {row['importance']:.4f}")
                    
            except Exception as e:
                print(f"   ⚠️  Feature analysis failed: {e}")
        
        print("\n🎉 Demo completed successfully!")
        print("📁 Check 'demo_models' and 'demo_results' directories for outputs.")
        
        return model, preprocessor, results
        
    except Exception as e:
        print(f"\n❌ Demo failed with error: {e}")
        print("Please check your data files and try again.")
        return None, None, None

def quick_prediction_demo(model, preprocessor):
    """Demonstrate quick prediction on sample data"""
    
    if model is None or preprocessor is None:
        return
    
    print("\n6️⃣  Quick Prediction Demo...")
    
    # Load a small sample for prediction
    try:
        # Read first few rows from the first CSV file
        csv_files = [f for f in os.listdir('.') if f.endswith('.csv')]
        sample_df = pd.read_csv(csv_files[0]).head(3)
        
        # Extract features (remove filename column)
        sample_features = sample_df.drop('Filename', axis=1)
        
        # Preprocess
        sample_scaled = preprocessor.scaler.transform(sample_features)
        sample_tensor = torch.FloatTensor(sample_scaled)
        
        # Predict
        model.eval()
        with torch.no_grad():
            predictions = model(sample_tensor)
            probabilities = torch.softmax(predictions, dim=1)
            predicted_classes = predictions.argmax(dim=1)
        
        print("   🔮 Sample Predictions:")
        class_names = preprocessor.get_feature_importance_data()['class_names']
        
        for i in range(len(sample_tensor)):
            pred_class = class_names[predicted_classes[i]]
            confidence = probabilities[i].max().item()
            print(f"      Sample {i+1}: {pred_class} (confidence: {confidence:.3f})")
        
        print("   ✅ Prediction demo completed!")
        
    except Exception as e:
        print(f"   ⚠️  Prediction demo failed: {e}")

if __name__ == "__main__":
    # Run the demo
    model, preprocessor, results = run_demo()
    
    # Quick prediction demo
    if model is not None:
        quick_prediction_demo(model, preprocessor)
    
    print("\n" + "=" * 50)
    print("Demo finished! 🚀")
    print("To run full training: python main.py --mode train --epochs 100")
    print("=" * 50)
