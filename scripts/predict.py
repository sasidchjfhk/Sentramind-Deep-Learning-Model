#!/usr/bin/env python
"""
Inference script for IDS model.

This script loads a trained model and runs inference on new data.
It can be used for batch prediction or as part of a serving system.
"""

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ids_pipeline.config import load_config
from ids_pipeline.data import TabularPreprocessor
from ids_pipeline.explainability import ModelExplainer
from ids_pipeline.utils import get_device


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Run inference with trained IDS model")
    parser.add_argument("--model", type=str, required=True, help="Path to saved model checkpoint")
    parser.add_argument("--data", type=str, required=True, help="Path to CSV file with flow data")
    parser.add_argument("--output", type=str, default="predictions.csv", help="Path to output CSV file")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size for inference")
    parser.add_argument("--device", type=str, default="cuda", help="Device to run inference on (cuda or cpu)")
    parser.add_argument("--threshold", type=float, default=0.5, help="Threshold for binary classification")
    parser.add_argument("--explain", action="store_true", help="Generate explanations for predictions")
    parser.add_argument("--top-k", type=int, default=10, help="Number of top features to include in explanations")
    return parser.parse_args()


def load_model(model_path: str, device: torch.device) -> Dict:
    """
    Load trained model from checkpoint.
    
    Args:
        model_path: Path to model checkpoint
        device: Device to load model onto
        
    Returns:
        Dict containing model, config, and other artifacts
    """
    # Load model checkpoint (handle PyTorch 2.6+ weights_only security change)
    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    except Exception as e:
        print(f"Warning: Failed to load with weights_only=False: {e}")
        # Fallback for older PyTorch versions
        checkpoint = torch.load(model_path, map_location=device)
    
    if "model_state_dict" in checkpoint:
        model_state = checkpoint["model_state_dict"]
        config = checkpoint.get("config")
    else:
        model_state = checkpoint
        config = None
        
    # Try to infer the model architecture
    # First see if we can load the config
    if config is None:
        config_path = os.path.join(os.path.dirname(model_path), "config.yaml")
        if os.path.exists(config_path):
            config = load_config(config_path)
        else:
            # Look for config in parent directory
            parent_dir = os.path.dirname(os.path.dirname(model_path))
            config_path = os.path.join(parent_dir, "config.yaml")
            if os.path.exists(config_path):
                config = load_config(config_path)
                
    # If we still don't have a config, try to infer from model state
    if config is None:
        # TODO: Implement model architecture inference from state_dict keys
        raise ValueError(
            "Could not determine model architecture. "
            "Please provide a config file alongside the model checkpoint."
        )
    
    # We need to determine the correct input dimension from the model state
    # Look for the first layer's weight to infer input dimension
    input_dim = None
    for key, param in model_state.items():
        if "tabular_branch" in key and "weight" in key and len(param.shape) == 2:
            input_dim = param.shape[1]  # Input dimension is the second dimension
            break
    
    if input_dim is None:
        raise ValueError("Could not determine input dimension from model state")
    
    # Import appropriate model class based on config
    if hasattr(config.model, "tabnet") and config.model.tabnet.enabled:
        from ids_pipeline.advanced_models import AdvancedIDSModel
        model = AdvancedIDSModel(
            tabular_dim=input_dim,
            model_cfg=config.model,
        )
    else:
        from ids_pipeline.models import IDSModel
        model = IDSModel(
            tabular_dim=input_dim,
            model_cfg=config.model,
        )
    
    model.load_state_dict(model_state, strict=False)
    model.to(device)
    model.eval()
    
    return {
        "model": model,
        "config": config,
    }


def predict(
    model,
    data: Union[np.ndarray, pd.DataFrame],
    preprocessor: Optional[TabularPreprocessor] = None,
    batch_size: int = 128,
    device: torch.device = None,
) -> Dict[str, np.ndarray]:
    """
    Run inference on input data.
    
    Args:
        model: PyTorch model
        data: Input data as numpy array or DataFrame
        preprocessor: Optional TabularPreprocessor for feature engineering
        batch_size: Batch size for inference
        device: Device to run inference on
        
    Returns:
        Dict containing predictions
    """
    # Preprocess data if needed
    if isinstance(data, pd.DataFrame) and preprocessor is not None:
        features = preprocessor.transform(data)
    elif isinstance(data, pd.DataFrame):
        # Just use numeric columns as features
        features = data.select_dtypes(include=["number"]).values.astype("float32")
    else:
        features = data
    
    # Create dataloader
    tensor_data = torch.tensor(features, dtype=torch.float32)
    dataset = TensorDataset(tensor_data)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    # Run inference
    all_preds = {}
    with torch.no_grad():
        for batch in dataloader:
            inputs = batch[0].to(device)
            outputs = model(features=inputs)
            
            # Process each type of output
            for key, logits in outputs.items():
                if key == "binary":
                    probs = torch.sigmoid(logits.squeeze(-1)).cpu().numpy()
                    if key not in all_preds:
                        all_preds[key] = []
                    all_preds[key].append(probs)
                    
                elif key == "multiclass":
                    probs = torch.softmax(logits, dim=1).cpu().numpy()
                    preds = logits.argmax(dim=1).cpu().numpy()
                    
                    if key + "_probs" not in all_preds:
                        all_preds[key + "_probs"] = []
                    all_preds[key + "_probs"].append(probs)
                    
                    if key + "_preds" not in all_preds:
                        all_preds[key + "_preds"] = []
                    all_preds[key + "_preds"].append(preds)
                    
                else:
                    # Handle auxiliary heads
                    if key + "_logits" not in all_preds:
                        all_preds[key + "_logits"] = []
                    all_preds[key + "_logits"].append(logits.cpu().numpy())
    
    # Concatenate results
    results = {}
    for key, preds_list in all_preds.items():
        results[key] = np.concatenate(preds_list, axis=0)
    
    return results


def main() -> None:
    """Main entry point for prediction."""
    args = parse_args()
    
    # Set device
    device = get_device(args.device)
    print(f"Using device: {device}")
    
    # Load model and config
    print(f"Loading model from {args.model}")
    model_dict = load_model(args.model, device)
    model = model_dict["model"]
    config = model_dict["config"]
    
    # Load data
    print(f"Loading data from {args.data}")
    df = pd.read_csv(args.data)
    print(f"Loaded {len(df)} samples")
    
    # Prepare preprocessor
    preprocessor = TabularPreprocessor(config.data)
    
    # If we have a training data path in the config, fit the preprocessor
    if hasattr(config, "data") and hasattr(config.data, "train_csv") and os.path.exists(config.data.train_csv):
        train_df = pd.read_csv(config.data.train_csv)
        print(f"Fitting preprocessor on {len(train_df)} training samples")
        preprocessor.fit(train_df)
    else:
        # Just fit on the input data (not ideal but better than nothing)
        print("Fitting preprocessor on input data")
        preprocessor.fit(df)
    
    # Run prediction
    print("Running inference...")
    predictions = predict(model, df, preprocessor, args.batch_size, device)
    
    # Process predictions
    output_df = df.copy()
    
    # Add binary predictions
    if "binary" in predictions:
        binary_probs = predictions["binary"]
        output_df["attack_probability"] = binary_probs
        output_df["is_attack"] = (binary_probs > args.threshold).astype(int)
    
    # Add multiclass predictions
    if "multiclass_probs" in predictions:
        multiclass_preds = predictions["multiclass_preds"]
        
        # Try to map class indices to labels
        class_labels = None
        if hasattr(config, "extra") and "classes" in config.extra:
            class_labels = config.extra["classes"]
        
        if class_labels:
            output_df["attack_type"] = [class_labels[idx] for idx in multiclass_preds]
        else:
            output_df["attack_type_idx"] = multiclass_preds
        
        # Add top probabilities
        probs = predictions["multiclass_probs"]
        for i in range(min(3, probs.shape[1])):
            output_df[f"class_{i}_prob"] = probs[:, i]
    
    # Save predictions
    print(f"Saving predictions to {args.output}")
    output_df.to_csv(args.output, index=False)
    
    # Generate explanations if requested
    if args.explain and "binary" in predictions:
        try:
            import matplotlib.pyplot as plt
            from ids_pipeline.explainability import ModelExplainer
            
            print("Generating explanations...")
            
            # Get feature names
            feature_names = preprocessor.feature_cols_ if hasattr(preprocessor, "feature_cols_") else None
            if not feature_names:
                feature_names = df.select_dtypes(include=["number"]).columns.tolist()
                
            # Create explainer
            explainer = ModelExplainer(
                model=model,
                feature_names=feature_names,
                device=device,
            )
            
            # Get a sample of data for background
            background_data = preprocessor.transform(df.head(100))
            
            # Initialize explainer
            explainer.initialize_explainer(
                background_data=background_data,
                head="binary",
                algorithm="permutation",
            )
            
            # Select samples for explanation
            if "binary" in predictions:
                # Find some interesting examples (near threshold and extremes)
                probs = predictions["binary"]
                # Get indices of samples near the threshold, some confident positives and some confident negatives
                near_threshold_idx = np.argsort(np.abs(probs - args.threshold))[:5]
                confident_pos_idx = np.argsort(-probs)[:5]
                confident_neg_idx = np.argsort(probs)[:5]
                
                indices_to_explain = np.concatenate([near_threshold_idx, confident_pos_idx, confident_neg_idx])
                unique_indices = np.unique(indices_to_explain)[:10]  # Limit to 10 explanations
                
                # Generate explanations
                explanations_dir = os.path.join(os.path.dirname(args.output), "explanations")
                os.makedirs(explanations_dir, exist_ok=True)
                
                for i, idx in enumerate(unique_indices):
                    sample = preprocessor.transform(df.iloc[[idx]])
                    
                    # Get explanation
                    shap_values = explainer.explain_instance(
                        sample,
                        head="binary",
                    )
                    
                    # Create visualization
                    plt.figure(figsize=(10, 6))
                    fig = explainer.visualize_feature_importance(
                        shap_values,
                        plot_type="waterfall",
                        max_features=args.top_k,
                        title=f"Sample {idx}: Probability {probs[idx]:.4f}",
                        save_path=os.path.join(explanations_dir, f"explanation_{i}_sample_{idx}.png")
                    )
                    plt.close()
                    
                    # Generate text explanation
                    explanation_text = explainer.generate_explanation_text(
                        shap_values,
                        top_n=args.top_k,
                        prediction="ATTACK" if probs[idx] > args.threshold else "BENIGN",
                        threshold=args.threshold,
                    )
                    
                    with open(os.path.join(explanations_dir, f"explanation_{i}_sample_{idx}.txt"), "w") as f:
                        f.write(explanation_text)
                
                print(f"Generated explanations in {explanations_dir}")
        except Exception as e:
            print(f"Error generating explanations: {str(e)}")
    
    print("Done.")


if __name__ == "__main__":
    main()
