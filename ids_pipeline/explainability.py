"""
Explainability tools for IDS models.

This module implements:
1. SHAP value computation for feature importance
2. Attention visualization for temporal and cross-modal attention
3. Prediction explanation generation
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler


class ModelExplainer:
    """
    Model explainer using SHAP values.
    
    This class wraps a PyTorch model and provides explainability features
    using SHAP (SHapley Additive exPlanations) values.
    """
    
    def __init__(
        self,
        model: nn.Module,
        feature_names: List[str],
        preprocessor: Optional[StandardScaler] = None,
        device: Optional[torch.device] = None,
    ):
        """
        Initialize the explainer.
        
        Args:
            model: PyTorch model to explain
            feature_names: Names of input features
            preprocessor: Optional preprocessor for inverse transformations
            device: Device to run the model on
        """
        self.model = model
        self.feature_names = feature_names
        self.preprocessor = preprocessor
        self.device = device or torch.device("cpu")
        
        # Move model to device and set eval mode
        self.model.to(self.device)
        self.model.eval()
        
        # SHAP explainer - initialized later
        self._explainer = None
        
    def initialize_explainer(
        self,
        background_data: np.ndarray,
        head: str = "binary",
        algorithm: str = "permutation",
    ) -> None:
        """
        Initialize the SHAP explainer.
        
        Args:
            background_data: Background data for SHAP (numpy array)
            head: Which prediction head to explain ('binary' or 'multiclass')
            algorithm: SHAP algorithm to use ('permutation' or 'kernel')
        """
        # Define the model wrapper function that returns the output of the specific head
        def model_wrapper(x):
            with torch.no_grad():
                inputs = torch.FloatTensor(x).to(self.device)
                outputs = self.model(features=inputs)
                
                if head == "binary":
                    logits = outputs["binary"].squeeze(-1).cpu().numpy()
                    return 1 / (1 + np.exp(-logits))  # Sigmoid
                elif head == "multiclass":
                    logits = outputs["multiclass"].cpu().numpy()
                    return logits
                else:
                    raise ValueError(f"Unknown head: {head}")
        
        # Convert background data to numpy if it's a torch tensor
        if isinstance(background_data, torch.Tensor):
            background_data = background_data.cpu().numpy()
            
        # Create the explainer
        if algorithm == "permutation":
            self._explainer = shap.PermutationExplainer(
                model_wrapper,
                background_data,
                feature_names=self.feature_names,
            )
        elif algorithm == "kernel":
            self._explainer = shap.KernelExplainer(
                model_wrapper,
                background_data,
                feature_names=self.feature_names,
            )
        else:
            raise ValueError(f"Unknown SHAP algorithm: {algorithm}")
        
        print(f"Initialized {algorithm} SHAP explainer for {head} head")
            
    def explain_instance(
        self,
        instance: Union[np.ndarray, torch.Tensor],
        head: str = "binary",
        class_index: Optional[int] = None,
        n_samples: int = 100,
    ) -> shap.Explanation:
        """
        Explain a single prediction.
        
        Args:
            instance: Single sample to explain
            head: Which prediction head to explain
            class_index: For multiclass, which class to explain
            n_samples: Number of samples for SHAP approximation
            
        Returns:
            SHAP explanation object
        """
        if self._explainer is None:
            raise RuntimeError("Explainer not initialized. Call initialize_explainer first.")
        
        # Convert to numpy if needed
        if isinstance(instance, torch.Tensor):
            instance = instance.cpu().numpy()
        
        # Add batch dimension if needed
        if len(instance.shape) == 1:
            instance = instance.reshape(1, -1)
            
        # Get SHAP values (many SHAP versions do not accept n_samples here,
        # so we rely on the explainer's internal defaults).
        shap_values = self._explainer(instance)
        
        # For multiclass, select the specified class
        if head == "multiclass" and class_index is not None:
            shap_values = shap_values[:, :, class_index]
            
        return shap_values
    
    def explain_batch(
        self,
        batch: Union[np.ndarray, torch.Tensor],
        head: str = "binary",
        class_indices: Optional[List[int]] = None,
        n_samples: int = 100,
    ) -> List[shap.Explanation]:
        """
        Explain a batch of predictions.
        
        Args:
            batch: Batch of samples to explain
            head: Which prediction head to explain
            class_indices: For multiclass, which classes to explain
            n_samples: Number of samples for SHAP approximation
            
        Returns:
            List of SHAP explanation objects
        """
        if self._explainer is None:
            raise RuntimeError("Explainer not initialized. Call initialize_explainer first.")
        
        # Convert to numpy if needed
        if isinstance(batch, torch.Tensor):
            batch = batch.cpu().numpy()
            
        # Get SHAP values (without passing n_samples to keep compatibility
        # with multiple SHAP versions).
        shap_values = self._explainer(batch)
        
        # For multiclass, select the specified classes if provided
        if head == "multiclass" and class_indices is not None:
            return [shap_values[:, :, idx] for idx in class_indices]
        
        return shap_values
    
    def visualize_feature_importance(
        self,
        shap_values: shap.Explanation,
        plot_type: str = "bar",
        max_features: int = 20,
        title: Optional[str] = None,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Visualize feature importance using SHAP values.
        
        Args:
            shap_values: SHAP explanation object
            plot_type: Type of plot ('bar', 'beeswarm', or 'waterfall')
            max_features: Maximum number of features to show
            title: Optional title for the plot
            save_path: Optional path to save the figure
            
        Returns:
            Matplotlib figure object
        """
        plt.figure(figsize=(12, 8))
        
        if plot_type == "bar":
            shap.plots.bar(shap_values, max_display=max_features, show=False)
        elif plot_type == "beeswarm":
            shap.plots.beeswarm(shap_values, max_display=max_features, show=False)
        elif plot_type == "waterfall":
            if shap_values.shape[0] > 1:
                print("Warning: Waterfall plot only supports single instances. Using first instance.")
            shap.plots.waterfall(shap_values[0], max_display=max_features, show=False)
        else:
            raise ValueError(f"Unknown plot type: {plot_type}")
        
        if title:
            plt.title(title, fontsize=14)
            
        if save_path:
            plt.savefig(save_path, bbox_inches="tight", dpi=300)
            
        return plt.gcf()
    
    def get_top_features(
        self,
        shap_values: shap.Explanation,
        instance_idx: int = 0,
        top_n: int = 10,
        abs_values: bool = True,
    ) -> pd.DataFrame:
        """
        Get top N most important features for a prediction.
        
        Args:
            shap_values: SHAP explanation object
            instance_idx: Index of the instance to explain
            top_n: Number of top features to return
            abs_values: Whether to sort by absolute SHAP values
            
        Returns:
            DataFrame with feature names and SHAP values
        """
        # Extract values for the specified instance
        instance_values = shap_values[instance_idx].values
        
        # Create dataframe
        feature_df = pd.DataFrame({
            "Feature": self.feature_names,
            "SHAP Value": instance_values,
            "Abs Value": np.abs(instance_values),
        })
        
        # Sort by absolute or raw SHAP values
        if abs_values:
            feature_df = feature_df.sort_values("Abs Value", ascending=False)
        else:
            feature_df = feature_df.sort_values("SHAP Value", ascending=False)
            
        return feature_df.head(top_n)
    
    def generate_explanation_text(
        self,
        shap_values: shap.Explanation,
        instance_idx: int = 0,
        top_n: int = 5,
        prediction: Optional[Union[str, int]] = None,
        threshold: Optional[float] = None,
    ) -> str:
        """
        Generate human-readable explanation text for a prediction.
        
        Args:
            shap_values: SHAP explanation object
            instance_idx: Index of the instance to explain
            top_n: Number of top features to include in explanation
            prediction: Prediction label or class index
            threshold: Threshold value for binary classification
            
        Returns:
            Explanation text
        """
        # Get top features
        top_features = self.get_top_features(shap_values, instance_idx, top_n, abs_values=True)
        
        # Build explanation
        if prediction is not None:
            if isinstance(prediction, str):
                explanation = f"Predicted class: {prediction}\n\n"
            else:
                explanation = f"Predicted class index: {prediction}\n\n"
        else:
            explanation = "Prediction explanation:\n\n"
            
        explanation += "Top contributing features:\n"
        
        for _, row in top_features.iterrows():
            feature = row["Feature"]
            shap_value = row["SHAP Value"]
            
            if shap_value > 0:
                explanation += f"- {feature}: Increased likelihood by {shap_value:.4f}\n"
            else:
                explanation += f"- {feature}: Decreased likelihood by {abs(shap_value):.4f}\n"
        
        if threshold is not None:
            explanation += f"\nDecision threshold: {threshold:.4f}"
            
        return explanation


def extract_and_visualize_attention(
    model: nn.Module,
    batch: torch.Tensor,
    attention_type: str = "tabnet",
    class_idx: Optional[int] = None,
    save_path: Optional[str] = None,
) -> Optional[plt.Figure]:
    """
    Extract and visualize attention weights from the model.
    
    Args:
        model: PyTorch model with attention mechanisms
        batch: Input batch
        attention_type: Type of attention to visualize
        class_idx: Class index for multiclass models
        save_path: Path to save the visualization
        
    Returns:
        Matplotlib figure or None
    """
    model.eval()
    
    # Handle different model architectures
    if attention_type == "tabnet":
        # Check if model has TabNet feature masks
        if hasattr(model, "get_feature_importance"):
            # Get feature masks
            with torch.no_grad():
                _ = model(features=batch)  # Forward pass to get attention
                attention_masks = model.get_feature_importance()
                
            if attention_masks is not None:
                # Visualize masks
                plt.figure(figsize=(10, 6))
                sns.heatmap(
                    attention_masks.cpu().numpy(),
                    cmap="viridis",
                    yticklabels=False,
                )
                plt.title("TabNet Feature Attention")
                plt.xlabel("Features")
                plt.ylabel("Decision Steps")
                
                if save_path:
                    plt.savefig(save_path, bbox_inches="tight", dpi=300)
                
                return plt.gcf()
            else:
                print("No attention masks found in the model")
                return None
        else:
            print("Model doesn't have TabNet feature importance method")
            return None
            
    elif attention_type == "cross_modal":
        # This would require custom implementation based on specific model architecture
        print("Cross-modal attention visualization not implemented")
        return None
        
    else:
        print(f"Unknown attention type: {attention_type}")
        return None
