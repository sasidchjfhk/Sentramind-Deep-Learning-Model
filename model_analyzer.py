import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
# Optional dependencies: SHAP and LIME (used only for advanced analysis)
try:
    import shap  # noqa: F401
except Exception:
    shap = None

try:
    import lime  # noqa: F401
    import lime.lime_tabular as lime_tabular  # noqa: F401
except Exception:
    lime = None
    lime_tabular = None
from tqdm import tqdm
import os

class ModelAnalyzer:
    """Comprehensive model analysis and interpretation tools"""
    
    def __init__(self, model, preprocessor, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.preprocessor = preprocessor
        self.feature_names = preprocessor.get_feature_importance_data()['feature_names']
        self.class_names = preprocessor.get_feature_importance_data()['class_names']
        
    def analyze_feature_importance(self, test_loader, method='attention', top_k=20):
        """Analyze feature importance using different methods"""
        
        if method == 'attention' and hasattr(self.model, 'get_feature_importance'):
            return self._analyze_attention_importance(test_loader, top_k)
        elif method == 'gradient':
            return self._analyze_gradient_importance(test_loader, top_k)
        elif method == 'permutation':
            return self._analyze_permutation_importance(test_loader, top_k)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def _analyze_attention_importance(self, test_loader, top_k):
        """Analyze feature importance using attention weights"""
        self.model.eval()
        
        all_importance_scores = []
        
        with torch.no_grad():
            for data, _ in test_loader:
                data = data.to(self.device)
                importance = self.model.get_feature_importance(data)
                if importance is not None:
                    all_importance_scores.append(importance.cpu().numpy())
        
        if not all_importance_scores:
            print("Model doesn't support attention-based feature importance")
            return None
        
        # Average importance across all batches
        avg_importance = np.mean(all_importance_scores, axis=0)
        
        # Create feature importance dataframe
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': avg_importance
        }).sort_values('importance', ascending=False)
        
        # Plot top features
        plt.figure(figsize=(12, 8))
        top_features = importance_df.head(top_k)
        sns.barplot(data=top_features, x='importance', y='feature')
        plt.title(f'Top {top_k} Features by Attention Importance')
        plt.xlabel('Attention Weight')
        plt.tight_layout()
        plt.show()
        
        return importance_df
    
    def _analyze_gradient_importance(self, test_loader, top_k):
        """Analyze feature importance using gradient-based methods"""
        self.model.eval()
        
        all_gradients = []
        
        for data, target in tqdm(test_loader, desc="Computing gradients"):
            data = data.to(self.device).requires_grad_(True)
            target = target.to(self.device)
            
            output = self.model(data)
            
            # Compute gradients for each class
            for class_idx in range(len(self.class_names)):
                class_output = output[:, class_idx].sum()
                class_output.backward(retain_graph=True)
                
                if data.grad is not None:
                    gradients = torch.abs(data.grad).mean(dim=0).cpu().numpy()
                    all_gradients.append(gradients)
                    data.grad.zero_()
        
        # Average gradients
        avg_gradients = np.mean(all_gradients, axis=0)
        
        # Create feature importance dataframe
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': avg_gradients
        }).sort_values('importance', ascending=False)
        
        # Plot top features
        plt.figure(figsize=(12, 8))
        top_features = importance_df.head(top_k)
        sns.barplot(data=top_features, x='importance', y='feature')
        plt.title(f'Top {top_k} Features by Gradient Importance')
        plt.xlabel('Average Gradient Magnitude')
        plt.tight_layout()
        plt.show()
        
        return importance_df
    
    def _analyze_permutation_importance(self, test_loader, top_k):
        """Analyze feature importance using permutation method"""
        self.model.eval()
        
        # Get baseline accuracy
        baseline_acc = self._get_accuracy(test_loader)
        
        importance_scores = []
        
        for feature_idx in tqdm(range(len(self.feature_names)), desc="Computing permutation importance"):
            # Permute feature and measure accuracy drop
            permuted_acc = self._get_accuracy_with_permuted_feature(test_loader, feature_idx)
            importance = baseline_acc - permuted_acc
            importance_scores.append(importance)
        
        # Create feature importance dataframe
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance_scores
        }).sort_values('importance', ascending=False)
        
        # Plot top features
        plt.figure(figsize=(12, 8))
        top_features = importance_df.head(top_k)
        sns.barplot(data=top_features, x='importance', y='feature')
        plt.title(f'Top {top_k} Features by Permutation Importance')
        plt.xlabel('Accuracy Drop')
        plt.tight_layout()
        plt.show()
        
        return importance_df
    
    def _get_accuracy(self, data_loader):
        """Get model accuracy on data loader"""
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in data_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        
        return correct / total
    
    def _get_accuracy_with_permuted_feature(self, data_loader, feature_idx):
        """Get accuracy with one feature permuted"""
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in data_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                # Permute the specified feature
                permuted_data = data.clone()
                permuted_data[:, feature_idx] = permuted_data[torch.randperm(permuted_data.size(0)), feature_idx]
                
                output = self.model(permuted_data)
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        
        return correct / total
    
    def visualize_embeddings(self, test_loader, method='tsne', save_path=None):
        """Visualize learned embeddings using dimensionality reduction"""
        
        # Extract features from the model
        features, labels = self._extract_features(test_loader)
        
        if method == 'tsne':
            reducer = TSNE(n_components=2, random_state=42, perplexity=30)
            embeddings = reducer.fit_transform(features)
        elif method == 'pca':
            reducer = PCA(n_components=2, random_state=42)
            embeddings = reducer.fit_transform(features)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Create interactive plot
        fig = px.scatter(
            x=embeddings[:, 0], 
            y=embeddings[:, 1],
            color=[self.class_names[label] for label in labels],
            title=f'{method.upper()} Visualization of Learned Features',
            labels={'x': f'{method.upper()} 1', 'y': f'{method.upper()} 2'}
        )
        
        fig.update_traces(marker=dict(size=8, opacity=0.7))
        fig.update_layout(width=800, height=600)
        
        if save_path:
            fig.write_html(save_path)
        
        fig.show()
        
        return embeddings
    
    def _extract_features(self, data_loader):
        """Extract features from the penultimate layer"""
        self.model.eval()
        
        features = []
        labels = []
        
        # Hook to extract features from penultimate layer
        def hook_fn(module, input, output):
            features.append(output.detach().cpu().numpy())
        
        # Register hook on the last hidden layer
        if hasattr(self.model, 'hidden_layers'):
            hook = self.model.hidden_layers[-2].register_forward_hook(hook_fn)
        else:
            # For ensemble models, use the first model
            hook = self.model.models[0].hidden_layers[-2].register_forward_hook(hook_fn)
        
        with torch.no_grad():
            for data, target in data_loader:
                data, target = data.to(self.device), target.to(self.device)
                _ = self.model(data)
                labels.extend(target.cpu().numpy())
        
        hook.remove()
        
        # Concatenate all features
        features = np.concatenate(features, axis=0)
        labels = np.array(labels)
        
        return features, labels
    
    def analyze_model_confidence(self, test_loader, save_path=None):
        """Analyze model prediction confidence"""
        self.model.eval()
        
        all_confidences = []
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                
                probabilities = torch.softmax(output, dim=1)
                confidences, predictions = probabilities.max(dim=1)
                
                all_confidences.extend(confidences.cpu().numpy())
                all_predictions.extend(predictions.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
        
        # Create confidence analysis
        confidence_df = pd.DataFrame({
            'confidence': all_confidences,
            'prediction': [self.class_names[pred] for pred in all_predictions],
            'target': [self.class_names[target] for target in all_targets],
            'correct': np.array(all_predictions) == np.array(all_targets)
        })
        
        # Plot confidence distribution
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Overall confidence distribution
        axes[0, 0].hist(all_confidences, bins=50, alpha=0.7, edgecolor='black')
        axes[0, 0].set_title('Overall Confidence Distribution')
        axes[0, 0].set_xlabel('Confidence')
        axes[0, 0].set_ylabel('Frequency')
        
        # Confidence by correctness
        correct_conf = confidence_df[confidence_df['correct']]['confidence']
        incorrect_conf = confidence_df[~confidence_df['correct']]['confidence']
        
        axes[0, 1].hist([correct_conf, incorrect_conf], bins=30, alpha=0.7, 
                       label=['Correct', 'Incorrect'], edgecolor='black')
        axes[0, 1].set_title('Confidence by Prediction Correctness')
        axes[0, 1].set_xlabel('Confidence')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].legend()
        
        # Confidence by class
        sns.boxplot(data=confidence_df, x='prediction', y='confidence', ax=axes[1, 0])
        axes[1, 0].set_title('Confidence by Predicted Class')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Calibration plot
        bin_boundaries = np.linspace(0, 1, 11)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        accuracies = []
        confidences_binned = []
        
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (all_confidences > bin_lower) & (all_confidences <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = (np.array(all_predictions)[in_bin] == np.array(all_targets)[in_bin]).mean()
                avg_confidence_in_bin = np.array(all_confidences)[in_bin].mean()
                accuracies.append(accuracy_in_bin)
                confidences_binned.append(avg_confidence_in_bin)
        
        axes[1, 1].plot([0, 1], [0, 1], 'k--', label='Perfect Calibration')
        axes[1, 1].plot(confidences_binned, accuracies, 'o-', label='Model')
        axes[1, 1].set_title('Calibration Plot')
        axes[1, 1].set_xlabel('Mean Predicted Probability')
        axes[1, 1].set_ylabel('Fraction of Positives')
        axes[1, 1].legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
        
        return confidence_df
    
    def generate_adversarial_examples(self, test_loader, epsilon=0.1, num_examples=10):
        """Generate adversarial examples using FGSM attack"""
        self.model.eval()
        
        adversarial_examples = []
        
        for i, (data, target) in enumerate(test_loader):
            if i >= num_examples:
                break
                
            data, target = data.to(self.device), target.to(self.device)
            data.requires_grad_(True)
            
            # Forward pass
            output = self.model(data)
            loss = torch.nn.functional.cross_entropy(output, target)
            
            # Backward pass
            self.model.zero_grad()
            loss.backward()
            
            # Generate adversarial example
            data_grad = data.grad.data
            perturbed_data = data + epsilon * data_grad.sign()
            
            # Test adversarial example
            with torch.no_grad():
                adv_output = self.model(perturbed_data)
                _, original_pred = output.max(1)
                _, adv_pred = adv_output.max(1)
                
                adversarial_examples.append({
                    'original_data': data.cpu().numpy(),
                    'adversarial_data': perturbed_data.cpu().numpy(),
                    'original_pred': original_pred.cpu().numpy(),
                    'adversarial_pred': adv_pred.cpu().numpy(),
                    'target': target.cpu().numpy(),
                    'success': (original_pred != adv_pred).cpu().numpy()
                })
        
        return adversarial_examples
    
    def create_comprehensive_report(self, test_loader, save_dir='analysis_results'):
        """Create a comprehensive analysis report"""
        os.makedirs(save_dir, exist_ok=True)
        
        print("Generating comprehensive model analysis report...")
        
        # Feature importance analysis
        print("1. Analyzing feature importance...")
        try:
            attention_importance = self.analyze_feature_importance(test_loader, method='attention')
            if attention_importance is not None:
                attention_importance.to_csv(os.path.join(save_dir, 'attention_importance.csv'), index=False)
        except Exception as e:
            print(f"Attention importance analysis failed: {e}")
        
        try:
            gradient_importance = self.analyze_feature_importance(test_loader, method='gradient')
            gradient_importance.to_csv(os.path.join(save_dir, 'gradient_importance.csv'), index=False)
        except Exception as e:
            print(f"Gradient importance analysis failed: {e}")
        
        # Embedding visualization
        print("2. Visualizing embeddings...")
        try:
            tsne_embeddings = self.visualize_embeddings(
                test_loader, method='tsne', 
                save_path=os.path.join(save_dir, 'tsne_embeddings.html')
            )
            np.save(os.path.join(save_dir, 'tsne_embeddings.npy'), tsne_embeddings)
        except Exception as e:
            print(f"t-SNE visualization failed: {e}")
        
        try:
            pca_embeddings = self.visualize_embeddings(
                test_loader, method='pca',
                save_path=os.path.join(save_dir, 'pca_embeddings.html')
            )
            np.save(os.path.join(save_dir, 'pca_embeddings.npy'), pca_embeddings)
        except Exception as e:
            print(f"PCA visualization failed: {e}")
        
        # Confidence analysis
        print("3. Analyzing model confidence...")
        try:
            confidence_df = self.analyze_model_confidence(
                test_loader, 
                save_path=os.path.join(save_dir, 'confidence_analysis.png')
            )
            confidence_df.to_csv(os.path.join(save_dir, 'confidence_analysis.csv'), index=False)
        except Exception as e:
            print(f"Confidence analysis failed: {e}")
        
        # Adversarial examples
        print("4. Generating adversarial examples...")
        try:
            adversarial_examples = self.generate_adversarial_examples(test_loader)
            np.save(os.path.join(save_dir, 'adversarial_examples.npy'), adversarial_examples)
        except Exception as e:
            print(f"Adversarial example generation failed: {e}")
        
        print(f"Analysis complete! Results saved to {save_dir}")

def main():
    """Example usage of ModelAnalyzer"""
    # This would typically be called after training
    pass

if __name__ == "__main__":
    main()
