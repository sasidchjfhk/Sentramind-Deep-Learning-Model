import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.metrics import precision_recall_curve, average_precision_score
import time
import os
from tqdm import tqdm
import json
from collections import defaultdict

from malware_detector import MalwareDetectorNN, EnsembleMalwareDetector, FocalLoss, create_model
from data_preprocessor import MalwareDataPreprocessor

class EarlyStopping:
    """Early stopping to prevent overfitting"""
    
    def __init__(self, patience=10, min_delta=0.001, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_loss = None
        self.counter = 0
        self.best_weights = None
        
    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(model)
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.save_checkpoint(model)
        else:
            self.counter += 1
            
        if self.counter >= self.patience:
            if self.restore_best_weights:
                model.load_state_dict(self.best_weights)
            return True
        return False
    
    def save_checkpoint(self, model):
        self.best_weights = model.state_dict().copy()

class MalwareTrainer:
    """Comprehensive trainer for malware detection models"""
    
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.history = defaultdict(list)
        
    def train_epoch(self, train_loader, criterion, optimizer, epoch):
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1} [Train]')
        
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(self.device), target.to(self.device)
            
            optimizer.zero_grad()
            output = self.model(data)
            loss = criterion(output, target)
            loss.backward()
            
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100.*correct/total:.2f}%'
            })
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate_epoch(self, val_loader, criterion, epoch):
        """Validate for one epoch"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        all_predictions = []
        all_targets = []
        all_probabilities = []
        
        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f'Epoch {epoch+1} [Val]')
            
            for data, target in pbar:
                data, target = data.to(self.device), target.to(self.device)
                
                output = self.model(data)
                loss = criterion(output, target)
                
                running_loss += loss.item()
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
                
                # Store predictions for detailed metrics
                all_predictions.extend(predicted.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
                all_probabilities.extend(torch.softmax(output, dim=1).cpu().numpy())
                
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{100.*correct/total:.2f}%'
                })
        
        epoch_loss = running_loss / len(val_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc, all_predictions, all_targets, all_probabilities
    
    def train(self, train_loader, val_loader, num_epochs=100, learning_rate=0.001,
              weight_decay=1e-4, use_focal_loss=True, patience=15, save_dir='models'):
        """Complete training pipeline"""
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
        # Setup loss function
        if use_focal_loss:
            criterion = FocalLoss(alpha=1, gamma=2, num_classes=len(train_loader.dataset.labels.unique()) if hasattr(train_loader.dataset, 'labels') else 4)
        else:
            criterion = nn.CrossEntropyLoss()
        
        # Setup optimizer and scheduler
        optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
        
        # Early stopping
        early_stopping = EarlyStopping(patience=patience)
        
        print(f"Training on device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}")
        
        best_val_acc = 0.0
        start_time = time.time()
        
        for epoch in range(num_epochs):
            # Training
            train_loss, train_acc = self.train_epoch(train_loader, criterion, optimizer, epoch)
            
            # Validation
            val_loss, val_acc, val_preds, val_targets, val_probs = self.validate_epoch(val_loader, criterion, epoch)
            
            # Update learning rate
            scheduler.step(val_loss)
            
            # Store history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(optimizer.param_groups[0]['lr'])
            
            # Print epoch results
            print(f'Epoch {epoch+1}/{num_epochs}:')
            print(f'  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
            print(f'  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
            print(f'  Learning Rate: {optimizer.param_groups[0]["lr"]:.6f}')
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'val_loss': val_loss,
                }, os.path.join(save_dir, 'best_model.pth'))
                print(f'  New best model saved! Val Acc: {val_acc:.2f}%')
            
            # Early stopping
            if early_stopping(val_loss, self.model):
                print(f'Early stopping triggered after {epoch+1} epochs')
                break
            
            print('-' * 60)
        
        training_time = time.time() - start_time
        print(f'Training completed in {training_time:.2f} seconds')
        print(f'Best validation accuracy: {best_val_acc:.2f}%')
        
        # Save final model and training history
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'history': dict(self.history),
            'training_time': training_time,
            'best_val_acc': best_val_acc,
        }, os.path.join(save_dir, 'final_model.pth'))
        
        return self.history
    
    def evaluate(self, test_loader, class_names=None, save_dir='results'):
        """Comprehensive model evaluation"""
        os.makedirs(save_dir, exist_ok=True)
        
        self.model.eval()
        all_predictions = []
        all_targets = []
        all_probabilities = []
        
        with torch.no_grad():
            for data, target in tqdm(test_loader, desc='Evaluating'):
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                
                _, predicted = output.max(1)
                probabilities = torch.softmax(output, dim=1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        all_predictions = np.array(all_predictions)
        all_targets = np.array(all_targets)
        all_probabilities = np.array(all_probabilities)
        
        # Calculate metrics
        accuracy = (all_predictions == all_targets).mean()
        
        # Classification report
        if class_names is None:
            class_names = [f'Class_{i}' for i in range(len(np.unique(all_targets)))]
        # Ensure class_names is JSON-serializable list
        if not isinstance(class_names, list):
            try:
                class_names = list(class_names)
            except Exception:
                class_names = [str(c) for c in class_names]
        
        report = classification_report(all_targets, all_predictions, 
                                     target_names=class_names, output_dict=True)
        
        print("Classification Report:")
        print(classification_report(all_targets, all_predictions, target_names=class_names))
        
        # Confusion Matrix
        cm = confusion_matrix(all_targets, all_predictions)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
        # ROC Curves (for multi-class)
        if len(class_names) > 2:
            plt.figure(figsize=(12, 8))
            for i, class_name in enumerate(class_names):
                # One-vs-rest ROC
                y_true_binary = (all_targets == i).astype(int)
                y_score = all_probabilities[:, i]
                
                fpr, tpr, _ = roc_curve(y_true_binary, y_score)
                auc_score = roc_auc_score(y_true_binary, y_score)
                
                plt.plot(fpr, tpr, label=f'{class_name} (AUC = {auc_score:.3f})')
            
            plt.plot([0, 1], [0, 1], 'k--', label='Random')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('ROC Curves (One-vs-Rest)')
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, 'roc_curves.png'), dpi=300, bbox_inches='tight')
            plt.show()
        
        # Save detailed results
        results = {
            'accuracy': float(accuracy),
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'class_names': class_names
        }
        
        # Convert any numpy types to native Python for JSON serialization
        def _to_serializable(obj):
            if isinstance(obj, dict):
                return {k: _to_serializable(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_to_serializable(v) for v in obj]
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, (np.generic,)):
                return obj.item()
            return obj

        serializable_results = _to_serializable(results)
        
        with open(os.path.join(save_dir, 'evaluation_results.json'), 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        return results
    
    def plot_training_history(self, save_dir='results'):
        """Plot training history"""
        os.makedirs(save_dir, exist_ok=True)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss
        axes[0, 0].plot(self.history['train_loss'], label='Train Loss')
        axes[0, 0].plot(self.history['val_loss'], label='Validation Loss')
        axes[0, 0].set_title('Model Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Accuracy
        axes[0, 1].plot(self.history['train_acc'], label='Train Accuracy')
        axes[0, 1].plot(self.history['val_acc'], label='Validation Accuracy')
        axes[0, 1].set_title('Model Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy (%)')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Learning Rate
        axes[1, 0].plot(self.history['lr'])
        axes[1, 0].set_title('Learning Rate')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].set_yscale('log')
        axes[1, 0].grid(True)
        
        # Loss difference (overfitting indicator)
        loss_diff = np.array(self.history['val_loss']) - np.array(self.history['train_loss'])
        axes[1, 1].plot(loss_diff)
        axes[1, 1].set_title('Validation - Training Loss')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Loss Difference')
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'training_history.png'), dpi=300, bbox_inches='tight')
        plt.show()

def main():
    """Main training function"""
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Data preprocessing
    print("Loading and preprocessing data...")
    data_dir = "."
    preprocessor = MalwareDataPreprocessor(data_dir)
    
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.preprocess_data(
        test_size=0.2, val_size=0.1, remove_outliers=True
    )
    
    # Create data loaders
    train_loader, val_loader, test_loader = preprocessor.create_data_loaders(
        X_train, X_val, X_test, y_train, y_val, y_test, batch_size=32
    )
    
    # Get feature info
    feature_info = preprocessor.get_feature_importance_data()
    
    # Create model
    input_dim = X_train.shape[1]
    num_classes = len(np.unique(y_train))
    
    print(f"Input dimension: {input_dim}")
    print(f"Number of classes: {num_classes}")
    print(f"Class names: {feature_info['class_names']}")
    
    # Create and train model
    model = create_model(
        input_dim=input_dim,
        num_classes=num_classes,
        model_type='single',
        hidden_dims=[512, 256, 128],
        dropout_rate=0.3,
        use_attention=True
    )
    
    trainer = MalwareTrainer(model)
    
    # Train model
    print("Starting training...")
    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=100,
        learning_rate=0.001,
        weight_decay=1e-4,
        use_focal_loss=True,
        patience=15
    )
    
    # Plot training history
    trainer.plot_training_history()
    
    # Evaluate model
    print("Evaluating model...")
    results = trainer.evaluate(test_loader, class_names=feature_info['class_names'])
    
    print(f"Final Test Accuracy: {results['accuracy']:.4f}")

if __name__ == "__main__":
    main()
