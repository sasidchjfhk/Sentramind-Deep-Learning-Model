from __future__ import annotations

import json
import os
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.cuda.amp import GradScaler, autocast
from torch.optim.swa_utils import AveragedModel, SWALR

from .config import Config, load_config
from .data import LabelInfo, prepare_dataloaders
from .losses import FocalLossBinary, LabelSmoothingCrossEntropy, make_class_weights
from .metrics import classification_metrics_binary, classification_metrics_multiclass
from .models import IDSModel
from .advanced_models import AdvancedIDSModel, TabNetBackbone
from .utils import experiment_dir, get_device, mixup, set_random_seed
from .explainability import ModelExplainer, extract_and_visualize_attention


def _compute_class_counts(train_loader) -> torch.Tensor:
    counts = None
    num_classes = None
    for batch in train_loader:
        y = batch["y_multiclass"]
        if counts is None:
            # Get the actual number of classes from the data loader
            # Assume labels are consecutive integers from 0 to num_classes-1
            num_classes = int(y.max().item()) + 1
            counts = torch.zeros(num_classes, dtype=torch.long)
        # Only add counts for valid indices
        valid_mask = (y >= 0) & (y < num_classes)
        valid_y = y[valid_mask]
        if len(valid_y) > 0:
            counts.index_add_(0, valid_y, torch.ones_like(valid_y, dtype=torch.long))
    if counts is None:
        return torch.tensor([])
    return counts


def _build_model_and_optim(
    config: Config,
    input_dim: int,
    num_classes: int,
    class_counts: torch.Tensor,
    feature_names: Optional[List[str]] = None,
) -> Tuple[nn.Module, optim.Optimizer, Dict[str, nn.Module], Optional[ModelExplainer]]:
    device = get_device(config.training.device)
    
    # Choose model architecture based on config
    if config.model.tabnet.enabled or config.model.tcn.enabled or config.model.use_cross_attention:
        print("Using advanced model architecture")
        model = AdvancedIDSModel(tabular_dim=input_dim, model_cfg=config.model)
    else:
        print("Using standard model architecture")
        model = IDSModel(tabular_dim=input_dim, model_cfg=config.model)
    
    # Load pre-trained weights if available
    if hasattr(config.pretraining, "pretrained_path") and config.pretraining.pretrained_path:
        pretrained_path = config.pretraining.pretrained_path
        if os.path.exists(pretrained_path):
            print(f"Loading pre-trained weights from {pretrained_path}")
            checkpoint = torch.load(pretrained_path, map_location=device)
            
            # Check what's in the checkpoint
            if "feature_extractor" in checkpoint:
                # This is from our contrastive pre-training
                if isinstance(model, AdvancedIDSModel) and model.tabular_branch is not None:
                    if isinstance(model.tabular_branch, TabNetBackbone):
                        print("Loading pre-trained TabNet weights")
                        model.tabular_branch.encoder.load_state_dict(checkpoint["feature_extractor"])
                    else:
                        print("Loading pre-trained tabular backbone weights")
                        model.tabular_branch.load_state_dict(checkpoint["feature_extractor"])
                elif hasattr(model, "tabular_branch") and model.tabular_branch is not None:
                    print("Loading pre-trained tabular backbone weights")
                    model.tabular_branch.net.load_state_dict(checkpoint["feature_extractor"])
            elif "model_state_dict" in checkpoint:
                # This is from a full model training
                print("Loading full model weights")
                model.load_state_dict(checkpoint["model_state_dict"], strict=False)
            else:
                print("Unknown checkpoint format, loading as-is")
                model.load_state_dict(checkpoint, strict=False)
        else:
            print(f"Warning: Pre-trained model path not found: {pretrained_path}")
            
    model.to(device)

    if config.training.optimizer.lower() == "sgd":
        optimizer = optim.SGD(
            model.parameters(),
            lr=config.training.lr,
            momentum=0.9,
            weight_decay=config.training.weight_decay,
        )
    else:
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config.training.lr,
            weight_decay=config.training.weight_decay,
        )

    losses: Dict[str, nn.Module] = {}

    if config.model.use_binary_head:
        if config.training.focal_loss_gamma > 0:
            losses["binary"] = FocalLossBinary(
                alpha=config.training.focal_loss_alpha,
                gamma=config.training.focal_loss_gamma,
            )
        else:
            losses["binary"] = nn.BCEWithLogitsLoss()

    if config.model.use_multiclass_head:
        if config.training.label_smoothing > 0:
            ce = LabelSmoothingCrossEntropy(config.training.label_smoothing)
        else:
            ce = nn.CrossEntropyLoss()
        if class_counts.numel() > 0:
            weights = make_class_weights(class_counts, config.training.class_weight_power)
            if weights is not None:
                ce.weight = weights.to(device)
        losses["multiclass"] = ce

    # Initialize explainer if feature names are provided
    explainer = None
    if feature_names is not None and len(feature_names) == input_dim:
        print("Initializing model explainer")
        explainer = ModelExplainer(
            model=model,
            feature_names=feature_names,
            device=device,
        )
        
    return model, optimizer, losses, explainer


def _train_one_epoch(
    model: nn.Module,
    optimizer: optim.Optimizer,
    losses: Dict[str, nn.Module],
    train_loader,
    config: Config,
    device: torch.device,
    scaler: GradScaler,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0

    for batch in train_loader:
        x = batch["features"].to(device)
        y_binary = batch.get("y_binary")
        y_multiclass = batch.get("y_multiclass")
        if y_binary is not None:
            y_binary = y_binary.to(device)
        if y_multiclass is not None:
            y_multiclass = y_multiclass.to(device)

        if config.training.mixup_alpha > 0 and y_multiclass is not None:
            x, y_a, y_b, lam = mixup(x, y_multiclass, config.training.mixup_alpha)
        else:
            y_a = y_b = None
            lam = 1.0

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=config.training.mixed_precision):
            outputs = model(features=x)
            loss = 0.0

            if "binary" in outputs and y_binary is not None:
                binary_logits = outputs["binary"].squeeze(1)
                loss_binary = losses["binary"](binary_logits, y_binary.float())
                loss = loss + loss_binary

            if "multiclass" in outputs and y_multiclass is not None:
                mc_logits = outputs["multiclass"]
                if y_a is not None and y_b is not None and lam != 1.0:
                    loss_mc = lam * losses["multiclass"](mc_logits, y_a) + (1.0 - lam) * losses["multiclass"](
                        mc_logits, y_b
                    )
                else:
                    loss_mc = losses["multiclass"](mc_logits, y_multiclass)
                loss = loss + loss_mc

        scaler.scale(loss).backward()

        if config.training.grad_clip_norm is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.grad_clip_norm)

        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(1, n_batches)


@torch.no_grad()
def _evaluate(
    model: nn.Module,
    val_loader,
    config: Config,
    device: torch.device,
) -> Tuple[float, Dict[str, float]]:
    model.eval()
    total_loss = 0.0
    n_batches = 0

    all_binary_true = []
    all_binary_prob = []
    all_mc_true = []
    all_mc_pred = []

    bce = nn.BCEWithLogitsLoss()
    ce = nn.CrossEntropyLoss()

    for batch in val_loader:
        x = batch["features"].to(device)
        y_binary = batch.get("y_binary")
        y_multiclass = batch.get("y_multiclass")
        if y_binary is not None:
            y_binary = y_binary.to(device)
        if y_multiclass is not None:
            y_multiclass = y_multiclass.to(device)

        outputs = model(features=x)
        loss = 0.0

        if "binary" in outputs and y_binary is not None:
            logits_b = outputs["binary"].squeeze(1)
            loss_b = bce(logits_b, y_binary.float())
            loss = loss + loss_b
            probs_b = torch.sigmoid(logits_b).cpu().numpy()
            all_binary_prob.append(probs_b)
            all_binary_true.append(y_binary.cpu().numpy())

        if "multiclass" in outputs and y_multiclass is not None:
            logits_m = outputs["multiclass"]
            loss_m = ce(logits_m, y_multiclass)
            loss = loss + loss_m
            preds_m = torch.argmax(logits_m, dim=1).cpu().numpy()
            all_mc_pred.append(preds_m)
            all_mc_true.append(y_multiclass.cpu().numpy())

        total_loss += loss.item()
        n_batches += 1

    metrics_dict: Dict[str, float] = {}

    if all_binary_true:
        y_true_b = np.concatenate(all_binary_true)
        y_prob_b = np.concatenate(all_binary_prob)
        metrics_dict.update({f"binary_{k}": v for k, v in classification_metrics_binary(y_true_b, y_prob_b).items()})

    if all_mc_true:
        y_true_m = np.concatenate(all_mc_true)
        y_pred_m = np.concatenate(all_mc_pred)
        metrics_dict.update(
            {f"multiclass_{k}": v for k, v in classification_metrics_multiclass(y_true_m, y_pred_m).items()}
        )

    return total_loss / max(1, n_batches), metrics_dict


def train_main(config_path: str) -> None:
    config = load_config(config_path)
    set_random_seed(config.training.random_seed)

    train_loader, val_loader, test_loader, preprocessor, label_info = prepare_dataloaders(config)

    device = get_device(config.training.device)

    class_counts = _compute_class_counts(train_loader)
    first_batch = next(iter(train_loader))
    input_dim = first_batch["features"].shape[1]
    num_classes = len(label_info.classes)
    
    # Get feature names if available
    feature_names = None
    if hasattr(preprocessor, "feature_cols_") and preprocessor.feature_cols_:
        feature_names = preprocessor.feature_cols_
        print(f"Using {len(feature_names)} feature names for explainability")

    model, optimizer, losses, explainer = _build_model_and_optim(
        config, input_dim, num_classes, class_counts, feature_names)

    exp_dir = experiment_dir(config.logging.log_dir, config.logging.experiment_name)
    best_model_path = os.path.join(exp_dir, "best_model.pt")

    scaler = GradScaler(enabled=config.training.mixed_precision)
    swa_model = AveragedModel(model) if config.training.swa_start_epoch is not None else None
    swa_start = config.training.swa_start_epoch or 0
    swa_scheduler = SWALR(optimizer, swa_lr=config.training.lr) if swa_model is not None else None

    best_val_loss = float("inf")
    epochs_no_improve = 0

    history = []

    for epoch in range(1, config.training.max_epochs + 1):
        train_loss = _train_one_epoch(model, optimizer, losses, train_loader, config, device, scaler)
        val_loss, val_metrics = _evaluate(model, val_loader, config, device)

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
        }
        record.update(val_metrics)
        history.append(record)

        metrics_str = ", ".join(f"{k}={v:.4f}" for k, v in sorted(val_metrics.items())) if val_metrics else ""
        print(
            f"Epoch {epoch}/{config.training.max_epochs} "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"{metrics_str}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            if config.logging.save_best_model:
                torch.save({"model_state_dict": model.state_dict(), "config": config}, best_model_path)
        else:
            epochs_no_improve += 1

        if swa_model is not None and epoch >= swa_start:
            swa_model.update_parameters(model)
            if swa_scheduler is not None:
                swa_scheduler.step()

        if epochs_no_improve >= config.training.early_stopping_patience:
            break

    if swa_model is not None:
        torch.optim.swa_utils.update_bn(train_loader, swa_model, device=device)
        model = swa_model

    test_loss, test_metrics = _evaluate(model, test_loader, config, device)

    results = {
        "best_val_loss": best_val_loss,
        "test_loss": test_loss,
        "test_metrics": test_metrics,
        "history": history,
        "classes": label_info.classes,
    }

    with open(os.path.join(exp_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
        
    # Generate explainability artifacts if explainer is available
    if explainer is not None and config.model.use_binary_head:
        try:
            print("Generating explainability artifacts...")
            
            # Get a small subset of test data for explanations
            test_batch = next(iter(test_loader))
            test_x = test_batch["features"].to(device)
            test_y_binary = test_batch.get("y_binary")
            test_y_multiclass = test_batch.get("y_multiclass")
            
            # Initialize explainer with background data from training set
            train_batch = next(iter(train_loader))
            train_x = train_batch["features"].numpy()
            
            # Initialize explainer
            explainer.initialize_explainer(
                background_data=train_x[:100],  # Use first 100 samples as background
                head="binary" if "binary" in model.heads else "multiclass",
                algorithm="permutation"
            )
            
            # Generate explanations for test batch
            shap_values = explainer.explain_instance(
                test_x[0].cpu().numpy(),  # Explain first test sample
            )
            
            # Visualize feature importance
            fig = explainer.visualize_feature_importance(
                shap_values,
                plot_type="waterfall",
                max_features=20,
                title=f"Feature Importance for Sample Prediction",
                save_path=os.path.join(exp_dir, "feature_importance.png")
            )
            
            # Generate explanation text
            # Prefer multiclass label for human-readable explanation if available
            prediction_label = None
            if test_y_multiclass is not None:
                idx = int(test_y_multiclass[0].item())
                prediction_label = label_info.index_to_label.get(idx, None)
            elif test_y_binary is not None and len(label_info.classes) == 2:
                # Fall back to binary label if only two classes are present
                idx = int(test_y_binary[0].item())
                if 0 <= idx < len(label_info.classes):
                    prediction_label = label_info.classes[idx]

            explanation = explainer.generate_explanation_text(
                shap_values,
                instance_idx=0,
                top_n=10,
                prediction=prediction_label,
            )
            
            with open(os.path.join(exp_dir, "explanation.txt"), "w") as f:
                f.write(explanation)
                
            # Visualize attention if available
            if isinstance(model, AdvancedIDSModel):
                extract_and_visualize_attention(
                    model=model,
                    batch=test_x[:10],
                    attention_type="tabnet" if config.model.tabnet.enabled else "cross_modal",
                    save_path=os.path.join(exp_dir, "attention_visualization.png")
                )
                
            print("Explainability artifacts generated in", exp_dir)
        except Exception as e:
            print(f"Error generating explainability artifacts: {str(e)}")
            import traceback
            traceback.print_exc()
