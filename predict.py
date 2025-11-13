#!/usr/bin/env python3
"""
Inference interface for the CIC-MalMem-2022 Malware Detection model.

Loads a trained model checkpoint from models/, the saved preprocessor snapshot,
then runs predictions on a CSV of samples and writes outputs with predicted
label and class probabilities.
"""
import argparse
import os
import json
import pickle
import numpy as np
import pandas as pd
import torch

from malware_detector import create_model


def load_preprocessor(preproc_path):
    with open(preproc_path, 'rb') as f:
        snap = pickle.load(f)
    return snap


essential_non_feature_cols = {"Filename", "Class", "Category", "label"}


def prepare_features(df: pd.DataFrame, feature_names):
    # Drop known non-feature columns if present
    drop_cols = [c for c in df.columns if c in essential_non_feature_cols]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    # Keep only numeric and coerce
    df = df.apply(pd.to_numeric, errors='coerce')

    # Reindex to training feature order; add missing with 0, drop extras
    X = df.reindex(columns=feature_names, fill_value=0.0)
    # Fill any remaining NaNs with 0
    X = X.fillna(0.0)
    return X


def softmax(x):
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def run_inference(args):
    # Paths
    model_path = args.model_path
    preproc_path = args.preprocessor_path

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    if not os.path.exists(preproc_path):
        raise FileNotFoundError(f"Preprocessor snapshot not found: {preproc_path}")
    if not os.path.exists(args.input_csv):
        raise FileNotFoundError(f"Input CSV not found: {args.input_csv}")

    # Load preprocessor snapshot
    snap = load_preprocessor(preproc_path)
    scaler = snap['scaler']
    label_encoder = snap['label_encoder']
    feature_names = snap['feature_names']
    class_names = list(snap['class_names'])

    # Load data
    df = pd.read_csv(args.input_csv)
    X_df = prepare_features(df, feature_names)

    # Scale
    X_scaled = scaler.transform(X_df.values)
    X_tensor = torch.FloatTensor(X_scaled)

    # Create model
    input_dim = X_scaled.shape[1]
    num_classes = len(class_names)

    model = create_model(
        input_dim=input_dim,
        num_classes=num_classes,
        model_type='single',
        hidden_dims=args.hidden_dims,
        dropout_rate=args.dropout_rate,
        use_attention=args.use_attention,
        use_batch_norm=args.use_batch_norm,
    )
    device = torch.device('cuda' if (args.device == 'cuda' and torch.cuda.is_available()) else 'cpu')
    model.to(device)

    # Load weights
    ckpt = torch.load(model_path, map_location=device)
    try:
        model.load_state_dict(ckpt['model_state_dict'])
    except Exception as e:
        raise RuntimeError(
            f"Failed to load state_dict. Ensure the architecture flags match the trained model. "
            f"Try adjusting --hidden_dims/--use_attention/--use_batch_norm.\nError: {e}"
        )

    # Predict
    model.eval()
    with torch.no_grad():
        outputs = []
        probs_all = []
        for start in range(0, len(X_tensor), args.batch_size):
            batch = X_tensor[start:start+args.batch_size].to(device)
            logits = model(batch)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)
            outputs.append(preds)
            probs_all.append(probs)
        preds = np.concatenate(outputs, axis=0)
        probs = np.concatenate(probs_all, axis=0)

    pred_labels = [class_names[i] for i in preds]

    # Build output dataframe
    out_df = pd.DataFrame({
        'prediction': pred_labels
    })
    # Append probabilities per class
    for i, cls in enumerate(class_names):
        out_df[f'prob_{cls}'] = probs[:, i]

    # Save
    os.makedirs(os.path.dirname(args.output_csv) or '.', exist_ok=True)
    out_df.to_csv(args.output_csv, index=False)

    # Also print a small JSON summary
    summary = {
        'num_samples': int(len(out_df)),
        'class_names': class_names,
        'counts': {c: int((out_df['prediction'] == c).sum()) for c in class_names},
        'output_csv': args.output_csv,
        'model_path': model_path,
    }
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predict with trained Malware Detection model')
    parser.add_argument('--input_csv', type=str, required=True, help='Path to CSV with samples to predict')
    parser.add_argument('--output_csv', type=str, default='predictions.csv', help='Where to save predictions CSV')
    parser.add_argument('--model_path', type=str, default=os.path.join('models', 'best_model.pth'))
    parser.add_argument('--preprocessor_path', type=str, default=os.path.join('models', 'preprocessor.pkl'))
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'])
    # Architecture flags must match training if different from defaults
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[512, 256, 128])
    parser.add_argument('--dropout_rate', type=float, default=0.3)
    parser.add_argument('--use_attention', action='store_true', default=True)
    parser.add_argument('--use_batch_norm', action='store_true', default=True)

    args = parser.parse_args()
    run_inference(args)
