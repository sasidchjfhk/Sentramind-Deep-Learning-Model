#!/usr/bin/env python3
"""
Utility: Fit and export the preprocessing snapshot (scaler, label encoder, feature names)
without training the model. This creates models/preprocessor.pkl.
"""
import argparse
import os
import pickle
from data_preprocessor import MalwareDataPreprocessor

def main():
    parser = argparse.ArgumentParser(description='Export fitted preprocessor snapshot')
    parser.add_argument('--data_dir', type=str, default='.', help='Directory with CSVs')
    parser.add_argument('--test_size', type=float, default=0.2)
    parser.add_argument('--val_size', type=float, default=0.1)
    parser.add_argument('--remove_outliers', action='store_true', default=True)
    parser.add_argument('--out', type=str, default=os.path.join('models', 'preprocessor.pkl'))
    args = parser.parse_args()

    os.makedirs('models', exist_ok=True)

    pre = MalwareDataPreprocessor(args.data_dir)
    # This fits scaler and label encoder
    pre.preprocess_data(test_size=args.test_size, val_size=args.val_size, remove_outliers=args.remove_outliers)

    snap = {
        'scaler': pre.scaler,
        'label_encoder': pre.label_encoder,
        'feature_names': pre.feature_names,
        'class_names': pre.class_names,
    }

    with open(args.out, 'wb') as f:
        pickle.dump(snap, f)

    print(f"Saved preprocessor snapshot to: {args.out}")
    print(f"Classes: {list(pre.class_names)}")
    print(f"Num features: {len(pre.feature_names)}")

if __name__ == '__main__':
    main()
