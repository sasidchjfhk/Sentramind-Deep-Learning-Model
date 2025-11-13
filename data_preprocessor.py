import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader
import os
import re

class MalwareDataset(Dataset):
    """Custom Dataset for malware memory analysis data"""
    
    def __init__(self, features, labels, transform=None):
        self.features = torch.FloatTensor(features)
        self.labels = torch.LongTensor(labels)
        self.transform = transform
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        sample = self.features[idx]
        label = self.labels[idx]
        
        if self.transform:
            sample = self.transform(sample)
            
        return sample, label

class MalwareDataPreprocessor:
    """Data preprocessing pipeline for CIC-MalMem-2022 dataset"""
    
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = None
        self.class_names = None
        
    def extract_label_from_filename(self, filename):
        """Extract malware type from filename"""
        if 'Spyware' in filename:
            return 'Spyware'
        elif 'Ransomware' in filename:
            return 'Ransomware'
        elif 'Trojan' in filename:
            return 'Trojan'
        elif 'Benign' in filename:
            return 'Benign'
        else:
            # Default to Spyware for current dataset
            return 'Spyware'
    
    def normalize_label(self, value):
        """Normalize various label strings into canonical class names."""
        if pd.isna(value):
            return None
        s = str(value)
        if 'benign' in s.lower():
            return 'Benign'
        if 'spyware' in s.lower():
            return 'Spyware'
        if 'ransom' in s.lower():
            return 'Ransomware'
        if 'trojan' in s.lower():
            return 'Trojan'
        # Fallback: try filename-style extraction
        return self.extract_label_from_filename(s)
    
    def load_data(self):
        """Load and combine all CSV files"""
        csv_files = [f for f in os.listdir(self.data_dir) if f.endswith('.csv')]
        
        all_data = []
        for file in csv_files:
            file_path = os.path.join(self.data_dir, file)
            df = pd.read_csv(file_path)
            
            # Determine label source based on available columns
            cols_lower = {c.lower(): c for c in df.columns}
            label_series = None
            if 'class' in cols_lower:
                label_series = df[cols_lower['class']].apply(self.normalize_label)
            elif 'category' in cols_lower:
                label_series = df[cols_lower['category']].apply(self.normalize_label)
            elif 'filename' in cols_lower:
                label_series = df[cols_lower['filename']].apply(self.extract_label_from_filename)
            else:
                raise ValueError(f"Could not find a label column in {file}. Expected one of: Class, Category, Filename")

            df['label'] = label_series
            # Drop known non-feature columns if present
            drop_cols = [c for c in ['Filename', 'Class', 'Category'] if c in df.columns]
            features_part = df.drop(drop_cols + ['label'], axis=1, errors='ignore')
            # Keep only numeric columns for features
            features_part = features_part.apply(pd.to_numeric, errors='coerce')
            df = pd.concat([features_part, df['label']], axis=1)
            all_data.append(df)
        
        # Combine all dataframes
        combined_df = pd.concat(all_data, ignore_index=True)
        
        # Build feature matrix and labels
        features_df = combined_df.drop(['label'], axis=1)
        labels = combined_df['label']
        
        self.feature_names = features_df.columns.tolist()
        
        return features_df, labels
    
    def handle_missing_values(self, df):
        """Handle missing values in the dataset"""
        # Fill missing values with median for numerical columns
        for col in df.columns:
            if df[col].dtype in ['float64', 'int64']:
                # Avoid SettingWithCopyWarning by assigning back to the column
                df[col] = df[col].fillna(df[col].median())
            else:
                mode_val = df[col].mode()[0] if not df[col].mode().empty else 0
                df[col] = df[col].fillna(mode_val)
        
        return df
    
    def remove_outliers(self, df, method="clip", lower_q=0.01, upper_q=0.99):
        """Robust outlier handling.
        - method="clip": winsorize values to given quantiles (default). This preserves all rows.
        - method="zscore": legacy behavior (drop rows), not recommended.
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if method == "clip":
            # Clip extreme values to reduce outlier influence without dropping rows
            lower = df[numeric_cols].quantile(lower_q)
            upper = df[numeric_cols].quantile(upper_q)
            df[numeric_cols] = df[numeric_cols].clip(lower=lower, upper=upper, axis=1)
            return df
        else:
            # Fallback to z-score dropping (not recommended due to potential empty datasets)
            z_scores = np.abs((df[numeric_cols] - df[numeric_cols].mean()) / df[numeric_cols].std())
            mask = (z_scores < 3).all(axis=1)
            return df[mask]
    
    def feature_engineering(self, df):
        """Create additional features from existing ones"""
        # Create ratio features
        if 'pslist.nproc' in df.columns and 'pslist.nppid' in df.columns:
            df['proc_to_ppid_ratio'] = df['pslist.nproc'] / (df['pslist.nppid'] + 1e-8)
        
        if 'handles.nhandles' in df.columns and 'pslist.nproc' in df.columns:
            df['handles_per_process'] = df['handles.nhandles'] / (df['pslist.nproc'] + 1e-8)
        
        if 'dlllist.ndlls' in df.columns and 'pslist.nproc' in df.columns:
            df['dlls_per_process'] = df['dlllist.ndlls'] / (df['pslist.nproc'] + 1e-8)
        
        # Create suspicious activity indicators
        suspicious_cols = [col for col in df.columns if 'not_in' in col or 'injection' in col.lower()]
        if suspicious_cols:
            df['total_suspicious_activity'] = df[suspicious_cols].sum(axis=1)
        
        return df
    
    def preprocess_data(self, test_size=0.2, val_size=0.1, remove_outliers=True):
        """Complete preprocessing pipeline"""
        print("Loading data...")
        features_df, labels = self.load_data()
        
        print(f"Original dataset shape: {features_df.shape}")
        print(f"Label distribution:\n{labels.value_counts()}")
        
        # Handle missing values
        print("Handling missing values...")
        features_df = self.handle_missing_values(features_df)
        
        # Remove outliers if specified
        if remove_outliers:
            print("Removing outliers...")
            original_features = features_df.copy()
            features_df = self.remove_outliers(features_df, method="clip")
            # Report how many values were clipped (approximate by difference count)
            changed = (original_features.select_dtypes(include=[np.number]) != features_df.select_dtypes(include=[np.number])).sum().sum()
            print(f"Clipped extreme values in approximately {int(changed)} cells")
        
        # Feature engineering
        print("Engineering features...")
        features_df = self.feature_engineering(features_df)
        # Update feature names after any engineered features are added
        self.feature_names = features_df.columns.tolist()
        
        # Encode labels
        labels_encoded = self.label_encoder.fit_transform(labels)
        self.class_names = self.label_encoder.classes_
        
        print(f"Final dataset shape: {features_df.shape}")
        print(f"Number of classes: {len(self.class_names)}")
        print(f"Classes: {self.class_names}")
        
        # Split data
        n_classes = len(self.class_names)
        stratify_arg = labels_encoded if n_classes > 1 else None
        if n_classes < 2:
            print("Warning: Only one class present in the dataset. Splits will not be stratified."
                  " Consider adding samples from other classes (Benign/Ransomware/Trojan) for a meaningful classifier.")
        X_temp, X_test, y_temp, y_test = train_test_split(
            features_df, labels_encoded, test_size=test_size,
            stratify=stratify_arg, random_state=42
        )
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size/(1-test_size), 
            stratify=y_temp if n_classes > 1 else None, random_state=42
        )
        
        # Scale features
        print("Scaling features...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        X_test_scaled = self.scaler.transform(X_test)
        
        return (X_train_scaled, X_val_scaled, X_test_scaled, 
                y_train, y_val, y_test)
    
    def create_data_loaders(self, X_train, X_val, X_test, y_train, y_val, y_test, 
                           batch_size=32, num_workers=0):
        """Create PyTorch DataLoaders"""
        
        train_dataset = MalwareDataset(X_train, y_train)
        val_dataset = MalwareDataset(X_val, y_val)
        test_dataset = MalwareDataset(X_test, y_test)
        
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, 
            shuffle=True, num_workers=num_workers
        )
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, 
            shuffle=False, num_workers=num_workers
        )
        test_loader = DataLoader(
            test_dataset, batch_size=batch_size, 
            shuffle=False, num_workers=num_workers
        )
        
        return train_loader, val_loader, test_loader
    
    def get_feature_importance_data(self):
        """Return data needed for feature importance analysis"""
        return {
            'feature_names': self.feature_names,
            'class_names': self.class_names,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder
        }

if __name__ == "__main__":
    # Example usage
    data_dir = "."  # Current directory
    preprocessor = MalwareDataPreprocessor(data_dir)
    
    # Preprocess data
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.preprocess_data()
    
    # Create data loaders
    train_loader, val_loader, test_loader = preprocessor.create_data_loaders(
        X_train, X_val, X_test, y_train, y_val, y_test, batch_size=32
    )
    
    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
