#!/usr/bin/env python3
"""
CICIDS2017 Dataset Preparation Script

This script processes the CICIDS2017 dataset files and prepares them for training.
It combines multiple CSV files, cleans the data, and creates train/val/test splits.
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import argparse
import logging
from datasets import load_dataset

# Add the parent directory to the path to import our modules
sys.path.append(str(Path(__file__).parent.parent))

def setup_logging():
    """Setup logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('cicids2017_preparation.log', encoding='utf-8')
        ]
    )
    return logging.getLogger(__name__)

def load_and_combine_csvs(data_dir: str, logger) -> pd.DataFrame:
    """
    Load and combine all CICIDS2017 CSV files.
    
    Args:
        data_dir: Directory containing the CSV files
        logger: Logger instance
        
    Returns:
        Combined DataFrame
    """
    csv_files = [
        "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
        "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv", 
        "Friday-WorkingHours-Morning.pcap_ISCX.csv",
        "Monday-WorkingHours.pcap_ISCX.csv",
        "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
        "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
        "Tuesday-WorkingHours.pcap_ISCX.csv",
        "Wednesday-workingHours.pcap_ISCX.csv"
    ]
    
    dataframes = []
    total_rows = 0
    
    for csv_file in csv_files:
        file_path = os.path.join(data_dir, csv_file)
        if os.path.exists(file_path):
            logger.info(f"Loading {csv_file}...")
            try:
                # Read CSV with error handling for malformed lines
                df = pd.read_csv(file_path, low_memory=False, encoding='utf-8')
                
                # Clean column names (remove extra spaces)
                df.columns = df.columns.str.strip()
                
                # Add source file information
                df['source_file'] = csv_file
                
                dataframes.append(df)
                logger.info(f"Loaded {len(df)} rows from {csv_file}")
                total_rows += len(df)
                
            except Exception as e:
                logger.error(f"Error loading {csv_file}: {str(e)}")
                continue
        else:
            logger.warning(f"File not found: {file_path}")
    
    if not dataframes:
        raise ValueError("No CSV files were successfully loaded!")
    
    logger.info(f"Combining {len(dataframes)} files with total {total_rows} rows...")
    combined_df = pd.concat(dataframes, ignore_index=True)
    logger.info(f"Combined dataset shape: {combined_df.shape}")
    
    return combined_df


def load_from_hf(logger) -> pd.DataFrame:
    """Load CICIDS2017 from the Hugging Face dataset bvk/CICIDS-2017.

    This uses streaming so you don't need to download CSVs manually; the data is
    read row-by-row from Hugging Face and then combined into a single DataFrame
    before applying the existing cleaning and splitting logic.
    """
    logger.info("Loading CICIDS2017 from Hugging Face dataset bvk/CICIDS-2017 (streaming mode)...")

    ds = load_dataset("bvk/CICIDS-2017", split="train", streaming=True)

    chunks = []
    batch = []
    batch_size = 10000

    for i, row in enumerate(ds):
        batch.append(row)
        if len(batch) >= batch_size:
            chunks.append(pd.DataFrame(batch))
            logger.info(f"Loaded {sum(len(c) for c in chunks)} rows so far from Hugging Face...")
            batch = []

    if batch:
        chunks.append(pd.DataFrame(batch))

    if not chunks:
        raise ValueError("No data loaded from Hugging Face dataset bvk/CICIDS-2017.")

    combined_df = pd.concat(chunks, ignore_index=True)
    logger.info(f"Finished loading Hugging Face dataset. Combined shape: {combined_df.shape}")

    return combined_df

def clean_data(df: pd.DataFrame, logger) -> pd.DataFrame:
    """
    Clean the dataset by handling missing values, infinite values, and data types.
    
    Args:
        df: Input DataFrame
        logger: Logger instance
        
    Returns:
        Cleaned DataFrame
    """
    logger.info("Starting data cleaning...")
    initial_shape = df.shape
    
    # Handle missing values
    logger.info(f"Missing values per column:\n{df.isnull().sum().sort_values(ascending=False).head(10)}")
    
    # Replace infinite values with NaN
    df = df.replace([np.inf, -np.inf], np.nan)
    
    # Fill NaN values with 0 for numeric columns
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    df[numeric_columns] = df[numeric_columns].fillna(0)
    
    # Handle Label column specifically
    if 'Label' in df.columns:
        # Clean label values (remove extra spaces, standardize case)
        df['Label'] = df['Label'].astype(str).str.strip().str.upper()
        
        # Show label distribution
        label_counts = df['Label'].value_counts()
        logger.info(f"Label distribution:\n{label_counts}")
        
        # Remove rows with missing labels
        df = df[df['Label'].notna()]
        df = df[df['Label'] != 'NAN']
        df = df[df['Label'] != '']
    
    # Remove duplicate rows
    initial_rows = len(df)
    df = df.drop_duplicates()
    logger.info(f"Removed {initial_rows - len(df)} duplicate rows")
    
    # Remove rows where all feature values are 0 (likely corrupted)
    feature_cols = [col for col in df.columns if col not in ['Label', 'source_file']]
    zero_rows = (df[feature_cols] == 0).all(axis=1)
    df = df[~zero_rows]
    logger.info(f"Removed {zero_rows.sum()} rows with all zero features")
    
    logger.info(f"Data cleaning complete. Shape: {initial_shape} -> {df.shape}")
    return df

def create_splits(df: pd.DataFrame, train_frac: float = 0.7, val_frac: float = 0.15, 
                 test_frac: float = 0.15, random_state: int = 42, logger=None) -> tuple:
    """
    Create stratified train/validation/test splits.
    
    Args:
        df: Input DataFrame
        train_frac: Fraction for training set
        val_frac: Fraction for validation set  
        test_frac: Fraction for test set
        random_state: Random seed
        logger: Logger instance
        
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    logger.info("Creating train/val/test splits...")
    
    # Ensure fractions sum to 1
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6, "Fractions must sum to 1"
    
    # First split: train vs (val + test)
    train_df, temp_df = train_test_split(
        df, 
        test_size=(val_frac + test_frac),
        stratify=df['Label'],
        random_state=random_state
    )
    
    # Second split: val vs test
    val_size = val_frac / (val_frac + test_frac)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1 - val_size),
        stratify=temp_df['Label'],
        random_state=random_state
    )
    
    logger.info(f"Split sizes - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    # Log label distributions for each split
    for name, split_df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        label_dist = split_df['Label'].value_counts(normalize=True)
        logger.info(f"{name} label distribution:\n{label_dist.head()}")
    
    return train_df, val_df, test_df

def save_splits(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, 
               output_dir: str, logger) -> None:
    """
    Save the train/val/test splits to CSV files.
    
    Args:
        train_df: Training DataFrame
        val_df: Validation DataFrame  
        test_df: Test DataFrame
        output_dir: Output directory
        logger: Logger instance
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Remove source_file column before saving
    cols_to_save = [col for col in train_df.columns if col != 'source_file']
    
    train_path = os.path.join(output_dir, "cicids2017_train.csv")
    val_path = os.path.join(output_dir, "cicids2017_val.csv")
    test_path = os.path.join(output_dir, "cicids2017_test.csv")
    
    logger.info(f"Saving splits to {output_dir}...")
    
    train_df[cols_to_save].to_csv(train_path, index=False)
    val_df[cols_to_save].to_csv(val_path, index=False)
    test_df[cols_to_save].to_csv(test_path, index=False)
    
    logger.info(f"Saved train set: {train_path} ({len(train_df)} rows)")
    logger.info(f"Saved val set: {val_path} ({len(val_df)} rows)")
    logger.info(f"Saved test set: {test_path} ({len(test_df)} rows)")

def main():
    """Main function to prepare CICIDS2017 dataset."""
    parser = argparse.ArgumentParser(description="Prepare CICIDS2017 dataset for training")
    parser.add_argument("--data_dir", type=str, required=False, default=None,
                       help="Directory containing CICIDS2017 CSV files")
    parser.add_argument("--output_dir", type=str, default="data/processed",
                       help="Output directory for processed files")
    parser.add_argument("--train_frac", type=float, default=0.7,
                       help="Fraction for training set")
    parser.add_argument("--val_frac", type=float, default=0.15,
                       help="Fraction for validation set")
    parser.add_argument("--test_frac", type=float, default=0.15,
                       help="Fraction for test set")
    parser.add_argument("--random_seed", type=int, default=42,
                       help="Random seed for reproducibility")
    parser.add_argument("--source", type=str, default="local", choices=["local", "hf"],
                       help="Data source: 'local' CSVs or 'hf' Hugging Face dataset")
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging()
    logger.info("Starting CICIDS2017 dataset preparation...")
    
    try:
        # Load and combine data either from local CSVs or Hugging Face
        if args.source == "hf":
            combined_df = load_from_hf(logger)
        else:
            if not args.data_dir:
                parser.error("--data_dir is required when --source=local")
            combined_df = load_and_combine_csvs(args.data_dir, logger)
        
        # Clean the data
        clean_df = clean_data(combined_df, logger)
        
        # Create splits
        train_df, val_df, test_df = create_splits(
            clean_df, 
            args.train_frac, 
            args.val_frac, 
            args.test_frac,
            args.random_seed,
            logger
        )
        
        # Save splits
        save_splits(train_df, val_df, test_df, args.output_dir, logger)
        
        # Create label mapping file
        unique_labels = sorted(clean_df['Label'].unique())
        label_mapping = {label: idx for idx, label in enumerate(unique_labels)}
        
        mapping_path = os.path.join(args.output_dir, "label_mapping.txt")
        with open(mapping_path, 'w', encoding='utf-8') as f:
            f.write("Label Mapping:\n")
            for label, idx in label_mapping.items():
                # Clean label to handle special characters
                clean_label = label.replace('�', '-').replace('\ufffd', '-')
                f.write(f"{idx}: {clean_label}\n")
        
        logger.info(f"Saved label mapping to {mapping_path}")
        logger.info(f"Found {len(unique_labels)} unique labels: {unique_labels}")
        
        logger.info("CICIDS2017 dataset preparation completed successfully!")
        
    except Exception as e:
        logger.error(f"Error during dataset preparation: {str(e)}")
        raise

if __name__ == "__main__":
    main()
