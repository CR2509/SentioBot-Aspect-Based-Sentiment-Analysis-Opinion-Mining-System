"""
Utility Script: Sample Dataset
===============================
This script creates a smaller sample of the dataset for faster testing and development.
Useful when working with very large datasets (>200MB).
"""

import pandas as pd
import argparse
from sklearn.model_selection import train_test_split


def sample_dataset(input_file: str, output_file: str, sample_size: int = 10000, 
                  random_state: int = 42, stratify_column: str = 'Score'):
    """
    Create a stratified sample of the dataset.
    
    Args:
        input_file (str): Path to input CSV file
        output_file (str): Path to output CSV file
        sample_size (int): Number of samples to extract
        random_state (int): Random seed for reproducibility
        stratify_column (str): Column to use for stratified sampling
    """
    print(f"Loading dataset from {input_file}...")
    df = pd.read_csv(input_file, low_memory=False)
    
    print(f"Original dataset size: {len(df)} rows")
    
    # Remove missing values in key columns
    df_clean = df.dropna(subset=['Text', stratify_column])
    df_clean = df_clean[df_clean['Text'].astype(str).str.strip() != '']
    
    print(f"After cleaning: {len(df_clean)} rows")
    
    # If dataset is smaller than sample size, use all
    if len(df_clean) <= sample_size:
        print(f"Dataset is smaller than sample size. Using all {len(df_clean)} rows.")
        df_clean.to_csv(output_file, index=False)
        return
    
    # Create stratified sample
    print(f"Creating stratified sample of {sample_size} rows...")
    
    # Convert rating to bins for stratification
    df_clean['rating_bin'] = pd.cut(df_clean[stratify_column], bins=[0, 2, 3, 5], 
                                    labels=['Low', 'Mid', 'High'])
    
    # Sample
    df_sample, _ = train_test_split(
        df_clean,
        train_size=sample_size,
        random_state=random_state,
        stratify=df_clean['rating_bin']
    )
    
    # Remove temporary column
    df_sample = df_sample.drop(columns=['rating_bin'])
    
    print(f"Sample created: {len(df_sample)} rows")
    
    # Save
    df_sample.to_csv(output_file, index=False)
    print(f"Sample saved to {output_file}")
    
    # Show distribution
    print("\nRating distribution in sample:")
    print(df_sample[stratify_column].value_counts().sort_index())


def main():
    """Command-line interface."""
    parser = argparse.ArgumentParser(description='Create a sample of the dataset')
    parser.add_argument('--input', type=str, default='Reviews.csv',
                       help='Input CSV file path')
    parser.add_argument('--output', type=str, default='data/reviews_sample.csv',
                       help='Output CSV file path')
    parser.add_argument('--size', type=int, default=10000,
                       help='Sample size (default: 10000)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed (default: 42)')
    
    args = parser.parse_args()
    
    sample_dataset(args.input, args.output, args.size, args.seed)


if __name__ == "__main__":
    main()
