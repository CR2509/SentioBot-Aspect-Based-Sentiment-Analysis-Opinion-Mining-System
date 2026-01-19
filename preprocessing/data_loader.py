"""
Data Loading Module
===================
This module handles loading and initial preprocessing of the Amazon Product Reviews dataset.
"""

import pandas as pd
import numpy as np
from typing import Tuple


def load_dataset(file_path: str) -> pd.DataFrame:
    """
    Load the Amazon Product Reviews dataset from CSV file.
    
    Args:
        file_path (str): Path to the CSV file
        
    Returns:
        pd.DataFrame: Loaded dataset
    """
    print(f"Loading dataset from {file_path}...")
    df = pd.read_csv(file_path, low_memory=False)
    print(f"Dataset loaded: {len(df)} rows, {len(df.columns)} columns")
    return df


def clean_missing_data(df: pd.DataFrame, text_column: str = 'Text', 
                       rating_column: str = 'Score') -> pd.DataFrame:
    """
    Remove rows with missing or empty review text or ratings.
    
    Args:
        df (pd.DataFrame): Input dataframe
        text_column (str): Name of the column containing review text
        rating_column (str): Name of the column containing ratings
        
    Returns:
        pd.DataFrame: Cleaned dataframe
    """
    print("\nCleaning missing data...")
    initial_count = len(df)
    
    # Remove rows with missing text or rating
    df_clean = df.dropna(subset=[text_column, rating_column])
    
    # Remove rows with empty strings
    df_clean = df_clean[df_clean[text_column].astype(str).str.strip() != '']
    
    # Ensure rating is numeric
    df_clean[rating_column] = pd.to_numeric(df_clean[rating_column], errors='coerce')
    df_clean = df_clean.dropna(subset=[rating_column])
    
    # Remove rows with invalid ratings (should be 1-5)
    df_clean = df_clean[df_clean[rating_column].between(1, 5)]
    
    final_count = len(df_clean)
    removed = initial_count - final_count
    
    print(f"Removed {removed} rows with missing/invalid data")
    print(f"Remaining: {final_count} rows")
    
    return df_clean.reset_index(drop=True)


def convert_ratings_to_sentiment(df: pd.DataFrame, rating_column: str = 'Score') -> pd.DataFrame:
    """
    Convert numerical ratings to sentiment labels:
    - rating >= 4 → Positive
    - rating == 3 → Neutral
    - rating <= 2 → Negative
    
    Args:
        df (pd.DataFrame): Input dataframe with ratings
        rating_column (str): Name of the rating column
        
    Returns:
        pd.DataFrame: Dataframe with added 'sentiment' column
    """
    print("\nConverting ratings to sentiment labels...")
    
    def rating_to_sentiment(rating: float) -> str:
        """Convert rating to sentiment label."""
        if rating >= 4:
            return 'Positive'
        elif rating == 3:
            return 'Neutral'
        else:  # rating <= 2
            return 'Negative'
    
    df['sentiment'] = df[rating_column].apply(rating_to_sentiment)
    
    # Display distribution
    sentiment_counts = df['sentiment'].value_counts()
    print("\nSentiment distribution:")
    for sentiment, count in sentiment_counts.items():
        percentage = (count / len(df)) * 100
        print(f"  {sentiment}: {count} ({percentage:.2f}%)")
    
    return df


def prepare_data(file_path: str, text_column: str = 'Text', 
                rating_column: str = 'Score') -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Complete data preparation pipeline.
    
    Args:
        file_path (str): Path to CSV file
        text_column (str): Name of text column
        rating_column (str): Name of rating column
        
    Returns:
        Tuple[pd.DataFrame, pd.Series, pd.Series]: 
            - Full dataframe with sentiment labels
            - Review texts
            - Sentiment labels
    """
    # Load dataset
    df = load_dataset(file_path)
    
    # Clean missing data
    df = clean_missing_data(df, text_column, rating_column)
    
    # Convert ratings to sentiment
    df = convert_ratings_to_sentiment(df, rating_column)
    
    # Extract texts and labels
    texts = df[text_column]
    labels = df['sentiment']
    
    return df, texts, labels
