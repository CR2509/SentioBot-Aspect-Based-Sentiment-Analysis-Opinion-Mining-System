"""
FAST Model Training Script - Quick Training Mode
================================================
Trains a working model in 5-10 minutes using minimal data.
Perfect for testing and deployment.
"""

import os
import sys
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from preprocessing.data_loader import load_dataset, clean_missing_data, convert_ratings_to_sentiment
from preprocessing.text_preprocessor import TextPreprocessor
from training.model_trainer import BERTTrainer
import nltk

# Download required NLTK data
print("Checking NLTK dependencies...")
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    print("Downloading NLTK punkt tokenizer...")
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    print("Downloading NLTK stopwords...")
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    print("Downloading NLTK wordnet...")
    nltk.download('wordnet', quiet=True)


def main():
    """Fast training function - minimal data, quick training."""
    print("="*70)
    print("SentioBot - FAST Model Training (5-10 minutes)")
    print("="*70)
    print()
    
    # FAST MODE Configuration
    dataset_path = 'data/cleaned_reviews.csv' if os.path.exists('data/cleaned_reviews.csv') else 'Reviews.csv'
    sample_size = 3000  # Very small sample for ultra-fast training
    
    # Step 1: Load and prepare data
    print("Step 1: Loading dataset...")
    try:
        df = load_dataset(dataset_path)
        print(f"✅ Loaded {len(df):,} reviews")
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return
    
    # Step 2: Clean data
    print("\nStep 2: Cleaning data...")
    df = clean_missing_data(df)
    df = convert_ratings_to_sentiment(df)
    print(f"✅ Cleaned dataset: {len(df):,} reviews")
    
    # Step 3: Small stratified sample
    print(f"\nStep 3: Sampling {sample_size:,} reviews for FAST training...")
    if len(df) > sample_size:
        # Stratified sampling
        df_sampled = df.groupby('sentiment', group_keys=False).apply(
            lambda x: x.sample(min(len(x), sample_size // 3), random_state=42)
        )
        df = df_sampled.sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"✅ Using {len(df):,} reviews")
    print(f"   Sentiment distribution:")
    print(df['sentiment'].value_counts())
    
    # Step 4: Quick preprocessing (only essential steps)
    print("\nStep 4: Quick preprocessing...")
    preprocessor = TextPreprocessor()
    print("Preprocessing texts...")
    df['processed_text'] = preprocessor.preprocess_batch(
        df['Text'], 
        tokenize=False,
        verbose=False  # Less verbose for speed
    )
    print("✅ Preprocessing complete")
    
    # Step 5: Split data
    print("\nStep 5: Splitting data...")
    texts = df['processed_text']
    labels = df['sentiment']
    
    texts_train, texts_val, y_train, y_val = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )
    print(f"✅ Training: {len(texts_train):,} | Validation: {len(texts_val):,}")
    
    # Create models directory
    models_dir = Path('models')
    models_dir.mkdir(exist_ok=True)
    
    # Step 6: Train BERT only (skip Naive Bayes for speed)
    print("\n" + "="*70)
    print("Training BERT Model (FAST MODE)")
    print("="*70)
    
    try:
        # Initialize BERT trainer
        print("Loading BERT base model...")
        bert_trainer = BERTTrainer(
            model_name='bert-base-uncased',
            num_labels=3,
            learning_rate=3e-5  # Slightly higher for faster convergence
        )
        
        # FAST training: 1 epoch only, larger batch
        print("\nTraining BERT (1 epoch, ~5-10 minutes)...")
        print("⏳ Please wait...")
        
        bert_results = bert_trainer.train(
            texts_train,
            y_train,
            texts_val,
            y_val,
            epochs=1,  # Only 1 epoch for speed
            batch_size=32  # Larger batch for speed
        )
        
        # Quick evaluation
        print("\nEvaluating model...")
        y_pred_bert = bert_trainer.predict(list(texts_val))
        from sklearn.metrics import accuracy_score
        accuracy = accuracy_score(y_val, y_pred_bert)
        print(f"✅ Validation Accuracy: {accuracy:.3f}")
        
        # Save model
        bert_save_path = 'models/bert_sentiment_model'
        bert_trainer.save(bert_save_path)
        print(f"\n✅ Model saved to {bert_save_path}")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Summary
    print("\n" + "="*70)
    print("✅ FAST Training Complete!")
    print("="*70)
    print("\nModel is ready to use!")
    print("Start server: python run_server_groq.py")
    print("="*70)


if __name__ == "__main__":
    main()
