"""
Model Training Script
=====================
Complete training pipeline for SentioBot sentiment analysis models.
Trains both Naive Bayes (baseline) and BERT (production) models.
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
from training.feature_extraction import TFIDFExtractor
from training.model_trainer import NaiveBayesTrainer, BERTTrainer
from evaluation.evaluator import ModelEvaluator
import nltk

# Download required NLTK data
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

try:
    nltk.data.find('corpora/omw-1.4')
except LookupError:
    print("Downloading NLTK omw-1.4...")
    nltk.download('omw-1.4', quiet=True)


def main():
    """Main training function."""
    print("="*70)
    print("SentioBot - Model Training Pipeline")
    print("="*70)
    print()
    
    # Configuration - FAST MODE for quick testing
    dataset_path = 'data/cleaned_reviews.csv' if os.path.exists('data/cleaned_reviews.csv') else 'Reviews.csv'
    sample_size = 5000  # Small sample for fast training (5-10 minutes)
    
    # Step 1: Load and prepare data
    print("Step 1: Loading dataset...")
    print(f"Reading from: {dataset_path}")
    
    try:
        df = load_dataset(dataset_path)
        print(f"✅ Loaded {len(df):,} reviews")
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        print("Please ensure Reviews.csv or data/cleaned_reviews.csv exists")
        return
    
    # Step 2: Clean data
    print("\nStep 2: Cleaning data...")
    df = clean_missing_data(df)
    print(f"✅ Cleaned dataset: {len(df):,} reviews")
    
    # Step 3: Convert ratings to sentiments
    print("\nStep 3: Converting ratings to sentiment labels...")
    df = convert_ratings_to_sentiment(df)
    print(f"✅ Sentiment distribution:")
    print(df['sentiment'].value_counts())
    
    # Step 4: Sample dataset (for faster training)
    if len(df) > sample_size:
        print(f"\nStep 4: Sampling {sample_size:,} reviews for FAST training...")
        # Stratified sampling to maintain sentiment distribution
        df_sampled = df.groupby('sentiment', group_keys=False).apply(
            lambda x: x.sample(min(len(x), sample_size // 3), random_state=42)
        )
        df = df_sampled.sample(frac=1, random_state=42).reset_index(drop=True)
        print(f"✅ Using {len(df):,} reviews for training (FAST MODE)")
    else:
        print(f"\nStep 4: Using full dataset ({len(df):,} reviews)")
    
    # Step 5: Preprocess texts
    print("\nStep 5: Preprocessing texts...")
    preprocessor = TextPreprocessor()
    print("Preprocessing training texts (this may take a few minutes)...")
    df['processed_text'] = preprocessor.preprocess_batch(
        df['Text'], 
        tokenize=False,  # Return as strings for TF-IDF and BERT
        verbose=True
    )
    print(f"✅ Preprocessing complete")
    
    # Step 6: Split into train/validation sets
    print("\nStep 6: Splitting into train/validation sets...")
    texts = df['processed_text']
    labels = df['sentiment']
    
    texts_train, texts_val, y_train, y_val = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )
    print(f"✅ Training set: {len(texts_train):,} samples")
    print(f"✅ Validation set: {len(texts_val):,} samples")
    
    # Create models directory
    models_dir = Path('models')
    models_dir.mkdir(exist_ok=True)
    
    # Step 7: Train Naive Bayes (Baseline)
    print("\n" + "="*70)
    print("Training Naive Bayes Model (Baseline)")
    print("="*70)
    
    try:
        # Extract TF-IDF features
        tfidf_extractor = TFIDFExtractor(max_features=5000, ngram_range=(1, 2))
        X_train_tfidf = tfidf_extractor.fit_transform(texts_train)
        X_val_tfidf = tfidf_extractor.transform(texts_val)
        
        # Train Naive Bayes
        nb_trainer = NaiveBayesTrainer()
        nb_results = nb_trainer.train(X_train_tfidf, y_train, X_val_tfidf, y_val)
        
        # Evaluate
        evaluator = ModelEvaluator()
        y_pred_nb = nb_trainer.predict(X_val_tfidf)
        nb_metrics = evaluator.evaluate(y_val, y_pred_nb, verbose=True)
        
        # Save models
        nb_trainer.save('models/naive_bayes_model.pkl')
        with open('models/naive_bayes_tfidf.pkl', 'wb') as f:
            import pickle
            pickle.dump(tfidf_extractor, f)
        print("\n✅ Naive Bayes model saved to models/naive_bayes_model.pkl")
        
    except Exception as e:
        print(f"\n⚠️  Error training Naive Bayes: {e}")
        import traceback
        traceback.print_exc()
    
    # Step 8: Train BERT (Production Model)
    print("\n" + "="*70)
    print("Training BERT Model (Production)")
    print("="*70)
    
    try:
        # Initialize BERT trainer
        bert_trainer = BERTTrainer(
            model_name='bert-base-uncased',
            num_labels=3,
            learning_rate=2e-5
        )
        
        # Train BERT (FAST MODE - reduced epochs and increased batch size)
        print("\nTraining BERT model (FAST MODE - 2 epochs, ~5-10 minutes)...")
        bert_results = bert_trainer.train(
            texts_train,
            y_train,
            texts_val,
            y_val,
            epochs=2,  # Reduced from 3 to 2 for speed
            batch_size=32  # Increased from 16 to 32 for faster processing
        )
        
        # Evaluate
        print("\nEvaluating BERT model...")
        y_pred_bert = bert_trainer.predict(list(texts_val))
        bert_evaluator = ModelEvaluator()
        bert_metrics = bert_evaluator.evaluate(y_val, y_pred_bert, verbose=True)
        
        # Save BERT model
        bert_save_path = 'models/bert_sentiment_model'
        bert_trainer.save(bert_save_path)
        print(f"\n✅ BERT model saved to {bert_save_path}")
        
    except Exception as e:
        print(f"\n❌ Error training BERT: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Final summary
    print("\n" + "="*70)
    print("Training Complete!")
    print("="*70)
    print("\n✅ Models trained and saved:")
    print("   - Naive Bayes: models/naive_bayes_model.pkl")
    print("   - BERT: models/bert_sentiment_model/")
    print("\nYou can now start the server with: python run_server_groq.py")
    print("="*70)


if __name__ == "__main__":
    main()
