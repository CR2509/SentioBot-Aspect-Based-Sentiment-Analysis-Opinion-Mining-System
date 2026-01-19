"""
Inference Script for Opinion Mining System
===========================================
This script provides functions to load trained models and make predictions
on new review texts. Can be integrated into a chatbot interface.
"""

import os
import sys
from preprocessing.text_preprocessor import TextPreprocessor
from training.model_trainer import NaiveBayesTrainer, BERTTrainer
from training.feature_extraction import TFIDFExtractor
import pickle


class SentimentAnalyzer:
    """
    Wrapper class for easy sentiment analysis inference.
    """
    
    def __init__(self, model_type: str = 'bert', model_path: str = None):
        """
        Initialize sentiment analyzer.
        
        Args:
            model_type (str): 'bert' or 'naive_bayes'
            model_path (str): Path to saved model
        """
        self.model_type = model_type.lower()
        self.preprocessor = TextPreprocessor()
        
        if model_path is None:
            if self.model_type == 'bert':
                model_path = 'models/bert_sentiment_model'
            else:
                model_path = 'models/naive_bayes_model.pkl'
        
        self.model_path = model_path
        self._load_model()
    
    def _load_model(self):
        """Load the appropriate model."""
        if self.model_type == 'bert':
            print(f"Loading BERT model from {self.model_path}...")
            self.model = BERTTrainer.load(self.model_path)
            self.tfidf_extractor = None
        else:
            print(f"Loading Naive Bayes model from {self.model_path}...")
            self.model = NaiveBayesTrainer.load(self.model_path)
            
            # Try to load TF-IDF vectorizer if available
            # Check for both naming conventions
            tfidf_path = self.model_path.replace('_model.pkl', '_tfidf.pkl')
            if not os.path.exists(tfidf_path):
                tfidf_path = 'models/naive_bayes_tfidf.pkl'
            
            if os.path.exists(tfidf_path):
                with open(tfidf_path, 'rb') as f:
                    self.tfidf_extractor = pickle.load(f)
                print(f"TF-IDF vectorizer loaded from {tfidf_path}")
            else:
                print("Warning: TF-IDF vectorizer not found. Model may not work correctly.")
                self.tfidf_extractor = None
    
    def predict(self, text: str, preprocess: bool = True) -> dict:
        """
        Predict sentiment for a single text.
        
        Args:
            text (str): Input review text
            preprocess (bool): Whether to preprocess the text
            
        Returns:
            dict: Dictionary with 'sentiment' and 'confidence' (if available)
        """
        if preprocess:
            text_processed = self.preprocessor.preprocess_text(text, tokenize=False)
        else:
            text_processed = text
        
        if self.model_type == 'bert':
            prediction = self.model.predict([text_processed])[0]
            result = {'sentiment': prediction}
        else:
            # For Naive Bayes, need TF-IDF features
            if self.tfidf_extractor is None:
                raise ValueError("TF-IDF vectorizer not loaded. Cannot make predictions.")
            
            features = self.tfidf_extractor.transform([text_processed])
            prediction = self.model.predict(features)[0]
            probabilities = self.model.predict_proba(features)[0]
            
            # Get confidence (max probability)
            confidence = max(probabilities)
            
            result = {
                'sentiment': prediction,
                'confidence': float(confidence)
            }
        
        return result
    
    def predict_batch(self, texts: list, preprocess: bool = True) -> list:
        """
        Predict sentiment for multiple texts.
        
        Args:
            texts (list): List of review texts
            preprocess (bool): Whether to preprocess texts
            
        Returns:
            list: List of prediction dictionaries
        """
        if preprocess:
            texts_processed = self.preprocessor.preprocess_batch(texts, tokenize=False, verbose=False)
        else:
            texts_processed = texts
        
        if self.model_type == 'bert':
            predictions = self.model.predict(texts_processed)
            results = [{'sentiment': pred} for pred in predictions]
        else:
            if self.tfidf_extractor is None:
                raise ValueError("TF-IDF vectorizer not loaded. Cannot make predictions.")
            
            features = self.tfidf_extractor.transform(texts_processed)
            predictions = self.model.predict(features)
            probabilities = self.model.predict_proba(features)
            
            results = []
            for pred, probs in zip(predictions, probabilities):
                results.append({
                    'sentiment': pred,
                    'confidence': float(max(probs))
                })
        
        return results


def main():
    """Example usage of the sentiment analyzer."""
    print("="*60)
    print("Sentiment Analyzer - Inference Example")
    print("="*60)
    
    # Example reviews
    sample_reviews = [
        "This product is absolutely amazing! I love it so much.",
        "The product is okay, nothing special.",
        "Terrible product. Waste of money. Very disappointed."
    ]
    
    # Try to load BERT model (recommended)
    try:
        print("\nUsing BERT model:")
        analyzer = SentimentAnalyzer(model_type='bert')
        
        for review in sample_reviews:
            result = analyzer.predict(review)
            print(f"\nReview: {review}")
            print(f"Sentiment: {result['sentiment']}")
    except Exception as e:
        print(f"Error loading BERT model: {e}")
        print("\nTrying Naive Bayes model instead...")
        
        try:
            analyzer = SentimentAnalyzer(model_type='naive_bayes')
            
            for review in sample_reviews:
                result = analyzer.predict(review)
                print(f"\nReview: {review}")
                print(f"Sentiment: {result['sentiment']}")
                if 'confidence' in result:
                    print(f"Confidence: {result['confidence']:.4f}")
        except Exception as e2:
            print(f"Error: {e2}")
            print("Please train the models first using main.py")


if __name__ == "__main__":
    main()
