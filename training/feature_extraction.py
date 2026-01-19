"""
Feature Extraction Module
==========================
This module handles feature extraction using TF-IDF and BERT embeddings.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import BertTokenizer, BertModel
import torch
from typing import List, Union
import pandas as pd


class TFIDFExtractor:
    """
    TF-IDF feature extractor for baseline model.
    """
    
    def __init__(self, max_features: int = 5000, ngram_range: tuple = (1, 2)):
        """
        Initialize TF-IDF vectorizer.
        
        Args:
            max_features (int): Maximum number of features
            ngram_range (tuple): Range of n-grams to use
        """
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=2,
            max_df=0.95
        )
        self.is_fitted = False
    
    def fit_transform(self, texts: Union[List[str], pd.Series]) -> np.ndarray:
        """
        Fit TF-IDF vectorizer and transform texts.
        
        Args:
            texts (Union[List[str], pd.Series]): Input texts (should be preprocessed strings)
            
        Returns:
            np.ndarray: TF-IDF feature matrix
        """
        print("\nExtracting TF-IDF features...")
        
        # Ensure texts are strings (not tokenized lists)
        text_strings = []
        for text in texts:
            if isinstance(text, list):
                text_strings.append(' '.join(text))
            else:
                text_strings.append(str(text))
        
        features = self.vectorizer.fit_transform(text_strings)
        self.is_fitted = True
        
        print(f"TF-IDF features extracted: {features.shape[1]} features")
        return features.toarray()
    
    def transform(self, texts: Union[List[str], pd.Series]) -> np.ndarray:
        """
        Transform texts using fitted vectorizer.
        
        Args:
            texts (Union[List[str], pd.Series]): Input texts
            
        Returns:
            np.ndarray: TF-IDF feature matrix
        """
        if not self.is_fitted:
            raise ValueError("Vectorizer must be fitted before transformation")
        
        # Ensure texts are strings
        text_strings = []
        for text in texts:
            if isinstance(text, list):
                text_strings.append(' '.join(text))
            else:
                text_strings.append(str(text))
        
        features = self.vectorizer.transform(text_strings)
        return features.toarray()


class BERTExtractor:
    """
    BERT feature extractor for advanced sentiment analysis.
    """
    
    def __init__(self, model_name: str = 'bert-base-uncased', 
                 batch_size: int = 32, device: str = None):
        """
        Initialize BERT extractor.
        
        Args:
            model_name (str): HuggingFace model name
            batch_size (int): Batch size for processing
            device (str): Device to use ('cuda' or 'cpu')
        """
        self.model_name = model_name
        self.batch_size = batch_size
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"Using device: {self.device}")
        
        # Load tokenizer and model
        print(f"Loading BERT model: {model_name}...")
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()  # Set to evaluation mode
    
    def extract_embeddings(self, texts: Union[List[str], pd.Series], 
                          verbose: bool = True) -> np.ndarray:
        """
        Extract BERT embeddings for texts.
        
        Args:
            texts (Union[List[str], pd.Series]): Input texts (should be preprocessed strings)
            verbose (bool): Print progress if True
            
        Returns:
            np.ndarray: BERT embeddings matrix (n_samples, 768)
        """
        print("\nExtracting BERT embeddings...")
        
        # Ensure texts are strings
        text_strings = []
        for text in texts:
            if isinstance(text, list):
                text_strings.append(' '.join(text))
            else:
                text_strings.append(str(text))
        
        all_embeddings = []
        
        # Process in batches
        for i in range(0, len(text_strings), self.batch_size):
            batch_texts = text_strings[i:i + self.batch_size]
            
            if verbose and (i // self.batch_size + 1) % 10 == 0:
                print(f"  Processed {i + len(batch_texts)}/{len(text_strings)} texts...")
            
            # Tokenize
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors='pt'
            )
            
            # Move to device
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            
            # Extract embeddings (use [CLS] token embedding)
            with torch.no_grad():
                outputs = self.model(**encoded)
                # Use mean pooling of all token embeddings
                embeddings = outputs.last_hidden_state.mean(dim=1)
            
            all_embeddings.append(embeddings.cpu().numpy())
        
        embeddings_array = np.vstack(all_embeddings)
        
        print(f"BERT embeddings extracted: {embeddings_array.shape}")
        return embeddings_array
