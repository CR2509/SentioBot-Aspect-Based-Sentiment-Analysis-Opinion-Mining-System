"""
Model Training Module
======================
This module handles training of sentiment analysis models:
- Naive Bayes (baseline with TF-IDF)
- BERT-based classifier (final model)
"""

import numpy as np
import pickle
import torch
import torch.nn as nn
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification
from typing import Tuple, Dict
import os


class SentimentDataset(Dataset):
    """PyTorch Dataset for sentiment classification."""
    
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts.iloc[idx] if hasattr(self.texts, 'iloc') else self.texts[idx])
        label = self.labels.iloc[idx] if hasattr(self.labels, 'iloc') else self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }


class NaiveBayesTrainer:
    """
    Trainer for Naive Bayes baseline model.
    """
    
    def __init__(self):
        """Initialize Naive Bayes trainer."""
        self.model = MultinomialNB(alpha=1.0)
        self.label_encoder = LabelEncoder()
    
    def train(self, X_train: np.ndarray, y_train, X_val: np.ndarray = None, 
              y_val = None) -> Dict:
        """
        Train Naive Bayes model.
        
        Args:
            X_train (np.ndarray): Training features
            y_train: Training labels
            X_val (np.ndarray): Validation features (optional)
            y_val: Validation labels (optional)
            
        Returns:
            Dict: Training results
        """
        print("\n" + "="*50)
        print("Training Naive Bayes Model (Baseline)")
        print("="*50)
        
        # Encode labels
        y_train_encoded = self.label_encoder.fit_transform(y_train)
        
        # Train model
        print("\nFitting model...")
        self.model.fit(X_train, y_train_encoded)
        print("Model training complete!")
        
        # Evaluate on validation set if provided
        results = {}
        if X_val is not None and y_val is not None:
            y_val_encoded = self.label_encoder.transform(y_val)
            train_score = self.model.score(X_train, y_train_encoded)
            val_score = self.model.score(X_val, y_val_encoded)
            results['train_accuracy'] = train_score
            results['val_accuracy'] = val_score
            print(f"\nTraining Accuracy: {train_score:.4f}")
            print(f"Validation Accuracy: {val_score:.4f}")
        
        return results
    
    def predict(self, X: np.ndarray):
        """Make predictions."""
        predictions = self.model.predict(X)
        return self.label_encoder.inverse_transform(predictions)
    
    def predict_proba(self, X: np.ndarray):
        """Get prediction probabilities."""
        return self.model.predict_proba(X)
    
    def save(self, filepath: str):
        """Save model and label encoder."""
        model_data = {
            'model': self.model,
            'label_encoder': self.label_encoder
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"\nNaive Bayes model saved to {filepath}")
    
    @staticmethod
    def load(filepath: str):
        """Load model and label encoder."""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        trainer = NaiveBayesTrainer()
        trainer.model = model_data['model']
        trainer.label_encoder = model_data['label_encoder']
        return trainer


class BERTTrainer:
    """
    Trainer for BERT-based sentiment classifier.
    """
    
    def __init__(self, model_name: str = 'bert-base-uncased', num_labels: int = 3,
                 device: str = None, learning_rate: float = 2e-5, load_from_path: str = None):
        """
        Initialize BERT trainer.
        
        Args:
            model_name (str): HuggingFace model name
            num_labels (int): Number of sentiment classes
            device (str): Device to use
            learning_rate (float): Learning rate
            load_from_path (str): If provided, load model from this path instead of initializing new
        """
        self.model_name = model_name
        self.num_labels = num_labels
        self.learning_rate = learning_rate
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # If loading from path, skip initialization
        if load_from_path:
            return
        
        print(f"Using device: {self.device}")
        
        # Load model
        print(f"Loading BERT model: {model_name}...")
        self.model = BertForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels
        )
        self.model.to(self.device)
        
        # Initialize tokenizer
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        
        # Label encoder
        self.label_encoder = LabelEncoder()
    
    def train(self, texts_train, y_train, texts_val=None, y_val=None,
              epochs: int = 3, batch_size: int = 16) -> Dict:
        """
        Train BERT model.
        
        Args:
            texts_train: Training texts
            y_train: Training labels
            texts_val: Validation texts (optional)
            y_val: Validation labels (optional)
            epochs (int): Number of training epochs
            batch_size (int): Batch size
            
        Returns:
            Dict: Training results
        """
        print("\n" + "="*50)
        print("Training BERT Sentiment Classifier")
        print("="*50)
        
        # Encode labels
        y_train_encoded = self.label_encoder.fit_transform(y_train)
        if y_val is not None:
            y_val_encoded = self.label_encoder.transform(y_val)
        
        # Create datasets
        train_dataset = SentimentDataset(texts_train, y_train_encoded, self.tokenizer)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        if texts_val is not None:
            val_dataset = SentimentDataset(texts_val, y_val_encoded, self.tokenizer)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Setup optimizer
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate)
        criterion = nn.CrossEntropyLoss()
        
        # Training loop
        results = {'train_loss': [], 'val_loss': [], 'val_accuracy': []}
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            
            # Training phase
            self.model.train()
            train_loss = 0
            for batch in train_loader:
                optimizer.zero_grad()
                
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            avg_train_loss = train_loss / len(train_loader)
            results['train_loss'].append(avg_train_loss)
            print(f"  Training Loss: {avg_train_loss:.4f}")
            
            # Validation phase
            if texts_val is not None:
                self.model.eval()
                val_loss = 0
                correct = 0
                total = 0
                
                with torch.no_grad():
                    for batch in val_loader:
                        input_ids = batch['input_ids'].to(self.device)
                        attention_mask = batch['attention_mask'].to(self.device)
                        labels = batch['label'].to(self.device)
                        
                        outputs = self.model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            labels=labels
                        )
                        
                        val_loss += outputs.loss.item()
                        
                        predictions = torch.argmax(outputs.logits, dim=1)
                        correct += (predictions == labels).sum().item()
                        total += labels.size(0)
                
                avg_val_loss = val_loss / len(val_loader)
                val_accuracy = correct / total
                results['val_loss'].append(avg_val_loss)
                results['val_accuracy'].append(val_accuracy)
                
                print(f"  Validation Loss: {avg_val_loss:.4f}")
                print(f"  Validation Accuracy: {val_accuracy:.4f}")
        
        print("\nBERT model training complete!")
        return results
    
    def predict(self, texts):
        """Make predictions."""
        self.model.eval()
        
        # Ensure texts are strings
        text_strings = []
        for text in texts:
            if isinstance(text, list):
                text_strings.append(' '.join(text))
            else:
                text_strings.append(str(text))
        
        predictions = []
        
        with torch.no_grad():
            for text in text_strings:
                encoding = self.tokenizer(
                    text,
                    truncation=True,
                    padding='max_length',
                    max_length=512,
                    return_tensors='pt'
                )
                
                input_ids = encoding['input_ids'].to(self.device)
                attention_mask = encoding['attention_mask'].to(self.device)
                
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                pred = torch.argmax(outputs.logits, dim=1).cpu().item()
                predictions.append(pred)
        
        return self.label_encoder.inverse_transform(predictions)
    
    def save(self, filepath: str):
        """Save model, tokenizer, and label encoder."""
        save_dir = filepath.replace('.pth', '') if filepath.endswith('.pth') else filepath
        
        # Create directory if it doesn't exist
        os.makedirs(save_dir, exist_ok=True)
        
        # Save model
        self.model.save_pretrained(save_dir)
        self.tokenizer.save_pretrained(save_dir)
        
        # Save label encoder
        label_encoder_path = os.path.join(save_dir, 'label_encoder.pkl')
        with open(label_encoder_path, 'wb') as f:
            pickle.dump(self.label_encoder, f)
        
        print(f"\nBERT model saved to {save_dir}")
    
    @staticmethod
    def load(filepath: str, device: str = None):
        """Load model, tokenizer, and label encoder."""
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create trainer instance (skip initialization)
        trainer = BERTTrainer(load_from_path=filepath)
        trainer.device = device
        
        # Load model and tokenizer
        print(f"Loading BERT model from {filepath}...")
        trainer.model = BertForSequenceClassification.from_pretrained(filepath)
        trainer.model.to(device)
        trainer.tokenizer = BertTokenizer.from_pretrained(filepath)
        
        # Load label encoder
        label_encoder_path = os.path.join(filepath, 'label_encoder.pkl')
        with open(label_encoder_path, 'rb') as f:
            trainer.label_encoder = pickle.load(f)
        
        return trainer
