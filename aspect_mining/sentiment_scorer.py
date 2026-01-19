"""
Sentiment Scoring Module for Aspect-Based Opinion Mining
========================================================
This module assigns sentiment scores to aspects using the trained BERT model.
"""

import torch
from typing import List, Dict
import numpy as np
from training.model_trainer import BERTTrainer


class AspectSentimentScorer:
    """
    Scores sentiment for individual aspects using BERT model.
    """
    
    def __init__(self, bert_model_path: str = 'models/bert_sentiment_model'):
        """
        Initialize the sentiment scorer.
        
        Args:
            bert_model_path (str): Path to trained BERT model
        """
        self.bert_model = BERTTrainer.load(bert_model_path)
        self.sentiment_map = {'Negative': -1, 'Neutral': 0, 'Positive': 1}
    
    def score_aspect_sentiment(self, text: str, aspect: str, 
                              opinion: str = None) -> Dict:
        """
        Score sentiment for a specific aspect in context.
        
        Args:
            text (str): Full review text
            aspect (str): Aspect to score
            opinion (str): Opinion word (optional, for context)
            
        Returns:
            Dict: Sentiment score and label
        """
        # Create context phrase for the aspect
        if opinion:
            context = f"{aspect} is {opinion}"
        else:
            # Extract sentence containing the aspect
            context = self._extract_aspect_context(text, aspect)
        
        # Get sentiment prediction
        predictions = self.bert_model.predict([context])
        sentiment_label = predictions[0]
        
        # Get probability scores
        sentiment_score = self._get_sentiment_probability(context, sentiment_label)
        
        return {
            'sentiment': sentiment_label.lower(),
            'score': sentiment_score,
            'label': sentiment_label
        }
    
    def _extract_aspect_context(self, text: str, aspect: str) -> str:
        """
        Extract context around an aspect from the text.
        
        Args:
            text (str): Full text
            aspect (str): Aspect to find
            
        Returns:
            str: Context phrase
        """
        # Simple approach: find aspect in text and extract surrounding words
        text_lower = text.lower()
        aspect_lower = aspect.lower()
        
        if aspect_lower in text_lower:
            idx = text_lower.find(aspect_lower)
            # Extract 20 words around the aspect
            words = text.split()
            aspect_words = aspect.split()
            
            # Find the sentence containing the aspect
            sentences = text.split('.')
            for sentence in sentences:
                if aspect_lower in sentence.lower():
                    return sentence.strip()
        
        # Fallback: return aspect with a neutral context
        return f"The {aspect} is good"
    
    def _get_sentiment_probability(self, text: str, sentiment_label: str) -> float:
        """
        Get probability score for sentiment prediction.
        
        Args:
            text (str): Input text
            sentiment_label (str): Predicted sentiment label
            
        Returns:
            float: Sentiment score (0-1 scale, where >0.5 is positive, <0.5 is negative)
        """
        # Get raw logits from model
        self.bert_model.model.eval()
        
        encoding = self.bert_model.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=512,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.bert_model.device)
        attention_mask = encoding['attention_mask'].to(self.bert_model.device)
        
        with torch.no_grad():
            outputs = self.bert_model.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=1)
        
        # Get probabilities for each class
        probs = probabilities[0].cpu().numpy()
        
        # Map to sentiment scores
        label_to_idx = {label: idx for idx, label in enumerate(self.bert_model.label_encoder.classes_)}
        
        if sentiment_label in label_to_idx:
            idx = label_to_idx[sentiment_label]
            prob = float(probs[idx])
            
            # Convert to 0-1 scale where:
            # Positive -> 0.5 to 1.0
            # Negative -> 0.0 to 0.5
            # Neutral -> around 0.5
            if sentiment_label == 'Positive':
                # Map probability to 0.5-1.0 range
                return 0.5 + (prob * 0.5)
            elif sentiment_label == 'Negative':
                # Map probability to 0.0-0.5 range
                return prob * 0.5
            else:  # Neutral
                # Keep around 0.5
                return 0.4 + (prob * 0.2)
        else:
            # Fallback
            return 0.5
    
    def score_multiple_aspects(self, text: str, 
                               aspect_opinion_pairs: List[Dict]) -> List[Dict]:
        """
        Score sentiment for multiple aspect-opinion pairs.
        
        Args:
            text (str): Full review text
            aspect_opinion_pairs: List of aspect-opinion dictionaries
            
        Returns:
            List[Dict]: List of scored aspects
        """
        scored_aspects = []
        
        for pair in aspect_opinion_pairs:
            aspect = pair['aspect']
            opinion = pair.get('opinion', None)
            
            sentiment_result = self.score_aspect_sentiment(text, aspect, opinion)
            
            scored_aspects.append({
                'aspect': aspect,
                'sentiment': sentiment_result['sentiment'],
                'score': sentiment_result['score']
            })
        
        return scored_aspects
