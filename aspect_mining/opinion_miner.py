"""
Aspect-Based Opinion Mining Engine
===================================
Main module that combines aspect extraction, opinion linking, and sentiment scoring.
"""

import json
import torch
from typing import Dict, List
from aspect_mining.aspect_extractor import AspectOpinionMiner
from aspect_mining.sentiment_scorer import AspectSentimentScorer
from inference import SentimentAnalyzer


class OpinionMiningEngine:
    """
    Complete Aspect-Based Opinion Mining engine.
    Combines aspect extraction, opinion linking, and sentiment scoring.
    """
    
    def __init__(self, bert_model_path: str = 'models/bert_sentiment_model',
                 spacy_model: str = 'en_core_web_sm'):
        """
        Initialize the opinion mining engine.
        
        Args:
            bert_model_path (str): Path to trained BERT model
            spacy_model (str): spaCy model name
        """
        print("Initializing Aspect-Based Opinion Mining Engine...")
        
        # Initialize components
        self.aspect_extractor = AspectOpinionMiner(model_name=spacy_model)
        self.sentiment_scorer = AspectSentimentScorer(bert_model_path=bert_model_path)
        self.sentiment_analyzer = SentimentAnalyzer(model_type='bert', model_path=bert_model_path)
        
        print("Engine initialized successfully!")
    
    def mine_opinions(self, text: str) -> Dict:
        """
        Extract aspect-based opinions from review text.
        
        Args:
            text (str): Input review text
            
        Returns:
            Dict: Structured opinion mining results
        """
        # Step 1: Extract aspects and opinions
        extraction_result = self.aspect_extractor.extract_aspects_and_opinions(text)
        
        # Step 2: Get overall sentiment
        overall_sentiment_result = self.sentiment_analyzer.predict(text, preprocess=False)
        overall_sentiment = overall_sentiment_result.get('sentiment', 'Neutral')
        
        # Calculate overall polarity and confidence using BERT probabilities
        overall_polarity, overall_confidence = self._calculate_polarity_and_confidence(
            text, overall_sentiment
        )
        
        # Step 3: Score sentiment for each aspect
        aspect_opinion_pairs = extraction_result['aspect_opinion_pairs']
        
        # If no aspects found, create a default aspect
        if not aspect_opinion_pairs:
            # Use overall product as aspect
            aspect_opinion_pairs = [{
                'aspect': 'product',
                'opinion': None,
                'opinion_text': None,
                'pos': None,
                'confidence': 0.5
            }]
        
        scored_aspects = self.sentiment_scorer.score_multiple_aspects(
            text, aspect_opinion_pairs
        )
        
        # Step 4: Format output
        output = {
            "overall_sentiment": overall_sentiment,
            "polarity": overall_polarity,
            "confidence": overall_confidence,
            "aspects": scored_aspects,
            "opinion_words": extraction_result['unique_opinions']
        }
        
        return output
    
    def _calculate_polarity_and_confidence(self, text: str, sentiment: str) -> tuple:
        """
        Calculate polarity score and confidence from text using BERT probabilities.
        
        Args:
            text (str): Input text
            sentiment (str): Sentiment label
            
        Returns:
            tuple: (polarity: float, confidence: int)
        """
        try:
            # Get actual probability from BERT model
            self.sentiment_scorer.bert_model.model.eval()
            
            encoding = self.sentiment_scorer.bert_model.tokenizer(
                text,
                truncation=True,
                padding='max_length',
                max_length=512,
                return_tensors='pt'
            )
            
            input_ids = encoding['input_ids'].to(self.sentiment_scorer.bert_model.device)
            attention_mask = encoding['attention_mask'].to(self.sentiment_scorer.bert_model.device)
            
            with torch.no_grad():
                outputs = self.sentiment_scorer.bert_model.model(
                    input_ids=input_ids, 
                    attention_mask=attention_mask
                )
                logits = outputs.logits
                probabilities = torch.softmax(logits, dim=1)
            
            probs = probabilities[0].cpu().numpy()
            
            # Map to sentiment scores
            label_to_idx = {
                label: idx 
                for idx, label in enumerate(self.sentiment_scorer.bert_model.label_encoder.classes_)
            }
            
            if sentiment in label_to_idx:
                idx = label_to_idx[sentiment]
                prob = float(probs[idx])
                
                # Calculate polarity (0-1 scale)
                if sentiment == 'Positive':
                    polarity = 0.5 + (prob * 0.5)  # 0.5 to 1.0
                elif sentiment == 'Negative':
                    polarity = prob * 0.5  # 0.0 to 0.5
                else:  # Neutral
                    polarity = 0.4 + (prob * 0.2)  # 0.4 to 0.6
                
                # Confidence is the probability * 100
                confidence = int(prob * 100)
                
                return polarity, confidence
            else:
                # Fallback
                sentiment_lower = sentiment.lower()
                if 'positive' in sentiment_lower:
                    return 0.81, 85
                elif 'negative' in sentiment_lower:
                    return 0.19, 85
                else:
                    return 0.50, 75
        except Exception as e:
            # Fallback
            sentiment_lower = sentiment.lower()
            if 'positive' in sentiment_lower:
                return 0.81, 85
            elif 'negative' in sentiment_lower:
                return 0.19, 85
            else:
                return 0.50, 75
    
    
    def mine_batch(self, texts: List[str]) -> List[Dict]:
        """
        Process multiple texts in batch.
        
        Args:
            texts (List[str]): List of review texts
            
        Returns:
            List[Dict]: List of opinion mining results
        """
        results = []
        for i, text in enumerate(texts):
            if (i + 1) % 10 == 0:
                print(f"Processing {i + 1}/{len(texts)} texts...")
            results.append(self.mine_opinions(text))
        return results
    
    def format_output(self, result: Dict, format_type: str = 'json') -> str:
        """
        Format output in specified format.
        
        Args:
            result (Dict): Opinion mining result
            format_type (str): Output format ('json' or 'dict')
            
        Returns:
            str or Dict: Formatted output
        """
        if format_type == 'json':
            return json.dumps(result, indent=2)
        else:
            return result
