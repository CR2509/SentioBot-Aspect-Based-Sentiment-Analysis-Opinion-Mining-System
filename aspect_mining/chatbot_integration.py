"""
Chatbot Integration Module for Aspect-Based Opinion Mining
============================================================
This module provides a simple interface for integrating aspect-based opinion mining
into a chatbot system.
"""

from aspect_mining.opinion_miner import OpinionMiningEngine
import json
from typing import Dict, Optional


class ChatbotOpinionMiner:
    """
    Wrapper class for chatbot integration of aspect-based opinion mining.
    """
    
    def __init__(self, bert_model_path: str = 'models/bert_sentiment_model',
                 spacy_model: str = 'en_core_web_sm'):
        """
        Initialize the chatbot opinion miner.
        
        Args:
            bert_model_path (str): Path to trained BERT model
            spacy_model (str): spaCy model name
        """
        self.engine = OpinionMiningEngine(
            bert_model_path=bert_model_path,
            spacy_model=spacy_model
        )
    
    def analyze_review(self, review_text: str) -> Dict:
        """
        Analyze a review and return structured opinion mining results.
        
        Args:
            review_text (str): Review text from user
            
        Returns:
            Dict: Opinion mining results in specified format
        """
        return self.engine.mine_opinions(review_text)
    
    def get_summary(self, review_text: str) -> str:
        """
        Get a human-readable summary of opinions.
        
        Args:
            review_text (str): Review text
            
        Returns:
            str: Human-readable summary
        """
        result = self.analyze_review(review_text)
        
        summary_parts = []
        summary_parts.append(f"Overall Sentiment: {result['overall_sentiment']} "
                           f"(Confidence: {result['confidence']}%)")
        
        if result['aspects']:
            summary_parts.append("\nAspect Opinions:")
            for aspect in result['aspects']:
                summary_parts.append(
                    f"  • {aspect['aspect']}: {aspect['sentiment']} "
                    f"(score: {aspect['score']:.2f})"
                )
        else:
            summary_parts.append("\nNo specific aspects detected.")
        
        if result['opinion_words']:
            summary_parts.append(f"\nOpinion Words: {', '.join(result['opinion_words'][:10])}")
        
        return "\n".join(summary_parts)
    
    def format_for_chatbot(self, review_text: str) -> Dict:
        """
        Format results specifically for chatbot response.
        
        Args:
            review_text (str): Review text
            
        Returns:
            Dict: Formatted response for chatbot
        """
        result = self.analyze_review(review_text)
        
        # Format for chatbot
        chatbot_response = {
            "sentiment": result['overall_sentiment'],
            "confidence": result['confidence'],
            "polarity": result['polarity'],
            "aspects_summary": []
        }
        
        for aspect in result['aspects']:
            chatbot_response['aspects_summary'].append({
                "aspect": aspect['aspect'],
                "sentiment": aspect['sentiment'],
                "score": round(aspect['score'], 2)
            })
        
        chatbot_response['opinion_words'] = result['opinion_words'][:10]  # Limit to 10
        
        return chatbot_response


def example_chatbot_usage():
    """Example of how to use the chatbot integration."""
    
    print("="*70)
    print("CHATBOT INTEGRATION EXAMPLE")
    print("="*70)
    
    # Initialize
    miner = ChatbotOpinionMiner()
    
    # Simulate chatbot interaction
    user_reviews = [
        "Battery life is extremely good. The camera takes amazing photos.",
        "The price is too high and performance is slow.",
        "Great product overall, but the display could be better."
    ]
    
    for review in user_reviews:
        print(f"\n{'='*70}")
        print(f"User Review: {review}")
        print("="*70)
        
        # Get analysis
        result = miner.analyze_review(review)
        
        # Print JSON format
        print("\nJSON Output:")
        print(json.dumps(result, indent=2))
        
        # Print human-readable summary
        print("\nHuman-Readable Summary:")
        print(miner.get_summary(review))
        
        # Print chatbot format
        print("\nChatbot Format:")
        chatbot_format = miner.format_for_chatbot(review)
        print(json.dumps(chatbot_format, indent=2))


if __name__ == "__main__":
    example_chatbot_usage()
