"""Aspect-Based Opinion Mining module."""

from .opinion_miner import OpinionMiningEngine
from .aspect_extractor import AspectOpinionMiner
from .sentiment_scorer import AspectSentimentScorer

__all__ = [
    'OpinionMiningEngine',
    'AspectOpinionMiner',
    'AspectSentimentScorer'
]
