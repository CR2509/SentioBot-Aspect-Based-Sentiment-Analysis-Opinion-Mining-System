"""
Aspect-Based Opinion Mining Engine
===================================
This module implements fine-grained opinion extraction from reviews.
Extracts aspects (noun phrases) and links them with opinion words (adjectives/adverbs)
using dependency parsing.
"""

import spacy
from typing import List, Dict, Tuple, Set
import re
from collections import defaultdict


class AspectOpinionMiner:
    """
    Aspect-Based Opinion Mining engine using spaCy for NLP processing.
    """
    
    def __init__(self, model_name: str = 'en_core_web_sm'):
        """
        Initialize the aspect opinion miner.
        
        Args:
            model_name (str): spaCy model name (default: 'en_core_web_sm')
        """
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            print(f"spaCy model '{model_name}' not found.")
            print("Please install it using: python -m spacy download en_core_web_sm")
            raise
        
        # Common aspect keywords (can be extended)
        self.aspect_keywords = {
            'battery', 'battery life', 'power', 'charging',
            'camera', 'photo', 'picture', 'image', 'video',
            'display', 'screen', 'resolution', 'quality',
            'price', 'cost', 'value', 'money',
            'performance', 'speed', 'processing', 'cpu',
            'design', 'look', 'appearance', 'style',
            'sound', 'audio', 'speaker', 'volume',
            'software', 'os', 'interface', 'ui',
            'build', 'quality', 'durability', 'material'
        }
    
    def extract_noun_phrases(self, doc) -> List[str]:
        """
        Extract noun phrases from spaCy document.
        
        Args:
            doc: spaCy document object
            
        Returns:
            List[str]: List of noun phrases
        """
        noun_phrases = []
        
        # Extract noun chunks
        for chunk in doc.noun_chunks:
            # Filter out pronouns and very short phrases
            if len(chunk.text.split()) >= 1 and chunk.root.pos_ != 'PRON':
                noun_phrases.append(chunk.text.lower().strip())
        
        # Also extract individual nouns that might be aspects
        for token in doc:
            if token.pos_ == 'NOUN' and not token.is_stop:
                noun_phrases.append(token.text.lower().strip())
        
        # Remove duplicates while preserving order
        seen = set()
        unique_phrases = []
        for phrase in noun_phrases:
            if phrase not in seen:
                seen.add(phrase)
                unique_phrases.append(phrase)
        
        return unique_phrases
    
    def extract_opinion_words(self, doc) -> List[Dict]:
        """
        Extract opinion words (adjectives and adverbs) from document.
        
        Args:
            doc: spaCy document object
            
        Returns:
            List[Dict]: List of opinion words with their positions and dependencies
        """
        opinion_words = []
        
        for token in doc:
            # Extract adjectives and adverbs
            if token.pos_ in ['ADJ', 'ADV']:
                # Get the root form (lemmatized)
                opinion_word = {
                    'text': token.text.lower(),
                    'lemma': token.lemma_.lower(),
                    'pos': token.pos_,
                    'token': token,
                    'index': token.i
                }
                opinion_words.append(opinion_word)
        
        return opinion_words
    
    def link_aspect_opinion(self, doc, aspects: List[str], 
                           opinion_words: List[Dict]) -> List[Dict]:
        """
        Link aspects with opinion words using dependency parsing.
        
        Args:
            doc: spaCy document object
            aspects: List of aspect phrases
            opinion_words: List of opinion word dictionaries
            
        Returns:
            List[Dict]: List of aspect-opinion pairs
        """
        aspect_opinion_pairs = []
        
        # Create a mapping of tokens to aspects
        aspect_tokens = {}
        for aspect in aspects:
            # Find tokens that match the aspect
            aspect_words = aspect.split()
            for token in doc:
                # Check if token is part of an aspect
                if any(word in token.text.lower() for word in aspect_words):
                    if aspect not in aspect_tokens:
                        aspect_tokens[aspect] = []
                    aspect_tokens[aspect].append(token)
        
        # Link opinions to aspects using dependency relations
        for opinion in opinion_words:
            token = opinion['token']
            linked_aspect = None
            
            # Strategy 1: Check if opinion modifies a noun (amod relation)
            if token.dep_ == 'amod':
                head = token.head
                # Check if head is part of an aspect
                for aspect, tokens in aspect_tokens.items():
                    if head in tokens:
                        linked_aspect = aspect
                        break
            
            # Strategy 2: Check if opinion is connected via nsubj or other relations
            if not linked_aspect:
                # Check the head of the opinion word
                head = token.head
                for aspect, tokens in aspect_tokens.items():
                    if head in tokens:
                        linked_aspect = aspect
                        break
                
                # Check children of opinion word
                if not linked_aspect:
                    for child in token.children:
                        for aspect, tokens in aspect_tokens.items():
                            if child in tokens:
                                linked_aspect = aspect
                                break
                        if linked_aspect:
                            break
            
            # Strategy 3: Check if opinion and aspect are in same sentence and close
            if not linked_aspect:
                for aspect, tokens in aspect_tokens.items():
                    for aspect_token in tokens:
                        # Check if they're in the same sentence and close
                        if (aspect_token.sent == token.sent and 
                            abs(aspect_token.i - token.i) <= 5):
                            linked_aspect = aspect
                            break
                    if linked_aspect:
                        break
            
            # Strategy 4: Check copula constructions (e.g., "battery is good")
            if not linked_aspect:
                # Check for copula (is, are, was, were)
                for token_in_sent in token.sent:
                    if token_in_sent.lemma_.lower() in ['be', 'is', 'are', 'was', 'were']:
                        # Check if there's a subject before the copula
                        for child in token_in_sent.children:
                            if child.dep_ == 'nsubj':
                                for aspect, tokens in aspect_tokens.items():
                                    if child in tokens:
                                        linked_aspect = aspect
                                        break
                                if linked_aspect:
                                    break
                    if linked_aspect:
                        break
            
            if linked_aspect:
                aspect_opinion_pairs.append({
                    'aspect': linked_aspect,
                    'opinion': opinion['lemma'],
                    'opinion_text': opinion['text'],
                    'pos': opinion['pos'],
                    'confidence': self._calculate_link_confidence(token, linked_aspect, aspect_tokens)
                })
        
        return aspect_opinion_pairs
    
    def _calculate_link_confidence(self, opinion_token, aspect: str, 
                                   aspect_tokens: Dict) -> float:
        """
        Calculate confidence score for aspect-opinion link.
        
        Args:
            opinion_token: spaCy token for opinion word
            aspect: Aspect string
            aspect_tokens: Dictionary mapping aspects to tokens
            
        Returns:
            float: Confidence score (0-1)
        """
        if aspect not in aspect_tokens:
            return 0.0
        
        aspect_token_list = aspect_tokens[aspect]
        min_distance = min(abs(opinion_token.i - at.i) for at in aspect_token_list)
        
        # Closer tokens have higher confidence
        # Distance of 0-2: high confidence, 3-5: medium, >5: low
        if min_distance <= 2:
            return 0.9
        elif min_distance <= 5:
            return 0.7
        else:
            return 0.5
    
    def extract_aspects_and_opinions(self, text: str) -> Dict:
        """
        Main method to extract aspects and opinions from text.
        
        Args:
            text (str): Input review text
            
        Returns:
            Dict: Dictionary containing aspects, opinions, and their links
        """
        # Process text with spaCy
        doc = self.nlp(text)
        
        # Extract noun phrases as potential aspects
        noun_phrases = self.extract_noun_phrases(doc)
        
        # Filter aspects using keywords and heuristics
        aspects = self._filter_aspects(noun_phrases, doc)
        
        # Extract opinion words
        opinion_words = self.extract_opinion_words(doc)
        
        # Link aspects with opinions
        aspect_opinion_pairs = self.link_aspect_opinion(doc, aspects, opinion_words)
        
        # Extract unique opinion words
        unique_opinions = list(set([op['opinion'] for op in aspect_opinion_pairs]))
        
        return {
            'aspects': aspects,
            'opinion_words': [op['lemma'] for op in opinion_words],
            'aspect_opinion_pairs': aspect_opinion_pairs,
            'unique_opinions': unique_opinions,
            'doc': doc  # Keep doc for further processing if needed
        }
    
    def _filter_aspects(self, noun_phrases: List[str], doc) -> List[str]:
        """
        Filter and refine aspect candidates.
        
        Args:
            noun_phrases: List of noun phrases
            doc: spaCy document
            
        Returns:
            List[str]: Filtered list of aspects
        """
        filtered_aspects = []
        
        for phrase in noun_phrases:
            # Check if phrase contains aspect keywords
            phrase_lower = phrase.lower()
            
            # Direct match with keywords
            if any(keyword in phrase_lower for keyword in self.aspect_keywords):
                filtered_aspects.append(phrase)
                continue
            
            # Check if it's a meaningful noun phrase (not too generic)
            words = phrase.split()
            if len(words) <= 3:  # Reasonable length for aspects
                # Check if it's not a stopword or very common word
                if not all(word in ['the', 'a', 'an', 'this', 'that', 'it'] for word in words):
                    # Additional check: if it appears in product review context
                    if len(phrase) > 2:  # Not too short
                        filtered_aspects.append(phrase)
        
        # Remove duplicates and very similar phrases
        unique_aspects = []
        seen = set()
        for aspect in filtered_aspects:
            # Normalize aspect
            normalized = re.sub(r'\s+', ' ', aspect.strip().lower())
            if normalized not in seen:
                seen.add(normalized)
                unique_aspects.append(aspect)
        
        return unique_aspects
