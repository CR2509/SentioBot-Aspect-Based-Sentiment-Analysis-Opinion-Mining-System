"""
Text Preprocessing Module
=========================
This module implements a comprehensive text preprocessing pipeline for sentiment analysis.
Includes: lowercasing, HTML removal, punctuation removal, tokenization, 
stopword removal, and lemmatization.
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from typing import List, Union
import pandas as pd

# Download required NLTK data (will be done in main script)
# nltk.download('punkt')
# nltk.download('stopwords')
# nltk.download('wordnet')
# nltk.download('omw-1.4')


class TextPreprocessor:
    """
    Text preprocessing pipeline for sentiment analysis.
    """
    
    def __init__(self):
        """Initialize the preprocessor with required NLTK components."""
        self.lemmatizer = WordNetLemmatizer()
        try:
            self.stop_words = set(stopwords.words('english'))
        except LookupError:
            nltk.download('stopwords')
            self.stop_words = set(stopwords.words('english'))
    
    def remove_html(self, text: str) -> str:
        """
        Remove HTML tags from text.
        
        Args:
            text (str): Input text
            
        Returns:
            str: Text with HTML tags removed
        """
        html_pattern = re.compile('<.*?>')
        return html_pattern.sub('', text)
    
    def remove_punctuation(self, text: str) -> str:
        """
        Remove punctuation from text.
        
        Args:
            text (str): Input text
            
        Returns:
            str: Text with punctuation removed
        """
        return text.translate(str.maketrans('', '', string.punctuation))
    
    def preprocess_text(self, text: str, tokenize: bool = True) -> Union[str, List[str]]:
        """
        Complete preprocessing pipeline for a single text.
        
        Args:
            text (str): Input text
            tokenize (bool): If True, return tokenized list; if False, return string
            
        Returns:
            Union[str, List[str]]: Preprocessed text (tokenized or string)
        """
        # Convert to string if not already
        text = str(text)
        
        # 1. Lowercasing
        text = text.lower()
        
        # 2. Remove HTML tags
        text = self.remove_html(text)
        
        # 3. Remove punctuation
        text = self.remove_punctuation(text)
        
        # 4. Tokenization
        try:
            tokens = word_tokenize(text)
        except LookupError:
            nltk.download('punkt')
            tokens = word_tokenize(text)
        
        # 5. Stopword removal
        tokens = [token for token in tokens if token not in self.stop_words]
        
        # 6. Lemmatization
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens]
        
        # Remove empty tokens
        tokens = [token for token in tokens if token.strip()]
        
        if tokenize:
            return tokens
        else:
            return ' '.join(tokens)
    
    def preprocess_batch(self, texts: Union[List[str], pd.Series], 
                        tokenize: bool = True, verbose: bool = True) -> List[Union[str, List[str]]]:
        """
        Preprocess a batch of texts.
        
        Args:
            texts (Union[List[str], pd.Series]): List or Series of texts
            tokenize (bool): If True, return tokenized lists; if False, return strings
            verbose (bool): Print progress if True
            
        Returns:
            List[Union[str, List[str]]]: List of preprocessed texts
        """
        if verbose:
            print(f"\nPreprocessing {len(texts)} texts...")
        
        preprocessed = []
        for i, text in enumerate(texts):
            if verbose and (i + 1) % 10000 == 0:
                print(f"  Processed {i + 1}/{len(texts)} texts...")
            
            preprocessed.append(self.preprocess_text(text, tokenize=tokenize))
        
        if verbose:
            print("Preprocessing complete!")
        
        return preprocessed


def download_nltk_data():
    """Download required NLTK data files."""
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
