"""
Text Complexity Adjustment Module

This module provides functionality to adjust text complexity using state-of-the-art
transformer models. It supports both simplification and complexity enhancement
using various approaches including fine-tuned models and zero-shot methods.
"""

import logging
from typing import List, Dict, Optional, Union, Tuple
from dataclasses import dataclass
from enum import Enum
import torch
from transformers import (
    pipeline, 
    AutoTokenizer, 
    AutoModelForSeq2SeqLM,
    T5ForConditionalGeneration,
    T5Tokenizer
)
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.stem import WordNetLemmatizer

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ComplexityLevel(Enum):
    """Enumeration for text complexity levels."""
    VERY_SIMPLE = "very_simple"
    SIMPLE = "simple"
    MEDIUM = "medium"
    COMPLEX = "complex"
    VERY_COMPLEX = "very_complex"


@dataclass
class TextComplexityMetrics:
    """Data class for storing text complexity metrics."""
    avg_sentence_length: float
    avg_word_length: float
    lexical_diversity: float
    readability_score: float
    technical_term_count: int
    complex_sentence_ratio: float


class TextComplexityAnalyzer:
    """Analyzes text complexity using various linguistic metrics."""
    
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        
    def analyze_complexity(self, text: str) -> TextComplexityMetrics:
        """
        Analyze text complexity using multiple metrics.
        
        Args:
            text: Input text to analyze
            
        Returns:
            TextComplexityMetrics object with various complexity measures
        """
        sentences = sent_tokenize(text)
        words = word_tokenize(text.lower())
        
        # Filter out punctuation and stop words for analysis
        content_words = [word for word in words 
                        if word.isalpha() and word not in self.stop_words]
        
        # Calculate metrics
        avg_sentence_length = len(words) / len(sentences) if sentences else 0
        avg_word_length = np.mean([len(word) for word in content_words]) if content_words else 0
        
        # Lexical diversity (type-token ratio)
        unique_words = set(content_words)
        lexical_diversity = len(unique_words) / len(content_words) if content_words else 0
        
        # Simple readability score (Flesch-like)
        readability_score = self._calculate_readability(text)
        
        # Count technical terms (words > 6 characters)
        technical_terms = [word for word in content_words if len(word) > 6]
        technical_term_count = len(technical_terms)
        
        # Complex sentence ratio (sentences with > 20 words)
        complex_sentences = [s for s in sentences if len(word_tokenize(s)) > 20]
        complex_sentence_ratio = len(complex_sentences) / len(sentences) if sentences else 0
        
        return TextComplexityMetrics(
            avg_sentence_length=avg_sentence_length,
            avg_word_length=avg_word_length,
            lexical_diversity=lexical_diversity,
            readability_score=readability_score,
            technical_term_count=technical_term_count,
            complex_sentence_ratio=complex_sentence_ratio
        )
    
    def _calculate_readability(self, text: str) -> float:
        """Calculate a simple readability score."""
        sentences = sent_tokenize(text)
        words = word_tokenize(text)
        
        if not sentences or not words:
            return 0.0
            
        avg_sentence_length = len(words) / len(sentences)
        avg_syllables = np.mean([self._count_syllables(word) for word in words])
        
        # Simplified Flesch Reading Ease formula
        score = 206.835 - (1.015 * avg_sentence_length) - (84.6 * avg_syllables)
        return max(0, min(100, score))
    
    def _count_syllables(self, word: str) -> int:
        """Count syllables in a word."""
        word = word.lower()
        vowels = "aeiouy"
        syllable_count = 0
        prev_was_vowel = False
        
        for char in word:
            if char in vowels:
                if not prev_was_vowel:
                    syllable_count += 1
                prev_was_vowel = True
            else:
                prev_was_vowel = False
                
        if word.endswith('e'):
            syllable_count -= 1
            
        return max(1, syllable_count)


class TextComplexityAdjuster:
    """
    Main class for adjusting text complexity using transformer models.
    
    Supports multiple approaches:
    - Zero-shot prompting with T5 models
    - Fine-tuned models for specific complexity levels
    - Hybrid approaches combining multiple methods
    """
    
    def __init__(self, 
                 model_name: str = "t5-small",
                 device: Optional[str] = None,
                 use_cuda: bool = True):
        """
        Initialize the text complexity adjuster.
        
        Args:
            model_name: Name of the transformer model to use
            device: Specific device to use (auto-detected if None)
            use_cuda: Whether to use CUDA if available
        """
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() and use_cuda else "cpu")
        
        logger.info(f"Initializing TextComplexityAdjuster with model: {model_name}")
        logger.info(f"Using device: {self.device}")
        
        # Initialize components
        self.analyzer = TextComplexityAnalyzer()
        self._load_model()
        
    def _load_model(self):
        """Load the transformer model and tokenizer."""
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
            self.model.to(self.device)
            
            # Initialize pipeline for easier text generation
            self.pipeline = pipeline(
                "text2text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if self.device == "cuda" else -1
            )
            
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def simplify_text(self, 
                     text: str, 
                     target_level: ComplexityLevel = ComplexityLevel.SIMPLE,
                     max_length: int = 100,
                     num_return_sequences: int = 1) -> List[Dict[str, str]]:
        """
        Simplify text to a target complexity level.
        
        Args:
            text: Input text to simplify
            target_level: Target complexity level
            max_length: Maximum length of generated text
            num_return_sequences: Number of alternative simplifications
            
        Returns:
            List of dictionaries containing simplified text and metadata
        """
        logger.info(f"Simplifying text to {target_level.value} level")
        
        # Create appropriate prompt based on target level
        prompts = {
            ComplexityLevel.VERY_SIMPLE: f"simplify to very simple language: {text}",
            ComplexityLevel.SIMPLE: f"simplify: {text}",
            ComplexityLevel.MEDIUM: f"make more accessible: {text}",
        }
        
        prompt = prompts.get(target_level, f"simplify: {text}")
        
        try:
            results = self.pipeline(
                prompt,
                max_length=max_length,
                num_return_sequences=num_return_sequences,
                temperature=0.7,
                do_sample=True
            )
            
            # Add metadata to results
            enhanced_results = []
            for result in results:
                enhanced_result = {
                    'text': result['generated_text'],
                    'original_text': text,
                    'target_level': target_level.value,
                    'operation': 'simplify',
                    'confidence': result.get('score', 0.0)
                }
                enhanced_results.append(enhanced_result)
            
            return enhanced_results
            
        except Exception as e:
            logger.error(f"Error in text simplification: {e}")
            return [{'text': text, 'error': str(e)}]
    
    def enhance_complexity(self, 
                         text: str, 
                         target_level: ComplexityLevel = ComplexityLevel.COMPLEX,
                         max_length: int = 150,
                         num_return_sequences: int = 1) -> List[Dict[str, str]]:
        """
        Enhance text complexity to a target level.
        
        Args:
            text: Input text to enhance
            target_level: Target complexity level
            max_length: Maximum length of generated text
            num_return_sequences: Number of alternative enhancements
            
        Returns:
            List of dictionaries containing enhanced text and metadata
        """
        logger.info(f"Enhancing text to {target_level.value} level")
        
        # Create appropriate prompt based on target level
        prompts = {
            ComplexityLevel.COMPLEX: f"make more complex: {text}",
            ComplexityLevel.VERY_COMPLEX: f"make very complex and technical: {text}",
            ComplexityLevel.MEDIUM: f"make more sophisticated: {text}",
        }
        
        prompt = prompts.get(target_level, f"make more complex: {text}")
        
        try:
            results = self.pipeline(
                prompt,
                max_length=max_length,
                num_return_sequences=num_return_sequences,
                temperature=0.8,
                do_sample=True
            )
            
            # Add metadata to results
            enhanced_results = []
            for result in results:
                enhanced_result = {
                    'text': result['generated_text'],
                    'original_text': text,
                    'target_level': target_level.value,
                    'operation': 'enhance',
                    'confidence': result.get('score', 0.0)
                }
                enhanced_results.append(enhanced_result)
            
            return enhanced_results
            
        except Exception as e:
            logger.error(f"Error in text enhancement: {e}")
            return [{'text': text, 'error': str(e)}]
    
    def adjust_complexity(self, 
                         text: str, 
                         target_level: ComplexityLevel,
                         max_length: int = 120,
                         num_return_sequences: int = 1) -> List[Dict[str, str]]:
        """
        Adjust text complexity to a specific target level.
        
        Args:
            text: Input text to adjust
            target_level: Target complexity level
            max_length: Maximum length of generated text
            num_return_sequences: Number of alternative adjustments
            
        Returns:
            List of dictionaries containing adjusted text and metadata
        """
        logger.info(f"Adjusting text complexity to {target_level.value}")
        
        # Analyze current complexity
        current_metrics = self.analyzer.analyze_complexity(text)
        
        # Determine whether to simplify or enhance
        if target_level in [ComplexityLevel.VERY_SIMPLE, ComplexityLevel.SIMPLE]:
            return self.simplify_text(text, target_level, max_length, num_return_sequences)
        elif target_level in [ComplexityLevel.COMPLEX, ComplexityLevel.VERY_COMPLEX]:
            return self.enhance_complexity(text, target_level, max_length, num_return_sequences)
        else:
            # For medium complexity, choose based on current metrics
            if current_metrics.readability_score < 50:  # Low readability = complex
                return self.simplify_text(text, target_level, max_length, num_return_sequences)
            else:
                return self.enhance_complexity(text, target_level, max_length, num_return_sequences)
    
    def batch_adjust(self, 
                    texts: List[str], 
                    target_level: ComplexityLevel,
                    max_length: int = 120) -> List[List[Dict[str, str]]]:
        """
        Adjust complexity for multiple texts in batch.
        
        Args:
            texts: List of input texts
            target_level: Target complexity level for all texts
            max_length: Maximum length of generated text
            
        Returns:
            List of results for each input text
        """
        logger.info(f"Batch adjusting {len(texts)} texts to {target_level.value}")
        
        results = []
        for i, text in enumerate(texts):
            logger.info(f"Processing text {i+1}/{len(texts)}")
            result = self.adjust_complexity(text, target_level, max_length)
            results.append(result)
            
        return results
    
    def compare_complexity(self, 
                          original_text: str, 
                          adjusted_text: str) -> Dict[str, float]:
        """
        Compare complexity metrics between original and adjusted text.
        
        Args:
            original_text: Original text
            adjusted_text: Adjusted text
            
        Returns:
            Dictionary with complexity comparison metrics
        """
        original_metrics = self.analyzer.analyze_complexity(original_text)
        adjusted_metrics = self.analyzer.analyze_complexity(adjusted_text)
        
        return {
            'readability_change': adjusted_metrics.readability_score - original_metrics.readability_score,
            'sentence_length_change': adjusted_metrics.avg_sentence_length - original_metrics.avg_sentence_length,
            'word_length_change': adjusted_metrics.avg_word_length - original_metrics.avg_word_length,
            'lexical_diversity_change': adjusted_metrics.lexical_diversity - original_metrics.lexical_diversity,
            'technical_term_change': adjusted_metrics.technical_term_count - original_metrics.technical_term_count,
            'complex_sentence_change': adjusted_metrics.complex_sentence_ratio - original_metrics.complex_sentence_ratio
        }


def main():
    """Main function for testing the TextComplexityAdjuster."""
    # Example usage
    adjuster = TextComplexityAdjuster()
    
    # Test text
    complex_text = "The implementation of novel algorithms into systems engineering aims to optimize multi-dimensional data streams for better efficiency."
    
    print("Original Text:")
    print(complex_text)
    print("\n" + "="*50 + "\n")
    
    # Simplify text
    simplified_results = adjuster.simplify_text(complex_text, ComplexityLevel.SIMPLE)
    print("Simplified Text:")
    for result in simplified_results:
        print(f"- {result['text']}")
    
    print("\n" + "="*50 + "\n")
    
    # Enhance text
    enhanced_results = adjuster.enhance_complexity(complex_text, ComplexityLevel.COMPLEX)
    print("Enhanced Text:")
    for result in enhanced_results:
        print(f"- {result['text']}")
    
    print("\n" + "="*50 + "\n")
    
    # Analyze complexity
    metrics = adjuster.analyzer.analyze_complexity(complex_text)
    print("Complexity Analysis:")
    print(f"- Average sentence length: {metrics.avg_sentence_length:.2f}")
    print(f"- Average word length: {metrics.avg_word_length:.2f}")
    print(f"- Lexical diversity: {metrics.lexical_diversity:.2f}")
    print(f"- Readability score: {metrics.readability_score:.2f}")
    print(f"- Technical terms: {metrics.technical_term_count}")
    print(f"- Complex sentence ratio: {metrics.complex_sentence_ratio:.2f}")


if __name__ == "__main__":
    main()
