"""
Data generation module for creating synthetic datasets for text complexity adjustment.

This module provides functionality to generate synthetic text data with varying
complexity levels for training and testing purposes.
"""

import random
import json
from typing import List, Dict, Tuple
from dataclasses import dataclass
from enum import Enum
import numpy as np


class ComplexityLevel(Enum):
    """Enumeration for text complexity levels."""
    VERY_SIMPLE = "very_simple"
    SIMPLE = "simple"
    MEDIUM = "medium"
    COMPLEX = "complex"
    VERY_COMPLEX = "very_complex"


@dataclass
class TextSample:
    """Data class for storing text samples with metadata."""
    text: str
    complexity_level: ComplexityLevel
    category: str
    word_count: int
    sentence_count: int
    metadata: Dict[str, any]


class SyntheticDataGenerator:
    """Generates synthetic text data with varying complexity levels."""
    
    def __init__(self):
        """Initialize the synthetic data generator."""
        self.simple_words = [
            "cat", "dog", "house", "car", "tree", "book", "food", "water", "sun", "moon",
            "happy", "sad", "big", "small", "fast", "slow", "good", "bad", "hot", "cold"
        ]
        
        self.medium_words = [
            "computer", "technology", "education", "environment", "government", "business",
            "important", "necessary", "possible", "difficult", "interesting", "beautiful",
            "successful", "traditional", "professional", "international", "development"
        ]
        
        self.complex_words = [
            "algorithm", "implementation", "optimization", "sophisticated", "comprehensive",
            "multidimensional", "infrastructure", "methodology", "paradigm", "architecture",
            "configuration", "specification", "documentation", "authentication", "authorization"
        ]
        
        self.technical_terms = [
            "machine learning", "artificial intelligence", "neural network", "deep learning",
            "natural language processing", "computer vision", "data science", "big data",
            "cloud computing", "blockchain", "cybersecurity", "software engineering"
        ]
        
        self.simple_sentence_patterns = [
            "The {noun} is {adjective}.",
            "I like {noun}.",
            "{noun} can {verb}.",
            "This is a {adjective} {noun}.",
            "{noun} makes me {adjective}."
        ]
        
        self.complex_sentence_patterns = [
            "The {complex_noun} implementation demonstrates {technical_term} capabilities.",
            "Through {technical_term}, we can achieve {complex_noun} optimization.",
            "The {complex_noun} methodology enables {technical_term} integration.",
            "Advanced {technical_term} systems utilize {complex_noun} architectures.",
            "The {complex_noun} framework provides {technical_term} functionality."
        ]
    
    def generate_simple_text(self, length: int = 50) -> str:
        """Generate simple text with basic vocabulary."""
        sentences = []
        for _ in range(random.randint(3, 6)):
            pattern = random.choice(self.simple_sentence_patterns)
            sentence = pattern.format(
                noun=random.choice(self.simple_words),
                adjective=random.choice(self.simple_words),
                verb=random.choice(["run", "jump", "play", "eat", "sleep"])
            )
            sentences.append(sentence)
        
        return " ".join(sentences)
    
    def generate_medium_text(self, length: int = 100) -> str:
        """Generate medium complexity text."""
        sentences = []
        for _ in range(random.randint(4, 8)):
            if random.random() < 0.7:
                # Simple sentence
                pattern = random.choice(self.simple_sentence_patterns)
                sentence = pattern.format(
                    noun=random.choice(self.medium_words),
                    adjective=random.choice(self.medium_words),
                    verb=random.choice(["develop", "create", "build", "design", "implement"])
                )
            else:
                # Compound sentence
                sentence = f"{random.choice(self.medium_words)} is important because it helps us {random.choice(['learn', 'grow', 'improve', 'succeed'])}."
            
            sentences.append(sentence)
        
        return " ".join(sentences)
    
    def generate_complex_text(self, length: int = 150) -> str:
        """Generate complex text with technical vocabulary."""
        sentences = []
        for _ in range(random.randint(5, 10)):
            if random.random() < 0.6:
                # Complex sentence
                pattern = random.choice(self.complex_sentence_patterns)
                sentence = pattern.format(
                    complex_noun=random.choice(self.complex_words),
                    technical_term=random.choice(self.technical_terms)
                )
            else:
                # Very complex sentence
                sentence = f"The {random.choice(self.complex_words)} {random.choice(self.technical_terms)} implementation demonstrates sophisticated {random.choice(self.complex_words)} capabilities through advanced {random.choice(self.technical_terms)} methodologies."
            
            sentences.append(sentence)
        
        return " ".join(sentences)
    
    def generate_text_sample(self, complexity_level: ComplexityLevel, 
                           category: str = "general") -> TextSample:
        """Generate a single text sample with specified complexity."""
        if complexity_level == ComplexityLevel.VERY_SIMPLE:
            text = self.generate_simple_text(30)
        elif complexity_level == ComplexityLevel.SIMPLE:
            text = self.generate_simple_text(50)
        elif complexity_level == ComplexityLevel.MEDIUM:
            text = self.generate_medium_text(100)
        elif complexity_level == ComplexityLevel.COMPLEX:
            text = self.generate_complex_text(150)
        else:  # VERY_COMPLEX
            text = self.generate_complex_text(200)
        
        # Add some variation
        if random.random() < 0.3:
            text += f" This demonstrates the importance of {random.choice(self.medium_words)}."
        
        word_count = len(text.split())
        sentence_count = len([s for s in text.split('.') if s.strip()])
        
        metadata = {
            "generated": True,
            "timestamp": random.randint(1000000000, 2000000000),
            "variation": random.random()
        }
        
        return TextSample(
            text=text,
            complexity_level=complexity_level,
            category=category,
            word_count=word_count,
            sentence_count=sentence_count,
            metadata=metadata
        )
    
    def generate_dataset(self, 
                        samples_per_level: int = 50,
                        categories: List[str] = None) -> List[TextSample]:
        """Generate a complete dataset with samples from all complexity levels."""
        if categories is None:
            categories = ["general", "technology", "science", "business", "education"]
        
        dataset = []
        
        for level in ComplexityLevel:
            for _ in range(samples_per_level):
                category = random.choice(categories)
                sample = self.generate_text_sample(level, category)
                dataset.append(sample)
        
        return dataset
    
    def generate_paired_dataset(self, 
                               samples_per_level: int = 25) -> List[Dict[str, str]]:
        """Generate paired dataset for complexity adjustment training."""
        paired_samples = []
        
        # Generate original texts
        original_samples = self.generate_dataset(samples_per_level)
        
        for sample in original_samples:
            # Create simplified version
            if sample.complexity_level in [ComplexityLevel.COMPLEX, ComplexityLevel.VERY_COMPLEX]:
                simplified = self.generate_text_sample(ComplexityLevel.SIMPLE, sample.category)
                paired_samples.append({
                    "original": sample.text,
                    "simplified": simplified.text,
                    "original_level": sample.complexity_level.value,
                    "target_level": "simple",
                    "category": sample.category
                })
            
            # Create enhanced version
            if sample.complexity_level in [ComplexityLevel.VERY_SIMPLE, ComplexityLevel.SIMPLE]:
                enhanced = self.generate_text_sample(ComplexityLevel.COMPLEX, sample.category)
                paired_samples.append({
                    "original": sample.text,
                    "enhanced": enhanced.text,
                    "original_level": sample.complexity_level.value,
                    "target_level": "complex",
                    "category": sample.category
                })
        
        return paired_samples


def save_dataset(dataset: List[TextSample], filepath: str) -> None:
    """Save dataset to JSON file."""
    data = []
    for sample in dataset:
        data.append({
            "text": sample.text,
            "complexity_level": sample.complexity_level.value,
            "category": sample.category,
            "word_count": sample.word_count,
            "sentence_count": sample.sentence_count,
            "metadata": sample.metadata
        })
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_dataset(filepath: str) -> List[TextSample]:
    """Load dataset from JSON file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    samples = []
    for item in data:
        sample = TextSample(
            text=item["text"],
            complexity_level=ComplexityLevel(item["complexity_level"]),
            category=item["category"],
            word_count=item["word_count"],
            sentence_count=item["sentence_count"],
            metadata=item["metadata"]
        )
        samples.append(sample)
    
    return samples


def main():
    """Main function for testing the synthetic data generator."""
    generator = SyntheticDataGenerator()
    
    print("Generating synthetic dataset...")
    dataset = generator.generate_dataset(samples_per_level=10)
    
    print(f"Generated {len(dataset)} samples")
    
    # Show examples from each complexity level
    for level in ComplexityLevel:
        samples = [s for s in dataset if s.complexity_level == level]
        if samples:
            print(f"\n{level.value.upper()} Example:")
            print(f"- {samples[0].text}")
            print(f"- Words: {samples[0].word_count}, Sentences: {samples[0].sentence_count}")
    
    # Generate paired dataset
    print("\nGenerating paired dataset...")
    paired_dataset = generator.generate_paired_dataset(samples_per_level=5)
    
    print(f"Generated {len(paired_dataset)} paired samples")
    
    # Show examples
    for i, pair in enumerate(paired_dataset[:3]):
        print(f"\nPair {i+1}:")
        print(f"Original ({pair['original_level']}): {pair['original']}")
        if 'simplified' in pair:
            print(f"Simplified: {pair['simplified']}")
        if 'enhanced' in pair:
            print(f"Enhanced: {pair['enhanced']}")


if __name__ == "__main__":
    main()
