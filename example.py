#!/usr/bin/env python3
"""
Example script demonstrating Text Complexity Adjustment functionality.

This script shows how to use the TextComplexityAdjuster for various text processing tasks.
"""

import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from text_complexity_adjuster import TextComplexityAdjuster, ComplexityLevel
from data_generator import SyntheticDataGenerator


def main():
    """Main example function."""
    print("🚀 Text Complexity Adjustment - Example Usage")
    print("=" * 50)
    
    # Initialize the adjuster
    print("Loading model...")
    adjuster = TextComplexityAdjuster()
    print("✅ Model loaded successfully!")
    print()
    
    # Example 1: Complex text simplification
    print("📝 Example 1: Simplifying Complex Text")
    print("-" * 40)
    
    complex_text = """
    The implementation of sophisticated machine learning algorithms necessitates 
    comprehensive understanding of multidimensional data structures and advanced 
    statistical methodologies to optimize predictive accuracy and computational efficiency.
    """
    
    print(f"Original: {complex_text.strip()}")
    
    # Analyze original complexity
    original_metrics = adjuster.analyzer.analyze_complexity(complex_text)
    print(f"Original Readability Score: {original_metrics.readability_score:.1f}")
    
    # Simplify the text
    simplified_results = adjuster.simplify_text(complex_text, ComplexityLevel.SIMPLE)
    simplified_text = simplified_results[0]['text']
    
    print(f"Simplified: {simplified_text}")
    
    # Analyze simplified complexity
    simplified_metrics = adjuster.analyzer.analyze_complexity(simplified_text)
    print(f"Simplified Readability Score: {simplified_metrics.readability_score:.1f}")
    print()
    
    # Example 2: Simple text enhancement
    print("📝 Example 2: Enhancing Simple Text")
    print("-" * 40)
    
    simple_text = "The cat runs fast. It likes to play."
    
    print(f"Original: {simple_text}")
    
    # Analyze original complexity
    original_metrics = adjuster.analyzer.analyze_complexity(simple_text)
    print(f"Original Readability Score: {original_metrics.readability_score:.1f}")
    
    # Enhance the text
    enhanced_results = adjuster.enhance_complexity(simple_text, ComplexityLevel.COMPLEX)
    enhanced_text = enhanced_results[0]['text']
    
    print(f"Enhanced: {enhanced_text}")
    
    # Analyze enhanced complexity
    enhanced_metrics = adjuster.analyzer.analyze_complexity(enhanced_text)
    print(f"Enhanced Readability Score: {enhanced_metrics.readability_score:.1f}")
    print()
    
    # Example 3: Batch processing
    print("📝 Example 3: Batch Processing")
    print("-" * 40)
    
    texts = [
        "Machine learning is important for data analysis.",
        "The algorithm processes information quickly.",
        "Natural language processing helps computers understand text."
    ]
    
    print("Processing multiple texts...")
    batch_results = adjuster.batch_adjust(texts, ComplexityLevel.SIMPLE)
    
    for i, result in enumerate(batch_results):
        if result and 'error' not in result[0]:
            print(f"Text {i+1}: {result[0]['text']}")
        else:
            print(f"Text {i+1}: Error processing")
    print()
    
    # Example 4: Synthetic data generation
    print("📝 Example 4: Synthetic Data Generation")
    print("-" * 40)
    
    generator = SyntheticDataGenerator()
    
    # Generate samples from different complexity levels
    for level in ComplexityLevel:
        sample = generator.generate_text_sample(level, "example")
        print(f"{level.value.upper()}: {sample.text}")
        print(f"  Words: {sample.word_count}, Sentences: {sample.sentence_count}")
    print()
    
    # Example 5: Complexity comparison
    print("📝 Example 5: Complexity Comparison")
    print("-" * 40)
    
    comparison = adjuster.compare_complexity(complex_text, simplified_text)
    
    print("Complexity Changes:")
    print(f"Readability: {comparison['readability_change']:+.1f}")
    print(f"Sentence Length: {comparison['sentence_length_change']:+.1f}")
    print(f"Word Length: {comparison['word_length_change']:+.1f}")
    print(f"Lexical Diversity: {comparison['lexical_diversity_change']:+.3f}")
    print(f"Technical Terms: {comparison['technical_term_change']:+d}")
    print(f"Complex Sentences: {comparison['complex_sentence_change']:+.1%}")
    print()
    
    print("🎉 All examples completed successfully!")
    print("\nTo run the web interface, use:")
    print("streamlit run web_app/app.py")
    print("\nTo use the command line interface, use:")
    print("python cli.py --help")


if __name__ == "__main__":
    main()
