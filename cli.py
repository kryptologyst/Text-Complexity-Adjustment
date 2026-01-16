#!/usr/bin/env python3
"""
Command Line Interface for Text Complexity Adjustment.

This module provides a command-line interface for the text complexity adjustment tool.
"""

import argparse
import sys
import os
import json
from typing import List, Dict

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from text_complexity_adjuster import TextComplexityAdjuster, ComplexityLevel
from data_generator import SyntheticDataGenerator, save_dataset


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description="Text Complexity Adjustment Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Simplify text
  python cli.py --simplify "The implementation of novel algorithms" --level simple
  
  # Enhance text complexity
  python cli.py --enhance "The cat runs fast" --level complex
  
  # Analyze text complexity
  python cli.py --analyze "This is a complex sentence with technical terms."
  
  # Generate synthetic dataset
  python cli.py --generate-dataset --samples 50 --output data/synthetic.json
  
  # Batch process from file
  python cli.py --batch-file input.txt --level simple --output results.json
        """
    )
    
    # Main operation arguments
    operation_group = parser.add_mutually_exclusive_group(required=True)
    operation_group.add_argument(
        '--simplify', 
        metavar='TEXT',
        help='Text to simplify'
    )
    operation_group.add_argument(
        '--enhance', 
        metavar='TEXT',
        help='Text to enhance'
    )
    operation_group.add_argument(
        '--analyze', 
        metavar='TEXT',
        help='Text to analyze'
    )
    operation_group.add_argument(
        '--adjust',
        metavar='TEXT',
        help='Text to adjust to target level'
    )
    operation_group.add_argument(
        '--generate-dataset',
        action='store_true',
        help='Generate synthetic dataset'
    )
    operation_group.add_argument(
        '--batch-file',
        metavar='FILE',
        help='Process texts from file'
    )
    
    # Configuration arguments
    parser.add_argument(
        '--level',
        choices=['very_simple', 'simple', 'medium', 'complex', 'very_complex'],
        default='simple',
        help='Target complexity level (default: simple)'
    )
    parser.add_argument(
        '--model',
        default='t5-small',
        help='Model to use (default: t5-small)'
    )
    parser.add_argument(
        '--max-length',
        type=int,
        default=120,
        help='Maximum output length (default: 120)'
    )
    parser.add_argument(
        '--device',
        choices=['cpu', 'cuda', 'auto'],
        default='auto',
        help='Device to use (default: auto)'
    )
    
    # Dataset generation arguments
    parser.add_argument(
        '--samples',
        type=int,
        default=50,
        help='Number of samples per complexity level (default: 50)'
    )
    parser.add_argument(
        '--categories',
        nargs='+',
        default=['general', 'technology'],
        help='Categories for dataset generation (default: general technology)'
    )
    
    # Output arguments
    parser.add_argument(
        '--output',
        metavar='FILE',
        help='Output file for results'
    )
    parser.add_argument(
        '--format',
        choices=['json', 'text', 'csv'],
        default='text',
        help='Output format (default: text)'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Verbose output'
    )
    
    args = parser.parse_args()
    
    # Initialize adjuster
    try:
        device = None if args.device == 'auto' else args.device
        adjuster = TextComplexityAdjuster(
            model_name=args.model,
            device=device,
            use_cuda=(args.device == 'auto' or args.device == 'cuda')
        )
        if args.verbose:
            print(f"Loaded model: {args.model}")
            print(f"Using device: {adjuster.device}")
    except Exception as e:
        print(f"Error loading model: {e}", file=sys.stderr)
        sys.exit(1)
    
    # Process operations
    results = []
    
    if args.simplify:
        complexity_level = ComplexityLevel(args.level)
        result = adjuster.simplify_text(args.simplify, complexity_level, args.max_length)
        results.append({
            'operation': 'simplify',
            'original': args.simplify,
            'result': result[0]['text'],
            'target_level': args.level
        })
    
    elif args.enhance:
        complexity_level = ComplexityLevel(args.level)
        result = adjuster.enhance_complexity(args.enhance, complexity_level, args.max_length)
        results.append({
            'operation': 'enhance',
            'original': args.enhance,
            'result': result[0]['text'],
            'target_level': args.level
        })
    
    elif args.adjust:
        complexity_level = ComplexityLevel(args.level)
        result = adjuster.adjust_complexity(args.adjust, complexity_level, args.max_length)
        results.append({
            'operation': 'adjust',
            'original': args.adjust,
            'result': result[0]['text'],
            'target_level': args.level
        })
    
    elif args.analyze:
        metrics = adjuster.analyzer.analyze_complexity(args.analyze)
        results.append({
            'operation': 'analyze',
            'text': args.analyze,
            'metrics': {
                'readability_score': metrics.readability_score,
                'avg_sentence_length': metrics.avg_sentence_length,
                'avg_word_length': metrics.avg_word_length,
                'lexical_diversity': metrics.lexical_diversity,
                'technical_term_count': metrics.technical_term_count,
                'complex_sentence_ratio': metrics.complex_sentence_ratio
            }
        })
    
    elif args.generate_dataset:
        generator = SyntheticDataGenerator()
        dataset = generator.generate_dataset(args.samples, args.categories)
        
        if args.output:
            save_dataset(dataset, args.output)
            print(f"Generated dataset saved to {args.output}")
        else:
            # Display sample
            print(f"Generated {len(dataset)} samples")
            for level in ComplexityLevel:
                samples = [s for s in dataset if s.complexity_level == level]
                if samples:
                    print(f"\n{level.value.upper()} Example:")
                    print(f"- {samples[0].text}")
    
    elif args.batch_file:
        try:
            with open(args.batch_file, 'r', encoding='utf-8') as f:
                texts = [line.strip() for line in f if line.strip()]
            
            complexity_level = ComplexityLevel(args.level)
            batch_results = adjuster.batch_adjust(texts, complexity_level, args.max_length)
            
            for i, result in enumerate(batch_results):
                if result and 'error' not in result[0]:
                    results.append({
                        'index': i,
                        'original': texts[i],
                        'result': result[0]['text'],
                        'target_level': args.level
                    })
                else:
                    results.append({
                        'index': i,
                        'original': texts[i],
                        'error': 'Processing failed'
                    })
        
        except FileNotFoundError:
            print(f"Error: File {args.batch_file} not found", file=sys.stderr)
            sys.exit(1)
        except Exception as e:
            print(f"Error processing batch file: {e}", file=sys.stderr)
            sys.exit(1)
    
    # Output results
    if results:
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                if args.format == 'json':
                    json.dump(results, f, indent=2, ensure_ascii=False)
                elif args.format == 'csv':
                    import pandas as pd
                    df = pd.DataFrame(results)
                    df.to_csv(f, index=False)
                else:
                    for result in results:
                        f.write(f"{json.dumps(result, ensure_ascii=False)}\n")
            print(f"Results saved to {args.output}")
        else:
            # Display results
            for result in results:
                if result['operation'] == 'analyze':
                    print(f"\nText Analysis:")
                    print(f"Text: {result['text']}")
                    print(f"Readability Score: {result['metrics']['readability_score']:.1f}")
                    print(f"Avg Sentence Length: {result['metrics']['avg_sentence_length']:.1f}")
                    print(f"Avg Word Length: {result['metrics']['avg_word_length']:.1f}")
                    print(f"Lexical Diversity: {result['metrics']['lexical_diversity']:.3f}")
                    print(f"Technical Terms: {result['metrics']['technical_term_count']}")
                    print(f"Complex Sentences: {result['metrics']['complex_sentence_ratio']:.1%}")
                else:
                    print(f"\n{result['operation'].title()} Result:")
                    print(f"Original: {result['original']}")
                    print(f"Result: {result['result']}")
                    print(f"Target Level: {result['target_level']}")


if __name__ == "__main__":
    main()
