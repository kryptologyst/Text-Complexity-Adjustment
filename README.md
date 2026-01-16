# Text Complexity Adjustment

AI-powered tool for adjusting text complexity using state-of-the-art transformer models. This project provides both programmatic APIs and a user-friendly web interface for simplifying or enhancing text complexity.

## Features

- **AI-Powered Text Adjustment**: Uses transformer models (T5) for intelligent text complexity modification
- **Multiple Complexity Levels**: Support for very simple, simple, medium, complex, and very complex text levels
- **Comprehensive Analysis**: Detailed text complexity metrics including readability scores, lexical diversity, and technical term analysis
- **Web Interface**: Streamlit-based web application for easy interaction
- **Batch Processing**: Process multiple texts simultaneously
- **Synthetic Data Generation**: Generate synthetic datasets for testing and training
- **Modern Architecture**: Type hints, comprehensive logging, configuration management, and clean code structure

## Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-compatible GPU (optional, for faster processing)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Text-Complexity-Adjustment.git
cd Text-Complexity-Adjustment
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Download NLTK data (if not already downloaded):
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
```

## Quick Start

### Command Line Usage

```python
from src.text_complexity_adjuster import TextComplexityAdjuster, ComplexityLevel

# Initialize the adjuster
adjuster = TextComplexityAdjuster()

# Your text
text = "The implementation of novel algorithms into systems engineering aims to optimize multi-dimensional data streams for better efficiency."

# Simplify the text
simplified = adjuster.simplify_text(text, ComplexityLevel.SIMPLE)
print(f"Simplified: {simplified[0]['text']}")

# Enhance the text
enhanced = adjuster.enhance_complexity(text, ComplexityLevel.COMPLEX)
print(f"Enhanced: {enhanced[0]['text']}")

# Analyze complexity
metrics = adjuster.analyzer.analyze_complexity(text)
print(f"Readability Score: {metrics.readability_score:.1f}")
```

### Web Interface

1. Start the Streamlit app:
```bash
streamlit run web_app/app.py
```

2. Open your browser to `http://localhost:8501`

3. Load the model using the sidebar and start adjusting text complexity!

## Project Structure

```
text-complexity-adjustment/
├── src/                          # Source code
│   ├── text_complexity_adjuster.py  # Main adjustment logic
│   ├── config.py                    # Configuration management
│   └── data_generator.py            # Synthetic data generation
├── web_app/                      # Web interface
│   └── app.py                    # Streamlit application
├── data/                         # Data storage
├── models/                       # Model storage
├── tests/                        # Test files
├── config/                       # Configuration files
├── requirements.txt              # Python dependencies
├── .gitignore                    # Git ignore rules
└── README.md                     # This file
```

## API Reference

### TextComplexityAdjuster

Main class for adjusting text complexity.

#### Methods

- `simplify_text(text, target_level, max_length, num_return_sequences)`: Simplify text to target complexity level
- `enhance_complexity(text, target_level, max_length, num_return_sequences)`: Enhance text complexity
- `adjust_complexity(text, target_level, max_length, num_return_sequences)`: Automatically adjust complexity
- `batch_adjust(texts, target_level, max_length)`: Process multiple texts
- `compare_complexity(original_text, adjusted_text)`: Compare complexity metrics

### ComplexityLevel Enum

- `VERY_SIMPLE`: Very simple language
- `SIMPLE`: Simple language
- `MEDIUM`: Medium complexity
- `COMPLEX`: Complex language
- `VERY_COMPLEX`: Very complex language

### TextComplexityMetrics

Data class containing complexity analysis results:

- `avg_sentence_length`: Average sentence length
- `avg_word_length`: Average word length
- `lexical_diversity`: Type-token ratio
- `readability_score`: Readability score (0-100)
- `technical_term_count`: Number of technical terms
- `complex_sentence_ratio`: Ratio of complex sentences

## Configuration

The application supports configuration through YAML files or environment variables.

### Environment Variables

- `MODEL_NAME`: Transformer model name (default: "t5-small")
- `DEVICE`: Device to use ("cuda" or "cpu")
- `USE_CUDA`: Enable CUDA if available (default: true)
- `MAX_LENGTH`: Maximum text length (default: 120)
- `TEMPERATURE`: Generation temperature (default: 0.7)
- `LOG_LEVEL`: Logging level (default: "INFO")

### YAML Configuration

Create a `config.yaml` file:

```yaml
model:
  model_name: "t5-small"
  device: null
  use_cuda: true
  max_length: 120
  temperature: 0.7
  num_return_sequences: 1

analysis:
  enable_readability_analysis: true
  enable_lexical_diversity: true
  enable_technical_term_detection: true
  min_word_length_for_technical: 6
  complex_sentence_threshold: 20

app:
  debug: false
  log_level: "INFO"
  data_dir: "data"
  models_dir: "models"
  cache_dir: ".cache"
```

## Examples

### Basic Text Simplification

```python
from src.text_complexity_adjuster import TextComplexityAdjuster, ComplexityLevel

adjuster = TextComplexityAdjuster()

# Complex text
complex_text = "The sophisticated implementation of advanced machine learning algorithms necessitates comprehensive understanding of multidimensional data structures."

# Simplify
result = adjuster.simplify_text(complex_text, ComplexityLevel.SIMPLE)
print(result[0]['text'])
# Output: "The implementation of machine learning algorithms needs understanding of data structures."
```

### Batch Processing

```python
texts = [
    "The algorithm processes data efficiently.",
    "Machine learning models require extensive training.",
    "Natural language processing involves complex linguistic analysis."
]

results = adjuster.batch_adjust(texts, ComplexityLevel.SIMPLE)
for i, result in enumerate(results):
    print(f"Text {i+1}: {result[0]['text']}")
```

### Complexity Analysis

```python
# Analyze text complexity
metrics = adjuster.analyzer.analyze_complexity(text)

print(f"Readability Score: {metrics.readability_score:.1f}")
print(f"Average Sentence Length: {metrics.avg_sentence_length:.1f}")
print(f"Lexical Diversity: {metrics.lexical_diversity:.3f}")
print(f"Technical Terms: {metrics.technical_term_count}")
```

### Synthetic Data Generation

```python
from src.data_generator import SyntheticDataGenerator

generator = SyntheticDataGenerator()

# Generate dataset
dataset = generator.generate_dataset(samples_per_level=50)

# Generate paired dataset for training
paired_data = generator.generate_paired_dataset(samples_per_level=25)
```

## Web Interface Features

The Streamlit web interface provides:

1. **Single Text Adjustment**: Adjust individual texts with real-time complexity analysis
2. **Batch Processing**: Upload files and process multiple texts
3. **Dataset Generator**: Create synthetic datasets for testing
4. **History & Analytics**: View processing history and analytics
5. **Interactive Charts**: Visualize complexity metrics and changes

## Advanced Usage

### Custom Model Configuration

```python
# Use a different model
adjuster = TextComplexityAdjuster(
    model_name="t5-base",  # or "t5-large" for better quality
    device="cuda",
    use_cuda=True
)
```

### Fine-tuning Support

The codebase is designed to support fine-tuning on custom datasets:

```python
# Generate training data
generator = SyntheticDataGenerator()
paired_data = generator.generate_paired_dataset(samples_per_level=100)

# Save for fine-tuning
import json
with open('training_data.json', 'w') as f:
    json.dump(paired_data, f, indent=2)
```

## Testing

Run the test suite:

```bash
pytest tests/ -v
```

Run with coverage:

```bash
pytest tests/ --cov=src --cov-report=html
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Hugging Face Transformers library
- Streamlit for the web interface
- NLTK for natural language processing utilities
- The T5 model authors for the pre-trained models

## Troubleshooting

### Common Issues

1. **CUDA out of memory**: Reduce `max_length` or use CPU
2. **Model loading errors**: Check internet connection and model availability
3. **NLTK data missing**: Run the NLTK download commands
4. **Import errors**: Ensure all dependencies are installed

### Performance Tips

- Use GPU for faster processing
- Adjust `max_length` based on your needs
- Use batch processing for multiple texts
- Consider using larger models (t5-base, t5-large) for better quality

## Roadmap

- [ ] Support for more transformer models (GPT, BART, etc.)
- [ ] Fine-tuning capabilities
- [ ] Multi-language support
- [ ] Advanced visualization features
- [ ] API endpoint for integration
- [ ] Docker containerization
- [ ] Performance optimizations
# Text-Complexity-Adjustment
