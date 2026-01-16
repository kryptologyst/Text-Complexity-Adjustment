"""
Test suite for Text Complexity Adjustment project.

This module contains comprehensive tests for all components of the system.
"""

import pytest
import sys
import os
from unittest.mock import Mock, patch

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from text_complexity_adjuster import (
    TextComplexityAdjuster, 
    TextComplexityAnalyzer, 
    ComplexityLevel,
    TextComplexityMetrics
)
from data_generator import SyntheticDataGenerator, TextSample, ComplexityLevel as DataComplexityLevel
from config import Config, ModelConfig, AnalysisConfig, AppConfig


class TestTextComplexityAnalyzer:
    """Test cases for TextComplexityAnalyzer."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.analyzer = TextComplexityAnalyzer()
    
    def test_analyze_complexity_simple_text(self):
        """Test complexity analysis on simple text."""
        text = "The cat is big. It runs fast."
        metrics = self.analyzer.analyze_complexity(text)
        
        assert isinstance(metrics, TextComplexityMetrics)
        assert metrics.avg_sentence_length > 0
        assert metrics.avg_word_length > 0
        assert 0 <= metrics.lexical_diversity <= 1
        assert 0 <= metrics.readability_score <= 100
    
    def test_analyze_complexity_complex_text(self):
        """Test complexity analysis on complex text."""
        text = "The sophisticated implementation of advanced machine learning algorithms necessitates comprehensive understanding of multidimensional data structures."
        metrics = self.analyzer.analyze_complexity(text)
        
        assert isinstance(metrics, TextComplexityMetrics)
        assert metrics.avg_sentence_length > 0
        assert metrics.avg_word_length > 0
        assert metrics.technical_term_count > 0
    
    def test_analyze_complexity_empty_text(self):
        """Test complexity analysis on empty text."""
        text = ""
        metrics = self.analyzer.analyze_complexity(text)
        
        assert isinstance(metrics, TextComplexityMetrics)
        assert metrics.avg_sentence_length == 0
        assert metrics.avg_word_length == 0
        assert metrics.readability_score == 0
    
    def test_count_syllables(self):
        """Test syllable counting functionality."""
        assert self.analyzer._count_syllables("cat") == 1
        assert self.analyzer._count_syllables("computer") == 3
        assert self.analyzer._count_syllables("beautiful") == 3
        assert self.analyzer._count_syllables("a") == 1


class TestSyntheticDataGenerator:
    """Test cases for SyntheticDataGenerator."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.generator = SyntheticDataGenerator()
    
    def test_generate_simple_text(self):
        """Test simple text generation."""
        text = self.generator.generate_simple_text(50)
        assert isinstance(text, str)
        assert len(text) > 0
        assert len(text.split()) <= 50
    
    def test_generate_medium_text(self):
        """Test medium complexity text generation."""
        text = self.generator.generate_medium_text(100)
        assert isinstance(text, str)
        assert len(text) > 0
        assert len(text.split()) <= 100
    
    def test_generate_complex_text(self):
        """Test complex text generation."""
        text = self.generator.generate_complex_text(150)
        assert isinstance(text, str)
        assert len(text) > 0
        assert len(text.split()) <= 150
    
    def test_generate_text_sample(self):
        """Test text sample generation."""
        sample = self.generator.generate_text_sample(ComplexityLevel.SIMPLE, "test")
        
        assert isinstance(sample, TextSample)
        assert sample.complexity_level == ComplexityLevel.SIMPLE
        assert sample.category == "test"
        assert sample.word_count > 0
        assert sample.sentence_count > 0
        assert isinstance(sample.metadata, dict)
    
    def test_generate_dataset(self):
        """Test dataset generation."""
        dataset = self.generator.generate_dataset(samples_per_level=5)
        
        assert isinstance(dataset, list)
        assert len(dataset) == 5 * len(ComplexityLevel)
        
        # Check that all complexity levels are represented
        levels = set(sample.complexity_level for sample in dataset)
        assert len(levels) == len(ComplexityLevel)
    
    def test_generate_paired_dataset(self):
        """Test paired dataset generation."""
        paired_data = self.generator.generate_paired_dataset(samples_per_level=3)
        
        assert isinstance(paired_data, list)
        assert len(paired_data) > 0
        
        for pair in paired_data:
            assert 'original' in pair
            assert 'original_level' in pair
            assert 'target_level' in pair
            assert 'category' in pair
            assert pair['original_level'] != pair['target_level']


class TestConfig:
    """Test cases for configuration management."""
    
    def test_model_config_defaults(self):
        """Test ModelConfig default values."""
        config = ModelConfig()
        
        assert config.model_name == "t5-small"
        assert config.device is None
        assert config.use_cuda is True
        assert config.max_length == 120
        assert config.temperature == 0.7
        assert config.num_return_sequences == 1
    
    def test_analysis_config_defaults(self):
        """Test AnalysisConfig default values."""
        config = AnalysisConfig()
        
        assert config.enable_readability_analysis is True
        assert config.enable_lexical_diversity is True
        assert config.enable_technical_term_detection is True
        assert config.min_word_length_for_technical == 6
        assert config.complex_sentence_threshold == 20
    
    def test_app_config_defaults(self):
        """Test AppConfig default values."""
        config = AppConfig()
        
        assert config.debug is False
        assert config.log_level == "INFO"
        assert config.data_dir == "data"
        assert config.models_dir == "models"
        assert config.cache_dir == ".cache"
    
    def test_config_from_env(self):
        """Test configuration loading from environment variables."""
        with patch.dict(os.environ, {
            'MODEL_NAME': 't5-base',
            'USE_CUDA': 'false',
            'MAX_LENGTH': '150',
            'LOG_LEVEL': 'DEBUG'
        }):
            config = Config.from_env()
            
            assert config.model.model_name == 't5-base'
            assert config.model.use_cuda is False
            assert config.model.max_length == 150
            assert config.app.log_level == 'DEBUG'


class TestComplexityLevel:
    """Test cases for ComplexityLevel enum."""
    
    def test_complexity_level_values(self):
        """Test ComplexityLevel enum values."""
        assert ComplexityLevel.VERY_SIMPLE.value == "very_simple"
        assert ComplexityLevel.SIMPLE.value == "simple"
        assert ComplexityLevel.MEDIUM.value == "medium"
        assert ComplexityLevel.COMPLEX.value == "complex"
        assert ComplexityLevel.VERY_COMPLEX.value == "very_complex"
    
    def test_complexity_level_comparison(self):
        """Test ComplexityLevel comparison."""
        assert ComplexityLevel.SIMPLE != ComplexityLevel.COMPLEX
        assert ComplexityLevel.MEDIUM in ComplexityLevel


class TestTextComplexityMetrics:
    """Test cases for TextComplexityMetrics dataclass."""
    
    def test_text_complexity_metrics_creation(self):
        """Test TextComplexityMetrics creation."""
        metrics = TextComplexityMetrics(
            avg_sentence_length=10.5,
            avg_word_length=4.2,
            lexical_diversity=0.75,
            readability_score=65.0,
            technical_term_count=3,
            complex_sentence_ratio=0.2
        )
        
        assert metrics.avg_sentence_length == 10.5
        assert metrics.avg_word_length == 4.2
        assert metrics.lexical_diversity == 0.75
        assert metrics.readability_score == 65.0
        assert metrics.technical_term_count == 3
        assert metrics.complex_sentence_ratio == 0.2


# Integration tests
class TestIntegration:
    """Integration tests for the complete system."""
    
    @patch('text_complexity_adjuster.pipeline')
    @patch('text_complexity_adjuster.AutoTokenizer')
    @patch('text_complexity_adjuster.AutoModelForSeq2SeqLM')
    def test_text_complexity_adjuster_initialization(self, mock_model, mock_tokenizer, mock_pipeline):
        """Test TextComplexityAdjuster initialization with mocked dependencies."""
        # Mock the dependencies
        mock_tokenizer.from_pretrained.return_value = Mock()
        mock_model.from_pretrained.return_value = Mock()
        mock_pipeline.return_value = Mock()
        
        # Initialize the adjuster
        adjuster = TextComplexityAdjuster()
        
        # Verify initialization
        assert adjuster.model_name == "t5-small"
        assert adjuster.analyzer is not None
        assert adjuster.pipeline is not None
    
    def test_end_to_end_workflow(self):
        """Test complete end-to-end workflow."""
        # Generate synthetic data
        generator = SyntheticDataGenerator()
        sample = generator.generate_text_sample(ComplexityLevel.MEDIUM, "test")
        
        # Analyze complexity
        analyzer = TextComplexityAnalyzer()
        metrics = analyzer.analyze_complexity(sample.text)
        
        # Verify results
        assert isinstance(metrics, TextComplexityMetrics)
        assert metrics.readability_score >= 0
        assert metrics.readability_score <= 100


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
