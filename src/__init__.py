"""
Text Complexity Adjustment Package

A modern, AI-powered tool for adjusting text complexity using state-of-the-art transformer models.
"""

__version__ = "1.0.0"
__author__ = "AI Assistant"
__email__ = "ai@example.com"

from .text_complexity_adjuster import (
    TextComplexityAdjuster,
    TextComplexityAnalyzer,
    TextComplexityMetrics,
    ComplexityLevel
)

from .config import Config, ModelConfig, AnalysisConfig, AppConfig
from .data_generator import SyntheticDataGenerator, TextSample

__all__ = [
    "TextComplexityAdjuster",
    "TextComplexityAnalyzer", 
    "TextComplexityMetrics",
    "ComplexityLevel",
    "Config",
    "ModelConfig",
    "AnalysisConfig", 
    "AppConfig",
    "SyntheticDataGenerator",
    "TextSample"
]
