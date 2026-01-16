"""
Configuration module for Text Complexity Adjustment project.

This module handles configuration management using YAML files and environment variables.
"""

import os
import yaml
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class ModelConfig:
    """Configuration for the transformer model."""
    model_name: str = "t5-small"
    device: Optional[str] = None
    use_cuda: bool = True
    max_length: int = 120
    temperature: float = 0.7
    num_return_sequences: int = 1


@dataclass
class AnalysisConfig:
    """Configuration for text analysis."""
    enable_readability_analysis: bool = True
    enable_lexical_diversity: bool = True
    enable_technical_term_detection: bool = True
    min_word_length_for_technical: int = 6
    complex_sentence_threshold: int = 20


@dataclass
class AppConfig:
    """Configuration for the application."""
    debug: bool = False
    log_level: str = "INFO"
    data_dir: str = "data"
    models_dir: str = "models"
    cache_dir: str = ".cache"


@dataclass
class Config:
    """Main configuration class."""
    model: ModelConfig
    analysis: AnalysisConfig
    app: AppConfig
    
    @classmethod
    def from_yaml(cls, config_path: str) -> 'Config':
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        return cls(
            model=ModelConfig(**config_dict.get('model', {})),
            analysis=AnalysisConfig(**config_dict.get('analysis', {})),
            app=AppConfig(**config_dict.get('app', {}))
        )
    
    def to_yaml(self, config_path: str) -> None:
        """Save configuration to YAML file."""
        config_dict = {
            'model': asdict(self.model),
            'analysis': asdict(self.analysis),
            'app': asdict(self.app)
        }
        
        with open(config_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, indent=2)
    
    @classmethod
    def from_env(cls) -> 'Config':
        """Load configuration from environment variables."""
        return cls(
            model=ModelConfig(
                model_name=os.getenv('MODEL_NAME', 't5-small'),
                device=os.getenv('DEVICE'),
                use_cuda=os.getenv('USE_CUDA', 'true').lower() == 'true',
                max_length=int(os.getenv('MAX_LENGTH', '120')),
                temperature=float(os.getenv('TEMPERATURE', '0.7')),
                num_return_sequences=int(os.getenv('NUM_RETURN_SEQUENCES', '1'))
            ),
            analysis=AnalysisConfig(
                enable_readability_analysis=os.getenv('ENABLE_READABILITY', 'true').lower() == 'true',
                enable_lexical_diversity=os.getenv('ENABLE_LEXICAL_DIVERSITY', 'true').lower() == 'true',
                enable_technical_term_detection=os.getenv('ENABLE_TECHNICAL_TERMS', 'true').lower() == 'true',
                min_word_length_for_technical=int(os.getenv('MIN_TECHNICAL_WORD_LENGTH', '6')),
                complex_sentence_threshold=int(os.getenv('COMPLEX_SENTENCE_THRESHOLD', '20'))
            ),
            app=AppConfig(
                debug=os.getenv('DEBUG', 'false').lower() == 'true',
                log_level=os.getenv('LOG_LEVEL', 'INFO'),
                data_dir=os.getenv('DATA_DIR', 'data'),
                models_dir=os.getenv('MODELS_DIR', 'models'),
                cache_dir=os.getenv('CACHE_DIR', '.cache')
            )
        )


def load_config(config_path: Optional[str] = None) -> Config:
    """
    Load configuration from file or environment variables.
    
    Args:
        config_path: Path to YAML configuration file
        
    Returns:
        Config object
    """
    if config_path and os.path.exists(config_path):
        return Config.from_yaml(config_path)
    else:
        return Config.from_env()


# Default configuration
DEFAULT_CONFIG = Config(
    model=ModelConfig(),
    analysis=AnalysisConfig(),
    app=AppConfig()
)
