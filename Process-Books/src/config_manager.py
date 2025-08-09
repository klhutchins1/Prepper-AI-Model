"""
Configuration management for the document processing system.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class ConfigManager:
    """Manages configuration loading and validation."""
    
    @staticmethod
    def load_config(config_path: Optional[Path] = None) -> Dict:
        """Load configuration from file or use defaults."""
        # Try to load from specified config path
        if config_path and config_path.exists():
            with open(config_path, 'r') as f:
                return json.load(f)
        
        # Try to load from default config location
        default_config = Path(__file__).parent.parent / 'config' / 'default_config.json'
        if default_config.exists():
            try:
                with open(default_config, 'r') as f:
                    logger.info(f"Loaded configuration from: {default_config}")
                    config = json.load(f)
                    
                    # Make relative paths absolute relative to the script directory
                    script_dir = Path(__file__).parent.parent
                    if 'output_dir' in config and not Path(config['output_dir']).is_absolute():
                        config['output_dir'] = str(script_dir / config['output_dir'])
                    if 'metadata_dir' in config and not Path(config['metadata_dir']).is_absolute():
                        config['metadata_dir'] = str(script_dir / config['metadata_dir'])
                    
                    return config
            except Exception as e:
                logger.warning(f"Failed to load config from {default_config}: {e}")
        
        # Default configuration
        logger.info("Using default configuration")
        # Get the script directory to make paths relative to it
        script_dir = Path(__file__).parent.parent
        return {
            'input_dir': str(script_dir / 'data/raw'),
            'output_dir': str(script_dir / 'data/processed'),
            'metadata_dir': str(script_dir / 'data/metadata'),
            'max_workers': 4,
            'batch_size': 10,
            'suppress_pytorch_warnings': True,
            'extractors': {
                'pdf': {
                    'use_pymupdf': True,
                    'use_pdfplumber': True,
                    'extract_images': True,
                    'image_quality': 95,
                    'min_image_size': 100
                },
                'epub': {
                    'extract_images': True,
                    'clean_html': True,
                    'remove_navigation': True
                }
            },
            'text_processing': {
                'remove_headers_footers': True,
                'remove_page_numbers': True,
                'normalize_whitespace': True,
                'min_chunk_size': 100
            },
            'ocr': {
                'enabled': True,
                'language': 'eng',
                'confidence_threshold': 60,
                'use_tesseract': True,
                'use_easyocr': True,
                'preprocess_image': True,
                'min_text_length': 10,
                'timeout_seconds': 30,
                'max_retries': 2
            },
            'page_combination': {
                'enabled': True,
                'vertical_margin': 0,
                'max_page_width': 2000,
                'max_page_height': 3000
            }
        }
    
    @staticmethod
    def validate_config(config: Dict) -> bool:
        """Validate configuration and return True if valid."""
        required_keys = ['input_dir', 'output_dir', 'metadata_dir', 'max_workers', 'batch_size']
        
        for key in required_keys:
            if key not in config:
                logger.error(f"Missing required configuration key: {key}")
                return False
        
        # Validate numeric values
        if not isinstance(config.get('max_workers'), int) or config['max_workers'] < 1:
            logger.error("max_workers must be a positive integer")
            return False
        
        if not isinstance(config.get('batch_size'), int) or config['batch_size'] < 1:
            logger.error("batch_size must be a positive integer")
            return False
        
        return True
    
    @staticmethod
    def save_config(config: Dict, path: Path) -> bool:
        """Save configuration to file."""
        try:
            with open(path, 'w') as f:
                json.dump(config, f, indent=2)
            logger.info(f"Configuration saved to: {path}")
            return True
        except Exception as e:
            logger.error(f"Failed to save configuration: {e}")
            return False
