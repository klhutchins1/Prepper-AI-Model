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
                    config = ConfigManager._resolve_paths(config, script_dir)
                    
                    return config
            except Exception as e:
                logger.warning(f"Failed to load config from {default_config}: {e}")
        
        # Default configuration with centralized data structure
        logger.info("Using default configuration with centralized data structure")
        script_dir = Path(__file__).parent.parent
        return ConfigManager._get_default_config(script_dir)
    
    @staticmethod
    def _resolve_paths(config: Dict, script_dir: Path) -> Dict:
        """Resolve relative paths to absolute paths."""
        # Define path mappings for centralized data structure
        path_mappings = {
            'input_dir': '../data/documents/raw',
            'output_dir': '../data/documents/processed',
            'metadata_dir': '../data/metadata',
            'enhanced_dir': '../data/documents/enhanced',
            'rag_ready_dir': '../data/documents/rag_ready',
            'cleaned_dir': '../data/documents/cleaned'
        }
        
        # Update paths to use centralized structure if they exist in config
        for key, default_path in path_mappings.items():
            if key in config:
                # If the path is relative, make it absolute relative to script directory
                if not Path(config[key]).is_absolute():
                    config[key] = str(script_dir / config[key])
            else:
                # Add missing paths with centralized defaults
                config[key] = str(script_dir / default_path)
        
        return config
    
    @staticmethod
    def _get_default_config(script_dir: Path) -> Dict:
        """Get default configuration with centralized data structure."""
        return {
            'input_dir': str(script_dir / '../data/documents/raw'),
            'output_dir': str(script_dir / '../data/documents/processed'),
            'metadata_dir': str(script_dir / '../data/metadata'),
            'enhanced_dir': str(script_dir / '../data/documents/enhanced'),
            'rag_ready_dir': str(script_dir / '../data/documents/rag_ready'),
            'cleaned_dir': str(script_dir / '../data/documents/cleaned'),
            'max_workers': 4,
            'batch_size': 10,
            'suppress_pytorch_warnings': True,
            'use_quorum_for_pdfs': True,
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
                },
                'marker': {
                    'marker_path': 'auto',
                    'use_llm': False,
                    'force_ocr': False,
                    'debug': False,
                    'workers': 1,
                    'max_pages': None,
                    'output_format': 'markdown',
                    'enable_quorum_validation': True,
                    'quorum_threshold': 0.7,
                    'fallback_to_other_extractors': True
                }
            },
            'quorum_processing': {
                'enabled': True,
                'quorum_threshold': 0.7,
                'min_methods_for_quorum': 2,
                'min_quality_threshold': 0.5,
                'enable_quality_filtering': True,
                'method_weights': {
                    'marker': 1.0,
                    'pdf_extractor': 0.8,
                    'epub_extractor': 0.8
                },
                'similarity_weights': {
                    'jaccard_similarity': 0.7,
                    'character_similarity': 0.3
                }
            },
            'rag_cleaning': {
                'enabled': True,
                'min_chunk_length': 50,
                'max_chunk_length': 2000,
                'min_word_count': 10,
                'min_quality_score': 0.3,
                'cleaning_patterns': {
                    'remove_excessive_newlines': True,
                    'fix_spacing': True,
                    'clean_ocr_artifacts': True,
                    'fix_punctuation': True,
                    'clean_bullet_points': True
                },
                'quality_filters': {
                    'exclude_copyright_notices': True,
                    'exclude_page_numbers': True,
                    'exclude_table_of_contents': True,
                    'exclude_bibliography': True,
                    'exclude_index': True
                },
                'content_optimization': {
                    'sort_by_quality': True,
                    'maintain_metadata': True,
                    'generate_content_hashes': True,
                    'deduplicate_chunks': True
                }
            },
            'text_processing': {
                'remove_headers_footers': True,
                'remove_page_numbers': True,
                'normalize_whitespace': True,
                'remove_special_chars': False,
                'min_chunk_size': 100,
                'max_line_length': 1000,
                'detect_chapters': True,
                'detect_sections': True,
                'detect_headings': True,
                'extract_metadata': True,
                'extract_isbn': True,
                'extract_dates': True,
                'categorize_content': True,
                'confidence_threshold': 0.7
            },
            'text_quality': {
                'min_quality_score': 0.6,
                'enable_spell_check': True,
                'enable_grammar_check': True,
                'enable_language_validation': True,
                'enable_ocr_correction': True,
                'use_quality_threshold': True,
                'enable_text_version_selection': True,
                'quality_weights': {
                    'readability': 0.2,
                    'spelling': 0.3,
                    'grammar': 0.2,
                    'coherence': 0.15,
                    'word_quality': 0.15
                }
            },
            'ocr': {
                'enabled': True,
                'use_multi_ocr': True,
                'use_content_detection': True,
                'language': 'eng',
                'confidence_threshold': 30,
                'use_tesseract': True,
                'use_easyocr': True,
                'use_paddleocr': False,
                'preprocess_image': True,
                'min_text_length': 3,
                'timeout_seconds': 30,
                'max_retries': 2,
                'suppress_warnings': False,
                'min_image_size': 50,
                'max_image_size': 5000,
                'consensus_threshold': 0.7,
                'min_agreement': 2,
                'enable_spell_check': True,
                'enable_context_validation': True,
                'engine_weights': {
                    'tesseract': 1.0,
                    'easyocr': 1.0,
                    'paddleocr': 1.2
                },
                'content_detection': {
                    'text_ratio_threshold': 0.1,
                    'edge_density_threshold': 0.05,
                    'contour_density_threshold': 0.02,
                    'color_variance_threshold': 1000,
                    'min_text_confidence': 0.5,
                    'min_text_length': 10,
                    'text_weight': 0.6,
                    'drawing_weight': 0.4
                }
            },
            'page_combination': {
                'enabled': True,
                'vertical_margin': 0,
                'max_page_width': 2000,
                'max_page_height': 3000,
                'min_fragments_for_combination': 2,
                'suppress_warnings': True
            },
            'logging': {
                'level': 'INFO',
                'file': 'processing.log',
                'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                'suppress_warnings': True
            },
            'image_processing': {
                'extract_images': True,
                'optimize_images': True,
                'categorize_images': True,
                'generate_metadata': True,
                'max_width': 2000,
                'max_height': 2000,
                'quality': 75,
                'format': 'JPEG',
                'confidence_threshold': 0.6,
                'use_quorum_detection': True,
                'quorum_threshold': 0.6,
                'method_weights': {
                    'feature_based': 1.0,
                    'texture_analysis': 0.8,
                    'shape_analysis': 0.9,
                    'color_analysis': 0.7,
                    'edge_analysis': 0.85,
                    'pattern_recognition': 0.95,
                    'frequency_analysis': 0.9,
                    'histogram_analysis': 0.8,
                    'contour_analysis': 0.95,
                    'symmetry_analysis': 0.7,
                    'gradient_analysis': 0.85,
                    'entropy_analysis': 0.9
                }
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
        
        # Validate that directories exist or can be created
        directory_keys = ['input_dir', 'output_dir', 'metadata_dir', 'enhanced_dir', 'rag_ready_dir', 'cleaned_dir']
        for key in directory_keys:
            if key in config:
                path = Path(config[key])
                if not path.exists():
                    try:
                        path.mkdir(parents=True, exist_ok=True)
                        logger.info(f"Created directory: {path}")
                    except Exception as e:
                        logger.error(f"Failed to create directory {path}: {e}")
                        return False
        
        return True
    
    @staticmethod
    def save_config(config: Dict, config_path: Path) -> bool:
        """Save configuration to file."""
        try:
            config_path.parent.mkdir(parents=True, exist_ok=True)
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=2)
            logger.info(f"Configuration saved to: {config_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to save configuration: {e}")
            return False
    
    @staticmethod
    def get_data_directories(config: Dict) -> Dict[str, Path]:
        """Get all data directories from configuration."""
        directories = {}
        
        # Standard directories
        for key in ['input_dir', 'output_dir', 'metadata_dir', 'enhanced_dir', 'rag_ready_dir', 'cleaned_dir']:
            if key in config:
                directories[key] = Path(config[key])
        
        return directories
    
    @staticmethod
    def ensure_directories_exist(config: Dict) -> bool:
        """Ensure all configured directories exist."""
        try:
            directories = ConfigManager.get_data_directories(config)
            
            for name, path in directories.items():
                if not path.exists():
                    path.mkdir(parents=True, exist_ok=True)
                    logger.info(f"Created directory: {name} -> {path}")
            
            return True
        except Exception as e:
            logger.error(f"Failed to ensure directories exist: {e}")
            return False
