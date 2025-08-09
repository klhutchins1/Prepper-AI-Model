"""
Base extractor class for document processing.
All format-specific extractors should inherit from this class.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import logging

logger = logging.getLogger(__name__)


class BaseExtractor(ABC):
    """Base class for all document extractors."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the extractor with configuration.
        
        Args:
            config: Configuration dictionary for the extractor
        """
        self.config = config or {}
        self.supported_extensions = []
        
    @abstractmethod
    def can_extract(self, file_path: Path) -> bool:
        """
        Check if this extractor can handle the given file.
        
        Args:
            file_path: Path to the file to check
            
        Returns:
            True if the extractor can handle this file type
        """
        pass
    
    @abstractmethod
    def extract_text(self, file_path: Path) -> str:
        """
        Extract text content from the document.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            Extracted text content
        """
        pass
    
    @abstractmethod
    def extract_images(self, file_path: Path, output_dir: Path) -> List[Path]:
        """
        Extract images from the document.
        
        Args:
            file_path: Path to the document file
            output_dir: Directory to save extracted images
            
        Returns:
            List of paths to extracted image files
        """
        pass
    
    @abstractmethod
    def extract_metadata(self, file_path: Path) -> Dict[str, Any]:
        """
        Extract metadata from the document.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            Dictionary containing document metadata
        """
        pass
    
    def extract_all(self, file_path: Path, output_dir: Path) -> Dict[str, Any]:
        """
        Extract all content from the document.
        
        Args:
            file_path: Path to the document file
            output_dir: Directory to save extracted content
            
        Returns:
            Dictionary containing extracted text, images, and metadata
        """
        if not self.can_extract(file_path):
            raise ValueError(f"Cannot extract file: {file_path}")
        
        try:
            # Create output directory if it doesn't exist
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Extract all components
            text = self.extract_text(file_path)
            images = self.extract_images(file_path, output_dir)
            metadata = self.extract_metadata(file_path)
            
            # Add processing metadata
            metadata.update({
                'extractor': self.__class__.__name__,
                'processing_timestamp': str(Path().stat().st_mtime),
                'original_file': str(file_path),
                'extracted_images_count': len(images)
            })
            
            return {
                'text': text,
                'images': images,
                'metadata': metadata
            }
            
        except Exception as e:
            logger.error(f"Error extracting content from {file_path}: {e}")
            raise
    
    def validate_file(self, file_path: Path) -> bool:
        """
        Validate that the file exists and is readable.
        
        Args:
            file_path: Path to the file to validate
            
        Returns:
            True if file is valid
        """
        if not file_path.exists():
            logger.error(f"File does not exist: {file_path}")
            return False
        
        if not file_path.is_file():
            logger.error(f"Path is not a file: {file_path}")
            return False
        
        if not file_path.stat().st_size > 0:
            logger.error(f"File is empty: {file_path}")
            return False
        
        return True

