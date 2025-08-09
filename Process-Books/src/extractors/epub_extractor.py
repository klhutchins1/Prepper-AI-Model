"""
EPUB document extractor using ebooklib.
"""

import ebooklib
from ebooklib import epub
from pathlib import Path
from typing import Dict, List, Optional, Any
import logging
from bs4 import BeautifulSoup
import re
import hashlib

from .base_extractor import BaseExtractor

logger = logging.getLogger(__name__)


class EPUBExtractor(BaseExtractor):
    """Extractor for EPUB documents."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.supported_extensions = ['.epub']
        
        # Configuration defaults
        self.config.setdefault('extract_images', True)
        self.config.setdefault('image_quality', 95)
        self.config.setdefault('clean_html', True)
        self.config.setdefault('remove_navigation', True)
        
    def can_extract(self, file_path: Path) -> bool:
        """Check if this extractor can handle the given EPUB file."""
        if not self.validate_file(file_path):
            return False
        
        return file_path.suffix.lower() in self.supported_extensions
    
    def extract_text(self, file_path: Path) -> str:
        """
        Extract text from EPUB.
        
        Args:
            file_path: Path to the EPUB file
            
        Returns:
            Extracted text content
        """
        try:
            book = epub.read_epub(file_path)
            text_parts = []
            
            # Get all text documents
            for item in book.get_items():
                if item.get_type() == ebooklib.ITEM_DOCUMENT:
                    content = item.get_content().decode('utf-8')
                    
                    if self.config.get('clean_html', True):
                        content = self._clean_html(content)
                    
                    if content.strip():
                        text_parts.append(content)
            
            return '\n\n'.join(text_parts)
            
        except Exception as e:
            logger.error(f"Error extracting text from {file_path}: {e}")
            raise
    
    def extract_images(self, file_path: Path, output_dir: Path) -> List[Path]:
        """
        Extract images from EPUB.
        
        Args:
            file_path: Path to the EPUB file
            output_dir: Directory to save extracted images
            
        Returns:
            List of paths to extracted image files
        """
        if not self.config.get('extract_images', True):
            return []
        
        extracted_images = []
        
        try:
            book = epub.read_epub(file_path)
            
            # Get all image items
            for item in book.get_items():
                if item.get_type() in [ebooklib.ITEM_IMAGE, ebooklib.ITEM_COVER]:
                    try:
                        # Get image data
                        img_data = item.get_content()
                        
                        # Generate filename
                        img_hash = hashlib.md5(img_data).hexdigest()[:8]
                        original_name = item.get_name()
                        extension = Path(original_name).suffix or '.jpg'
                        filename = f"img_{img_hash}{extension}"
                        output_path = output_dir / filename
                        
                        # Save image
                        with open(output_path, 'wb') as f:
                            f.write(img_data)
                        
                        extracted_images.append(output_path)
                        # Image extracted successfully
                        
                    except Exception as e:
                        logger.warning(f"Failed to extract image {item.get_name()}: {e}")
        
        except Exception as e:
            logger.error(f"Error extracting images from {file_path}: {e}")
        
        return extracted_images
    
    def extract_metadata(self, file_path: Path) -> Dict[str, Any]:
        """
        Extract metadata from EPUB.
        
        Args:
            file_path: Path to the EPUB file
            
        Returns:
            Dictionary containing EPUB metadata
        """
        metadata = {
            'file_type': 'EPUB',
            'file_size': file_path.stat().st_size,
            'title': '',
            'author': '',
            'language': '',
            'identifier': '',
            'publisher': '',
            'publication_date': '',
            'description': '',
            'subjects': [],
            'rights': ''
        }
        
        try:
            book = epub.read_epub(file_path)
            
            # Get DC metadata
            dc_metadata = book.get_metadata('DC', 'title')
            if dc_metadata:
                metadata['title'] = dc_metadata[0][0]
            
            dc_metadata = book.get_metadata('DC', 'creator')
            if dc_metadata:
                metadata['author'] = dc_metadata[0][0]
            
            dc_metadata = book.get_metadata('DC', 'language')
            if dc_metadata:
                metadata['language'] = dc_metadata[0][0]
            
            dc_metadata = book.get_metadata('DC', 'identifier')
            if dc_metadata:
                metadata['identifier'] = dc_metadata[0][0]
            
            dc_metadata = book.get_metadata('DC', 'publisher')
            if dc_metadata:
                metadata['publisher'] = dc_metadata[0][0]
            
            dc_metadata = book.get_metadata('DC', 'date')
            if dc_metadata:
                metadata['publication_date'] = dc_metadata[0][0]
            
            dc_metadata = book.get_metadata('DC', 'description')
            if dc_metadata:
                metadata['description'] = dc_metadata[0][0]
            
            dc_metadata = book.get_metadata('DC', 'subject')
            if dc_metadata:
                metadata['subjects'] = [item[0] for item in dc_metadata]
            
            dc_metadata = book.get_metadata('DC', 'rights')
            if dc_metadata:
                metadata['rights'] = dc_metadata[0][0]
        
        except Exception as e:
            logger.warning(f"Failed to extract metadata from {file_path}: {e}")
        
        return metadata
    
    def _clean_html(self, html_content: str) -> str:
        """
        Clean HTML content and extract text.
        
        Args:
            html_content: Raw HTML content
            
        Returns:
            Cleaned text content
        """
        if not html_content:
            return ""
        
        # Parse HTML
        soup = BeautifulSoup(html_content, 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()
        
        # Remove navigation elements if configured
        if self.config.get('remove_navigation', True):
            for nav in soup.find_all(['nav', 'header', 'footer']):
                nav.decompose()
        
        # Get text content
        text = soup.get_text()
        
        # Clean up whitespace
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = '\n'.join(chunk for chunk in chunks if chunk)
        
        # Remove excessive newlines
        text = re.sub(r'\n\s*\n', '\n\n', text)
        
        return text.strip()

