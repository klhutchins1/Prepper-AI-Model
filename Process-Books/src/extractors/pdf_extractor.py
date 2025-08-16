"""
PDF document extractor using multiple libraries for robust extraction.
"""

import fitz  # PyMuPDF
import pdfplumber
from pathlib import Path
from typing import Dict, List, Optional, Any
import logging
from PIL import Image
import io
import hashlib

from .base_extractor import BaseExtractor

logger = logging.getLogger(__name__)


class PDFExtractor(BaseExtractor):
    """Extractor for PDF documents."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.supported_extensions = ['.pdf']
        
        # Configuration defaults
        self.config.setdefault('use_pymupdf', True)
        self.config.setdefault('use_pdfplumber', True)
        self.config.setdefault('extract_images', True)
        self.config.setdefault('image_quality', 95)
        self.config.setdefault('min_image_size', 100)  # Minimum image size in pixels
        
    def can_extract(self, file_path: Path) -> bool:
        """Check if this extractor can handle the given PDF file."""
        if not self.validate_file(file_path):
            return False
        
        return file_path.suffix.lower() in self.supported_extensions
    
    def extract_text(self, file_path: Path) -> str:
        """
        Extract text from PDF using multiple methods for better coverage.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            Extracted text content
        """
        text_content = []
        
        # Try PyMuPDF first (faster and more reliable)
        if self.config.get('use_pymupdf', True):
            try:
                text_content.append(self._extract_text_pymupdf(file_path))
            except Exception as e:
                logger.warning(f"PyMuPDF extraction failed for {file_path}: {e}")
        
        # Try pdfplumber as backup (better for complex layouts)
        if self.config.get('use_pdfplumber', True):
            try:
                text_content.append(self._extract_text_pdfplumber(file_path))
            except Exception as e:
                logger.warning(f"pdfplumber extraction failed for {file_path}: {e}")
        
        # Combine and clean text
        combined_text = '\n\n'.join(filter(None, text_content))
        return self._clean_text(combined_text)
    
    def _extract_text_pymupdf(self, file_path: Path) -> str:
        """Extract text using PyMuPDF."""
        text_parts = []
        
        with fitz.open(file_path) as doc:
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text = page.get_text()
                if text.strip():
                    text_parts.append(text)
        
        return '\n\n'.join(text_parts)
    
    def _extract_text_pdfplumber(self, file_path: Path) -> str:
        """Extract text using pdfplumber."""
        text_parts = []
        
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text and text.strip():
                    text_parts.append(text)
        
        return '\n\n'.join(text_parts)
    
    def extract_images(self, file_path: Path, output_dir: Path) -> List[Path]:
        """
        Extract images from PDF using PyMuPDF.
        
        Args:
            file_path: Path to the PDF file
            output_dir: Directory to save extracted images
            
        Returns:
            List of paths to extracted image files
        """
        if not self.config.get('extract_images', True):
            return []
        
        extracted_images = []
        min_size = self.config.get('min_image_size', 100)
        
        try:
            with fitz.open(file_path) as doc:
                for page_num in range(len(doc)):
                    page = doc.load_page(page_num)
                    image_list = page.get_images()
                    
                    for img_index, img in enumerate(image_list):
                        try:
                            # Get image data
                            xref = img[0]
                            pix = fitz.Pixmap(doc, xref)
                            
                            # Skip small images
                            if pix.width < min_size or pix.height < min_size:
                                pix = None
                                continue
                            
                            # Convert to PIL Image
                            img_data = pix.tobytes("png")
                            pil_image = Image.open(io.BytesIO(img_data))
                            
                            # Generate filename
                            img_hash = hashlib.md5(img_data).hexdigest()[:8]
                            filename = f"page_{page_num+1}_img_{img_index+1}_{img_hash}.png"
                            
                            # Ensure output directory exists
                            output_dir.mkdir(parents=True, exist_ok=True)
                            output_path = output_dir / filename
                            
                            # Save image
                            pil_image.save(output_path, 'PNG', quality=self.config.get('image_quality', 95))
                            extracted_images.append(output_path)
                            
                            # Image extracted successfully
                            
                        except Exception as e:
                            logger.warning(f"Failed to extract image {img_index} from page {page_num}: {e}")
                        finally:
                            if 'pix' in locals():
                                pix = None
                                
        except Exception as e:
            logger.error(f"Error extracting images from {file_path}: {e}")
        
        return extracted_images
    
    def extract_metadata(self, file_path: Path) -> Dict[str, Any]:
        """
        Extract metadata from PDF.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            Dictionary containing PDF metadata
        """
        metadata = {
            'file_type': 'PDF',
            'file_size': file_path.stat().st_size,
            'pages': 0,
            'title': '',
            'author': '',
            'subject': '',
            'creator': '',
            'producer': '',
            'creation_date': '',
            'modification_date': ''
        }
        
        try:
            # Try PyMuPDF for metadata
            with fitz.open(file_path) as doc:
                metadata['pages'] = len(doc)
                
                # Get document metadata
                doc_metadata = doc.metadata
                if doc_metadata:
                    metadata.update({
                        'title': doc_metadata.get('title', ''),
                        'author': doc_metadata.get('author', ''),
                        'subject': doc_metadata.get('subject', ''),
                        'creator': doc_metadata.get('creator', ''),
                        'producer': doc_metadata.get('producer', ''),
                        'creation_date': doc_metadata.get('creationDate', ''),
                        'modification_date': doc_metadata.get('modDate', '')
                    })
        
        except Exception as e:
            logger.warning(f"Failed to extract metadata from {file_path}: {e}")
        
        return metadata
    
    def _clean_text(self, text: str) -> str:
        """
        Clean and normalize extracted text.
        
        Args:
            text: Raw extracted text
            
        Returns:
            Cleaned text
        """
        if not text:
            return ""
        
        # Remove excessive whitespace
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            # Remove excessive spaces
            line = ' '.join(line.split())
            if line.strip():
                cleaned_lines.append(line)
        
        # Join lines with proper spacing
        cleaned_text = '\n'.join(cleaned_lines)
        
        # Remove page numbers and headers/footers (basic heuristic)
        # This is a simple approach - more sophisticated cleaning can be added
        lines = cleaned_text.split('\n')
        filtered_lines = []
        
        for line in lines:
            # Skip lines that are just numbers (likely page numbers)
            if line.strip().isdigit() and len(line.strip()) < 4:
                continue
            # Skip very short lines that might be headers/footers
            if len(line.strip()) < 3:
                continue
            filtered_lines.append(line)
        
        return '\n'.join(filtered_lines)
    
    def get_extraction_quality_metrics(self, file_path: Path) -> Dict[str, float]:
        """
        Get quality metrics for the extraction process.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            Dictionary containing quality metrics
        """
        try:
            # Extract text and assess quality
            extracted_text = self.extract_text(file_path)
            
            if not extracted_text:
                return {
                    'text_length': 0,
                    'word_count': 0,
                    'quality_score': 0.0,
                    'confidence': 0.0
                }
            
            # Import quality processor
            from ..text_processor.text_quality_processor import TextQualityProcessor
            quality_processor = TextQualityProcessor(self.config)
            
            # Assess quality
            quality_report = quality_processor._assess_text_quality(extracted_text)
            
            return {
                'text_length': len(extracted_text),
                'word_count': len(extracted_text.split()),
                'quality_score': quality_report.overall_score,
                'confidence': quality_report.confidence,
                'readability_score': quality_report.readability_score,
                'spelling_score': quality_report.spelling_score
            }
            
        except Exception as e:
            logger.error(f"Error getting quality metrics: {e}")
            return {
                'text_length': 0,
                'word_count': 0,
                'quality_score': 0.0,
                'confidence': 0.0
            }

