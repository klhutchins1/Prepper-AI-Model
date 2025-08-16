"""
OCR-based PDF extractor that uses the existing MultiOCRProcessor.
Extracts images from PDFs and runs OCR on them using the established OCR pipeline.
"""

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Any
import fitz  # PyMuPDF

from .base_extractor import BaseExtractor

# Import existing OCR processor
try:
    from ..ocr.multi_ocr_processor import MultiOCRProcessor
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False

logger = logging.getLogger(__name__)


class OCRPDFExtractor(BaseExtractor):
    """OCR-based PDF extractor using existing MultiOCRProcessor."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.supported_extensions = ['.pdf']
        
        # OCR settings
        self.config.setdefault('ocr_timeout', 60)
        self.config.setdefault('ocr_max_retries', 3)
        self.config.setdefault('ocr_languages', ['en'])
        self.config.setdefault('ocr_confidence_threshold', 0.5)
        self.config.setdefault('ocr_page_limit', 50)  # Limit pages for performance
        self.config.setdefault('ocr_skip_pages_with_text', True)  # Skip pages that already have text
        
        # Initialize OCR processor using existing system
        if OCR_AVAILABLE:
            try:
                self.ocr_processor = MultiOCRProcessor(self.config)
                logger.info("[SUCCESS] OCR PDF extractor initialized with MultiOCRProcessor")
            except Exception as e:
                logger.warning(f"[WARNING] MultiOCRProcessor initialization failed: {e}")
                self.ocr_processor = None
        else:
            self.ocr_processor = None
            logger.warning("OCR processor not available - OCR PDF extractor will not work")
    
    def can_extract(self, file_path: Path) -> bool:
        """Check if this extractor can handle the given PDF file."""
        if not self.validate_file(file_path):
            return False
        
        if file_path.suffix.lower() not in self.supported_extensions:
            return False
        
        # Check if OCR is available
        if not OCR_AVAILABLE or not self.ocr_processor:
            return False
        
        return True
    
    def extract_text(self, file_path: Path) -> str:
        """Extract text from PDF using OCR on extracted images."""
        if not self.can_extract(file_path):
            logger.warning(f"OCR PDF extractor cannot handle file: {file_path}")
            return ""
        
        try:
            logger.info(f"[OCR] Starting OCR extraction for {file_path.name}")
            start_time = time.time()
            
            # Extract images from PDF
            import tempfile
            temp_dir = Path(tempfile.gettempdir()) / "ocr_pdf_extractor"
            temp_dir.mkdir(exist_ok=True)
            extracted_images = self.extract_images(file_path, temp_dir)
            
            if not extracted_images:
                logger.warning(f"[OCR] No images extracted from {file_path.name}")
                return ""
            
            # Run OCR on extracted images
            ocr_texts = []
            for image_path in extracted_images:
                try:
                    logger.debug(f"[OCR] Processing image: {image_path.name}")
                    
                    # Use existing OCR processor
                    ocr_result = self.ocr_processor.extract_text_from_image(
                        image_path,
                        timeout=self.config.get('ocr_timeout', 60)
                    )
                    
                    if ocr_result and 'text' in ocr_result:
                        # Get the best text result
                        best_text = self._get_best_ocr_text(ocr_result)
                        if best_text:
                            ocr_texts.append(best_text)
                            logger.debug(f"[OCR] Extracted {len(best_text)} characters from {image_path.name}")
                    
                except Exception as e:
                    logger.warning(f"[OCR] Error processing image {image_path.name}: {e}")
                    continue
            
            # Combine all OCR texts
            final_text = '\n\n'.join(ocr_texts)
            
            processing_time = time.time() - start_time
            logger.info(f"[OCR] OCR extraction completed in {processing_time:.2f}s")
            logger.info(f"[OCR] Extracted {len(final_text)} characters from {len(ocr_texts)} images")
            
            return final_text
            
        except Exception as e:
            logger.error(f"[OCR] OCR extraction failed: {e}")
            return ""
    
    def _get_best_ocr_text(self, ocr_result: Dict[str, Any]) -> str:
        """Get the best text result from OCR output."""
        try:
            if 'text' in ocr_result:
                text_data = ocr_result['text']
                
                # If it's a list of results, find the best one
                if isinstance(text_data, list):
                    best_text = ""
                    best_confidence = 0.0
                    
                    for item in text_data:
                        if isinstance(item, dict):
                            text = item.get('text', '')
                            confidence = item.get('confidence', 0.0)
                            
                            if confidence > best_confidence and len(text) > len(best_text):
                                best_text = text
                                best_confidence = confidence
                        elif isinstance(item, str) and len(item) > len(best_text):
                            best_text = item
                    
                    return best_text
                elif isinstance(text_data, str):
                    return text_data
            
            return ""
            
        except Exception as e:
            logger.warning(f"[OCR] Error getting best OCR text: {e}")
            return ""
    
    def extract_metadata(self, file_path: Path) -> Dict[str, Any]:
        """Extract metadata from PDF."""
        try:
            pdf_document = fitz.open(file_path)
            
            metadata = {
                'title': pdf_document.metadata.get('title', ''),
                'author': pdf_document.metadata.get('author', ''),
                'subject': pdf_document.metadata.get('subject', ''),
                'creator': pdf_document.metadata.get('creator', ''),
                'producer': pdf_document.metadata.get('producer', ''),
                'creation_date': pdf_document.metadata.get('creationDate', ''),
                'modification_date': pdf_document.metadata.get('modDate', ''),
                'page_count': len(pdf_document),
                'extraction_method': 'ocr_pdf_extractor'
            }
            
            pdf_document.close()
            return metadata
            
        except Exception as e:
            logger.error(f"[OCR] Error extracting metadata: {e}")
            return {}
    
    def extract_images(self, file_path: Path, output_dir: Path) -> List[Path]:
        """Extract images from PDF."""
        try:
            pdf_document = fitz.open(file_path)
            extracted_images = []
            
            # Limit pages for performance
            max_pages = min(len(pdf_document), self.config.get('ocr_page_limit', 50))
            
            for page_num in range(max_pages):
                page = pdf_document[page_num]
                
                # Check if page already has text (skip if configured)
                if self.config.get('ocr_skip_pages_with_text', True):
                    existing_text = page.get_text().strip()
                    if existing_text:
                        logger.debug(f"[OCR] Page {page_num + 1} has existing text, skipping")
                        continue
                
                image_list = page.get_images()
                
                for img_index, img in enumerate(image_list):
                    try:
                        xref = img[0]
                        base_image = pdf_document.extract_image(xref)
                        image_bytes = base_image["image"]
                        
                        # Save image
                        image_filename = f"page_{page_num + 1}_image_{img_index + 1}.png"
                        image_path = output_dir / image_filename
                        
                        with open(image_path, "wb") as f:
                            f.write(image_bytes)
                        
                        extracted_images.append(image_path)
                        logger.debug(f"[OCR] Extracted image: {image_filename}")
                        
                    except Exception as e:
                        logger.warning(f"[OCR] Error extracting image {img_index} from page {page_num + 1}: {e}")
                        continue
            
            pdf_document.close()
            logger.info(f"[OCR] Extracted {len(extracted_images)} images from PDF")
            return extracted_images
            
        except Exception as e:
            logger.error(f"[OCR] Error extracting images: {e}")
            return []
    
    def get_extraction_quality_metrics(self, file_path: Path) -> Dict[str, float]:
        """Get quality metrics for the OCR extraction process."""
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
            logger.error(f"[OCR] Error getting quality metrics: {e}")
            return {
                'text_length': 0,
                'word_count': 0,
                'quality_score': 0.0,
                'confidence': 0.0
            }
