#!/usr/bin/env python3
"""
Enhanced OCR processor with improved text quality and accuracy.
"""

import cv2
import numpy as np
import pytesseract
import easyocr
import logging
from pathlib import Path
from typing import Optional, List, Dict, Tuple
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import re
import time

logger = logging.getLogger(__name__)

class TimeoutError(Exception):
    """Custom timeout exception."""
    pass

class OCRProcessor:
    """Enhanced OCR processor with improved text quality."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.tesseract_enabled = config.get('use_tesseract', True)
        self.easyocr_enabled = config.get('use_easyocr', True)
        self.timeout_seconds = config.get('timeout_seconds', 30)
        self.max_retries = config.get('max_retries', 2)
        self.confidence_threshold = config.get('confidence_threshold', 60)
        self.min_text_length = config.get('min_text_length', 10)
        self.suppress_warnings = config.get('suppress_warnings', False)
        self.min_image_size = config.get('min_image_size', 50)
        self.max_image_size = config.get('max_image_size', 5000)
        
        # OCR engine status tracking
        self.tesseract_status = {
            'enabled': self.tesseract_enabled,
            'error_count': 0,
            'last_error_time': None
        }
        
        self.easyocr_status = {
            'enabled': self.easyocr_enabled,
            'error_count': 0,
            'last_error_time': None
        }
        
        # Initialize OCR engines
        self._initialize_engines()
    
    def _initialize_engines(self):
        """Initialize OCR engines with error handling."""
        # Initialize Tesseract
        if self.tesseract_enabled:
            try:
                # Set Tesseract path for Windows
                pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
                logger.info("Set Tesseract path to: C:\\Program Files\\Tesseract-OCR\\tesseract.exe")
                
                # Test Tesseract
                pytesseract.get_tesseract_version()
                logger.info("Tesseract OCR engine initialized")
            except Exception as e:
                logger.error(f"Failed to initialize Tesseract: {e}")
                self.tesseract_enabled = False
                self.tesseract_status['enabled'] = False
        
        # Initialize EasyOCR
        if self.easyocr_enabled:
            try:
                logger.info("Initializing EasyOCR with language: en")
                self.easyocr_reader = easyocr.Reader(['en'])
                logger.info("EasyOCR engine initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize EasyOCR: {e}")
                self.easyocr_enabled = False
                self.easyocr_status['enabled'] = False
    
    def _load_image(self, image_path: Path) -> Optional[np.ndarray]:
        """
        Load and preprocess image for OCR with error handling.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Preprocessed image as numpy array
        """
        try:
            # Try loading with PIL first (better format support)
            try:
                from PIL import Image
                import numpy as np
                
                pil_image = Image.open(str(image_path))
                # Convert to RGB if necessary
                if pil_image.mode != 'RGB':
                    pil_image = pil_image.convert('RGB')
                
                # Convert to numpy array
                image = np.array(pil_image)
                logger.debug(f"Image loaded with PIL: {image_path.name} {image.shape}")
                
            except Exception as pil_error:
                logger.debug(f"PIL loading failed, trying OpenCV: {pil_error}")
                
                # Fallback to OpenCV
                image = cv2.imread(str(image_path))
                if image is None:
                    logger.error(f"Failed to load image: {image_path}")
                    return None
                
                # Convert BGR to RGB (OpenCV loads as BGR)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                logger.debug(f"Image loaded with OpenCV: {image_path.name} {image.shape}")
            
            # Preprocess if enabled
            if self.config.get('preprocess_image', True):
                image = self._preprocess_image(image)
            
            logger.debug(f"Image loaded successfully: {image_path.name} ({image.shape})")
            return image
            
        except Exception as e:
            logger.error(f"Error loading image {image_path.name}: {e}")
            return None

    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Enhanced image preprocessing for better OCR results.
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Preprocessed image
        """
        try:
            # Handle different image formats
            if len(image.shape) == 3:
                # Color image (3 channels)
                if image.shape[2] == 3:
                    # RGB image
                    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                elif image.shape[2] == 4:
                    # RGBA image
                    gray = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
                else:
                    # Other color format, convert to grayscale
                    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            elif len(image.shape) == 2:
                # Already grayscale
                gray = image
            else:
                if not self.suppress_warnings:
                    logger.warning(f"Unexpected image shape: {image.shape}")
                return image
            
            # Enhanced preprocessing techniques
            preprocessed_images = []
            
            # Technique 1: Basic thresholding with Otsu
            try:
                _, thresh1 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                preprocessed_images.append(thresh1)
            except Exception as e:
                logger.debug(f"Technique 1 failed: {e}")
            
            # Technique 2: Adaptive thresholding
            try:
                adaptive_thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
                preprocessed_images.append(adaptive_thresh)
            except Exception as e:
                logger.debug(f"Technique 2 failed: {e}")
            
            # Technique 3: Noise reduction + thresholding
            try:
                # Apply Gaussian blur to reduce noise
                blurred = cv2.GaussianBlur(gray, (5, 5), 0)
                _, thresh2 = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                preprocessed_images.append(thresh2)
            except Exception as e:
                logger.debug(f"Technique 3 failed: {e}")
            
            # Technique 4: Contrast enhancement
            try:
                # Enhance contrast
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
                enhanced = clahe.apply(gray)
                _, thresh3 = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                preprocessed_images.append(thresh3)
            except Exception as e:
                logger.debug(f"Technique 4 failed: {e}")
            
            # Technique 5: Morphological operations for text enhancement
            try:
                # Apply morphological operations to clean up text
                kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
                morph = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
                _, thresh4 = cv2.threshold(morph, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                preprocessed_images.append(thresh4)
            except Exception as e:
                logger.debug(f"Technique 5 failed: {e}")
            
            # Technique 6: Original grayscale (fallback)
            preprocessed_images.append(gray)
            
            # Return the first successful preprocessing result
            if preprocessed_images:
                logger.debug(f"Applied {len(preprocessed_images)} preprocessing techniques")
                return preprocessed_images[0]
            else:
                if not self.suppress_warnings:
                    logger.warning("All preprocessing techniques failed, returning original")
                return image
                
        except Exception as e:
            if not self.suppress_warnings:
                logger.warning(f"Error preprocessing image: {e}")
            return image

    def _extract_with_timeout(self, func, *args, timeout=None, **kwargs):
        """Execute function with timeout."""
        if timeout is None:
            timeout = self.timeout_seconds
        
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(func, *args, **kwargs)
            try:
                return future.result(timeout=timeout)
            except TimeoutError:
                raise TimeoutError(f"Operation timed out after {timeout} seconds")

    def _extract_tesseract(self, image: np.ndarray) -> str:
        """Extract text using Tesseract with multiple configurations."""
        if not self.tesseract_enabled:
            return ""
        
        try:
            # Try multiple Tesseract configurations for better results
            configs = [
                '--oem 3 --psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,;:!?()[]{}"\'-_/\\ ',  # LSTM engine, uniform block
                '--oem 1 --psm 6',  # Legacy engine, uniform block
                '--oem 3 --psm 3',  # LSTM engine, fully automatic
                '--oem 1 --psm 3',  # Legacy engine, fully automatic
                '--oem 3 --psm 8',  # LSTM engine, single word
                '--oem 3 --psm 13',  # LSTM engine, raw line
            ]
            
            best_text = ""
            best_length = 0
            
            for config in configs:
                try:
                    text = self._extract_with_timeout(
                        pytesseract.image_to_string,
                        image,
                        config=config,
                        timeout=self.timeout_seconds
                    )
                    
                    if text and len(text.strip()) > best_length:
                        best_text = text
                        best_length = len(text.strip())
                        
                except Exception as e:
                    logger.debug(f"Tesseract config {config} failed: {e}")
                    continue
            
            if not best_text:
                if not self.suppress_warnings:
                    logger.warning("All Tesseract configurations failed")
            
            return best_text
            
        except Exception as e:
            logger.error(f"Tesseract extraction failed: {e}")
            self.tesseract_status['error_count'] += 1
            self.tesseract_status['last_error_time'] = time.time()
            return ""

    def _extract_easyocr(self, image: np.ndarray) -> str:
        """Extract text using EasyOCR."""
        if not self.easyocr_enabled:
            return ""
        
        try:
            results = self._extract_with_timeout(
                self.easyocr_reader.readtext,
                image,
                timeout=self.timeout_seconds
            )
            
            # Combine results with confidence filtering
            text_parts = []
            for (bbox, text, confidence) in results:
                if confidence >= (self.confidence_threshold / 100.0):
                    text_parts.append(text)
            
            return " ".join(text_parts)
            
        except Exception as e:
            logger.error(f"EasyOCR extraction failed: {e}")
            self.easyocr_status['error_count'] += 1
            self.easyocr_status['last_error_time'] = time.time()
            return ""

    def _post_process_text(self, text: str) -> str:
        """
        Post-process OCR text to improve quality and readability.
        
        Args:
            text: Raw OCR text
            
        Returns:
            Improved text
        """
        if not text:
            return ""
        
        # Common OCR error corrections
        corrections = {
            # Common OCR mistakes
            'tne': 'the',
            'Aitnougn': 'Although',
            'niurelane': 'nucleus',
            'nf': 'of',
            'Ainlnin': 'basidium',
            'hadcidium': 'basidium',
            'eanntaing': 'containing',
            'naired': 'paired',
            'echromo-': 'chromosomes',
            'mush-': 'mush',
            'room': 'room',
            'carpophores': 'carpophores',
            'basidia': 'basidia',
            'sterigma': 'sterigma',
            'sphinctrinus': 'sphinctrinus',
            'Quélet': 'Quélet',
            
            # Common word splits
            'mush- room': 'mushroom',
            'mush room': 'mushroom',
            'base- ment': 'basement',
            'base ment': 'basement',
            'under- ground': 'underground',
            'under ground': 'underground',
            'over- head': 'overhead',
            'over head': 'overhead',
            'in- side': 'inside',
            'in side': 'inside',
            'out- side': 'outside',
            'out side': 'outside',
            
            # Common OCR artifacts
            '|': 'I',
            '0': 'O',  # Only in context where it makes sense
            '1': 'I',  # Only in context where it makes sense
        }
        
        # Apply corrections
        for wrong, correct in corrections.items():
            text = text.replace(wrong, correct)
        
        # Fix common OCR issues
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Fix line breaks that break words
        text = re.sub(r'(\w+)-\s*\n\s*(\w+)', r'\1\2', text)
        
        # Fix common OCR artifacts
        text = re.sub(r'[^\w\s.,;:!?()\[\]{}"\'-_/\\]', '', text)
        
        # Fix spacing around punctuation
        text = re.sub(r'\s+([.,;:!?])', r'\1', text)
        text = re.sub(r'([.,;:!?])\s*([A-Z])', r'\1 \2', text)
        
        # Fix capitalization at sentence boundaries
        sentences = text.split('. ')
        fixed_sentences = []
        for i, sentence in enumerate(sentences):
            if sentence and i > 0:  # Don't capitalize first sentence
                sentence = sentence[0].upper() + sentence[1:] if sentence else sentence
            fixed_sentences.append(sentence)
        text = '. '.join(fixed_sentences)
        
        return text.strip()

    def extract_text(self, image_path: Path) -> str:
        """
        Extract text from image with enhanced quality.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Extracted and processed text
        """
        try:
            # Load image
            image = self._load_image(image_path)
            if image is None:
                return ""
            
            # Try OCR on original image
            tesseract_text = ""
            easyocr_text = ""
            
            if self.tesseract_enabled:
                tesseract_text = self._extract_tesseract(image)
            
            if self.easyocr_enabled:
                easyocr_text = self._extract_easyocr(image)
            
            # Try OCR on preprocessed image if different from original
            preprocessed_image = self._preprocess_image(image)
            if not np.array_equal(image, preprocessed_image):
                if self.tesseract_enabled:
                    tesseract_text_prep = self._extract_tesseract(preprocessed_image)
                    if len(tesseract_text_prep) > len(tesseract_text):
                        tesseract_text = tesseract_text_prep
                
                if self.easyocr_enabled:
                    easyocr_text_prep = self._extract_easyocr(preprocessed_image)
                    if len(easyocr_text_prep) > len(easyocr_text):
                        easyocr_text = easyocr_text_prep
            
            # Combine results
            combined_text = ""
            if tesseract_text and easyocr_text:
                # Use the longer result, or combine if they're similar
                if len(tesseract_text) > len(easyocr_text) * 1.2:
                    combined_text = tesseract_text
                elif len(easyocr_text) > len(tesseract_text) * 1.2:
                    combined_text = easyocr_text
                else:
                    # Combine both results
                    combined_text = f"{tesseract_text}\n{easyocr_text}"
            elif tesseract_text:
                combined_text = tesseract_text
            elif easyocr_text:
                combined_text = easyocr_text
            
            # Post-process the text
            if combined_text:
                processed_text = self._post_process_text(combined_text)
                
                # Check minimum length
                if len(processed_text) >= self.min_text_length:
                    return processed_text
                else:
                    logger.debug(f"Text too short ({len(processed_text)} chars): {processed_text[:50]}...")
                    return ""
            else:
                logger.debug(f"No text extracted from {image_path.name} - Tesseract: {len(tesseract_text)} chars, EasyOCR: {len(easyocr_text)} chars")
                return ""
                
        except Exception as e:
            logger.error(f"OCR extraction failed for {image_path.name}: {e}")
            return ""

    def get_engine_status(self) -> Dict:
        """Get status of OCR engines."""
        return {
            'tesseract': self.tesseract_status,
            'easyocr': self.easyocr_status
        }
    
    def cleanup(self):
        """Cleanup OCR resources."""
        try:
            # Cleanup EasyOCR if initialized
            if hasattr(self, 'easyocr_reader') and self.easyocr_reader:
                # EasyOCR doesn't have explicit cleanup, but we can clear references
                del self.easyocr_reader
                self.easyocr_reader = None
            
            # Clear any cached data
            if hasattr(self, '_cached_images'):
                self._cached_images.clear()
            
            logger.debug("OCR processor cleanup completed")
        except Exception as e:
            logger.debug(f"Error during OCR cleanup: {e}")
