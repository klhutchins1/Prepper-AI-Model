"""
Multi-OCR processor with result comparison and error correction.
"""

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from difflib import SequenceMatcher
import re

from .ocr_processor import OCRProcessor
from .content_detector import ContentDetector

logger = logging.getLogger(__name__)


class MultiOCRProcessor:
    """Multi-OCR processor with result comparison and error correction."""
    
    def __init__(self, config: Dict):
        """
        Initialize multi-OCR processor.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.engines = {}
        self.engine_weights = {
            'tesseract': 1.0,
            'easyocr': 1.0,
            'paddleocr': 1.2  # Slightly higher weight for PaddleOCR if available
        }
        
        # Initialize OCR engines
        self._initialize_engines()
        
        # Consensus settings
        self.min_confidence = config.get('min_confidence', 0.3)
        self.consensus_threshold = config.get('consensus_threshold', 0.7)
        self.min_agreement = config.get('min_agreement', 2)  # Minimum engines that must agree
        
        # Error correction settings
        self.enable_spell_check = config.get('enable_spell_check', True)
        self.enable_context_validation = config.get('enable_context_validation', True)
        
        # Initialize content detector if enabled
        self.content_detector = None
        if config.get('use_content_detection', False):
            content_config = config.get('content_detection', {})
            self.content_detector = ContentDetector(content_config)
            logger.info("Content detector initialized")
    
    def _initialize_engines(self):
        """Initialize available OCR engines."""
        try:
            # Initialize Tesseract
            if self.config.get('use_tesseract', True):
                self.engines['tesseract'] = OCRProcessor({
                    **self.config,
                    'use_tesseract': True,
                    'use_easyocr': False
                })
                logger.info("Tesseract OCR engine initialized")
        except Exception as e:
            logger.warning(f"Failed to initialize Tesseract: {e}")
        
        try:
            # Initialize EasyOCR
            if self.config.get('use_easyocr', True):
                self.engines['easyocr'] = OCRProcessor({
                    **self.config,
                    'use_tesseract': False,
                    'use_easyocr': True
                })
                logger.info("EasyOCR engine initialized")
        except Exception as e:
            logger.warning(f"Failed to initialize EasyOCR: {e}")
        
        try:
            # Try to initialize PaddleOCR (optional)
            if self.config.get('use_paddleocr', False):
                self.engines['paddleocr'] = self._initialize_paddleocr()
                logger.info("PaddleOCR engine initialized")
        except Exception as e:
            logger.debug(f"PaddleOCR not available: {e}")
        
        if not self.engines:
            raise ValueError("No OCR engines could be initialized")
        
        logger.info(f"Initialized {len(self.engines)} OCR engines: {list(self.engines.keys())}")
    
    def _initialize_paddleocr(self):
        """Initialize PaddleOCR engine."""
        try:
            from paddleocr import PaddleOCR
            return PaddleOCR(use_angle_cls=True, lang='en', show_log=False)
        except ImportError:
            logger.debug("PaddleOCR not installed - skipping")
            return None
    
    def extract_text(self, image_path: Path) -> Dict:
        """
        Extract text using multiple OCR engines and compare results.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Dictionary containing:
            - final_text: Best consensus text
            - confidence: Overall confidence score
            - engine_results: Individual engine results
            - corrections: Applied corrections
            - image_reference: Reference to source image
            - content_detection: Content type detection results
        """
        start_time = time.time()
        
        # First, detect content type if enabled
        content_detection = None
        if self.content_detector:
            content_detection = self.content_detector.detect_content_type(image_path)
            
            # If content is classified as drawing, skip OCR
            if content_detection['content_type'].value == 'drawing':
                logger.info(f"Skipping OCR for {image_path.name} - classified as drawing")
                return {
                    'final_text': '',
                    'confidence': 0.0,
                    'engine_results': {},
                    'consensus_method': 'content_detection_skip',
                    'corrections': [],
                    'image_reference': str(image_path),
                    'processing_time': time.time() - start_time,
                    'engines_used': [],
                    'content_detection': content_detection
                }
        
        # Extract text from all engines
        engine_results = {}
        for engine_name, engine in self.engines.items():
            try:
                if engine_name == 'paddleocr' and hasattr(engine, 'ocr'):
                    # PaddleOCR has different API
                    text = self._extract_paddleocr_text(engine, image_path)
                else:
                    text = engine.extract_text(image_path)
                
                engine_results[engine_name] = {
                    'text': text,
                    'length': len(text),
                    'confidence': self._calculate_engine_confidence(text),
                    'processing_time': time.time() - start_time
                }
                
            except Exception as e:
                logger.warning(f"Engine {engine_name} failed: {e}")
                engine_results[engine_name] = {
                    'text': '',
                    'length': 0,
                    'confidence': 0.0,
                    'error': str(e)
                }
        
        # Compare and consensus
        consensus_result = self._build_consensus(engine_results)
        
        # Error correction
        if consensus_result['final_text']:
            corrected_text = self._apply_error_correction(consensus_result['final_text'])
            consensus_result['final_text'] = corrected_text
        
        # Add metadata
        consensus_result['image_reference'] = str(image_path)
        consensus_result['processing_time'] = time.time() - start_time
        consensus_result['engines_used'] = list(self.engines.keys())
        consensus_result['content_detection'] = content_detection
        
        return consensus_result
    
    def _extract_paddleocr_text(self, paddle_engine, image_path: Path) -> str:
        """Extract text using PaddleOCR."""
        try:
            result = paddle_engine.ocr(str(image_path), cls=True)
            if result and result[0]:
                # Extract text from results
                texts = []
                for line in result[0]:
                    if line and len(line) >= 2:
                        text = line[1][0]  # Text content
                        confidence = line[1][1]  # Confidence score
                        if confidence >= self.min_confidence:
                            texts.append(text)
                return ' '.join(texts)
            return ""
        except Exception as e:
            logger.warning(f"PaddleOCR extraction failed: {e}")
            return ""
    
    def _calculate_engine_confidence(self, text: str) -> float:
        """Calculate confidence score for engine result."""
        if not text:
            return 0.0
        
        # Basic confidence based on text characteristics
        confidence = 0.5  # Base confidence
        
        # Length factor (longer text = higher confidence)
        length_factor = min(len(text) / 100, 1.0)
        confidence += length_factor * 0.2
        
        # Word count factor
        word_count = len(text.split())
        word_factor = min(word_count / 20, 1.0)
        confidence += word_factor * 0.1
        
        # Character quality factor (ratio of alphanumeric to total)
        alphanumeric = sum(1 for c in text if c.isalnum())
        if len(text) > 0:
            char_quality = alphanumeric / len(text)
            confidence += char_quality * 0.2
        
        return min(confidence, 1.0)
    
    def _build_consensus(self, engine_results: Dict) -> Dict:
        """
        Build consensus from multiple engine results.
        
        Args:
            engine_results: Results from all engines
            
        Returns:
            Consensus result dictionary
        """
        # Filter out empty results
        valid_results = {
            name: result for name, result in engine_results.items()
            if result['text'] and result['confidence'] > 0
        }
        
        if not valid_results:
            return {
                'final_text': '',
                'confidence': 0.0,
                'engine_results': engine_results,
                'consensus_method': 'no_valid_results',
                'corrections': []
            }
        
        if len(valid_results) == 1:
            # Only one engine succeeded
            engine_name = list(valid_results.keys())[0]
            result = valid_results[engine_name]
            return {
                'final_text': result['text'],
                'confidence': result['confidence'] * 0.8,  # Reduce confidence for single engine
                'engine_results': engine_results,
                'consensus_method': 'single_engine',
                'corrections': []
            }
        
        # Multiple engines - build consensus
        consensus_text = self._build_text_consensus(valid_results)
        
        return {
            'final_text': consensus_text,
            'confidence': self._calculate_consensus_confidence(valid_results),
            'engine_results': engine_results,
            'consensus_method': 'multi_engine_consensus',
            'corrections': []
        }
    
    def _build_text_consensus(self, valid_results: Dict) -> str:
        """Build consensus text from multiple engine results."""
        # Sort by confidence
        sorted_results = sorted(
            valid_results.items(),
            key=lambda x: x[1]['confidence'],
            reverse=True
        )
        
        # Get the two highest confidence results
        if len(sorted_results) >= 2:
            primary = sorted_results[0]
            secondary = sorted_results[1]
            
            # If confidence is very close, use both
            if abs(primary[1]['confidence'] - secondary[1]['confidence']) < 0.1:
                return self._merge_texts(primary[1]['text'], secondary[1]['text'])
            else:
                # Use primary with corrections from secondary
                return self._apply_corrections(primary[1]['text'], secondary[1]['text'])
        else:
            return sorted_results[0][1]['text']
    
    def _merge_texts(self, text1: str, text2: str) -> str:
        """Merge two texts intelligently."""
        # Simple approach: use the longer text as base
        if len(text1) > len(text2):
            base_text = text1
            correction_text = text2
        else:
            base_text = text2
            correction_text = text1
        
        # Apply corrections from the other text
        return self._apply_corrections(base_text, correction_text)
    
    def _apply_corrections(self, base_text: str, correction_text: str) -> str:
        """Apply corrections from secondary text to base text."""
        # Simple word-level correction
        base_words = base_text.split()
        correction_words = correction_text.split()
        
        # Find common words and use them for correction
        corrected_words = []
        for i, word in enumerate(base_words):
            if i < len(correction_words):
                # If words are similar, use the longer one (likely more complete)
                similarity = SequenceMatcher(None, word, correction_words[i]).ratio()
                if similarity > 0.7:
                    corrected_words.append(max(word, correction_words[i], key=len))
                else:
                    corrected_words.append(word)
            else:
                corrected_words.append(word)
        
        return ' '.join(corrected_words)
    
    def _calculate_consensus_confidence(self, valid_results: Dict) -> float:
        """Calculate overall confidence from consensus."""
        confidences = [result['confidence'] for result in valid_results.values()]
        
        # Weighted average based on engine weights
        total_weight = 0
        weighted_sum = 0
        
        for engine_name, result in valid_results.items():
            weight = self.engine_weights.get(engine_name, 1.0)
            weighted_sum += result['confidence'] * weight
            total_weight += weight
        
        if total_weight == 0:
            return 0.0
        
        base_confidence = weighted_sum / total_weight
        
        # Boost confidence for multiple agreeing engines
        agreement_boost = min(len(valid_results) / 3, 0.2)
        
        return min(base_confidence + agreement_boost, 1.0)
    
    def _apply_error_correction(self, text: str) -> str:
        """Apply error correction to the text."""
        if not text:
            return text
        
        corrections = []
        
        # Basic spell checking (if enabled)
        if self.enable_spell_check:
            text, spell_corrections = self._apply_spell_check(text)
            corrections.extend(spell_corrections)
        
        # Context validation (if enabled)
        if self.enable_context_validation:
            text, context_corrections = self._apply_context_validation(text)
            corrections.extend(context_corrections)
        
        return text
    
    def _apply_spell_check(self, text: str) -> Tuple[str, List[str]]:
        """Apply basic spell checking."""
        corrections = []
        
        try:
            # Simple spell check using common word patterns
            words = text.split()
            corrected_words = []
            
            for word in words:
                # Clean up common OCR errors
                corrected_word = self._fix_common_ocr_errors(word)
                if corrected_word != word:
                    corrections.append(f"'{word}' -> '{corrected_word}'")
                corrected_words.append(corrected_word)
            
            return ' '.join(corrected_words), corrections
            
        except Exception as e:
            logger.debug(f"Spell check failed: {e}")
            return text, []
    
    def _fix_common_ocr_errors(self, word: str) -> str:
        """Fix common OCR errors in words."""
        # Common OCR substitutions
        ocr_fixes = {
            '0': 'o',  # Zero to letter O
            '1': 'l',  # One to letter L
            '5': 's',  # Five to letter S
            '8': 'b',  # Eight to letter B
            '|': 'l',  # Pipe to letter L
            'l': 'I',  # Lowercase L to uppercase I (context dependent)
        }
        
        # Apply fixes
        corrected = word
        for wrong, right in ocr_fixes.items():
            corrected = corrected.replace(wrong, right)
        
        return corrected
    
    def _apply_context_validation(self, text: str) -> Tuple[str, List[str]]:
        """Apply context-based validation and correction."""
        corrections = []
        
        # Fix common sentence structure issues
        # Remove extra spaces
        text = re.sub(r'\s+', ' ', text)
        
        # Fix common punctuation issues
        text = re.sub(r'\s+([.,!?])', r'\1', text)
        
        # Fix capitalization at sentence start
        sentences = text.split('. ')
        corrected_sentences = []
        for i, sentence in enumerate(sentences):
            if sentence and i == 0:  # First sentence
                if sentence[0].islower():
                    sentence = sentence[0].upper() + sentence[1:]
                    corrections.append(f"Capitalized first letter: '{sentence[:10]}...'")
            corrected_sentences.append(sentence)
        
        text = '. '.join(corrected_sentences)
        
        return text, corrections
    
    def get_engine_status(self) -> Dict:
        """Get status of all OCR engines."""
        status = {}
        for engine_name, engine in self.engines.items():
            try:
                status[engine_name] = engine.get_engine_status()
            except Exception as e:
                status[engine_name] = {'error': str(e)}
        return status
    
    def cleanup(self):
        """Cleanup all OCR engines."""
        for engine_name, engine in self.engines.items():
            try:
                engine.cleanup()
            except Exception as e:
                logger.debug(f"Error cleaning up {engine_name}: {e}")
