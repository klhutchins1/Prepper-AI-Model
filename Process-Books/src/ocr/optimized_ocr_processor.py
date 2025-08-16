#!/usr/bin/env python3
"""
Optimized OCR processor with GPU prioritization and multi-engine consensus.
Combines the best features from ocr_processor.py and multi_ocr_processor.py.
"""

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from difflib import SequenceMatcher
import re
import warnings
import os
import threading
import queue

# Suppress PyTorch warnings
warnings.filterwarnings("ignore", message=".*pin_memory.*")
warnings.filterwarnings("ignore", message=".*CUDA.*")

logger = logging.getLogger(__name__)


class OptimizedOCRProcessor:
    """Optimized OCR processor with GPU prioritization and multi-engine consensus."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize optimized OCR processor.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        
        # OCR settings
        self.timeout = self.config.get('ocr_timeout', 30)
        self.max_retries = self.config.get('ocr_max_retries', 3)
        self.languages = self.config.get('ocr_languages', ['en'])
        
        # Consensus settings
        self.min_confidence = self.config.get('min_confidence', 0.3)
        self.consensus_threshold = self.config.get('consensus_threshold', 0.7)
        self.min_agreement = self.config.get('min_agreement', 2)
        
        # Error correction settings
        self.enable_spell_check = self.config.get('enable_spell_check', True)
        self.enable_context_validation = self.config.get('enable_context_validation', True)
        
        # Engine weights (GPU engines get higher priority)
        self.engine_weights = {
            'paddleocr_gpu': 1.3,  # Highest weight for GPU PaddleOCR
            'easyocr_gpu': 1.2,    # High weight for GPU EasyOCR
            'paddleocr_cpu': 1.1,  # Good weight for CPU PaddleOCR
            'easyocr_cpu': 1.0,    # Standard weight for CPU EasyOCR
            'tesseract': 0.9       # Lower weight for Tesseract
        }
        
        # Initialize OCR engines with GPU prioritization
        self.engines = {}
        
        # Check GPU availability first
        gpu_available = self._check_gpu_availability()
        
        # Setup GPU optimization if enabled and GPU is available
        if self.config.get('gpu_priority', True) and gpu_available:
            self._setup_gpu_optimization()
        
        self._initialize_engines()
        
        # Content detection
        self.content_detector = None
        if self.config.get('use_content_detection', False):
            self._initialize_content_detector()
        
        logger.info(f"Optimized OCR processor initialized with {len(self.engines)} engines")
    
    def _check_gpu_availability(self) -> bool:
        """Check if GPU is available for OCR processing."""
        try:
            import torch
            if torch.cuda.is_available():
                gpu_count = torch.cuda.device_count()
                gpu_name = torch.cuda.get_device_name(0) if gpu_count > 0 else "Unknown"
                logger.info(f"[GPU_CHECK] {gpu_count} GPU(s) available: {gpu_name}")
                return True
            else:
                logger.info("[GPU_CHECK] No CUDA GPU available")
                return False
        except Exception as e:
            logger.warning(f"[GPU_CHECK] GPU detection failed: {e}")
            return False
    
    def _setup_gpu_optimization(self):
        """Setup GPU optimization settings."""
        try:
            import os
            import torch
            
            # Get GPU optimization config
            gpu_config = self.config.get('gpu_optimization', {})
            
            # Set CUDA environment variables for optimization
            os.environ['CUDA_LAUNCH_BLOCKING'] = '0'  # Non-blocking CUDA operations
            os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
            
            # EasyOCR specific GPU settings
            os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # Use first GPU
            os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
            
            # Memory fraction
            memory_fraction = gpu_config.get('memory_fraction', 0.8)
            os.environ['TF_GPU_MEMORY_FRACTION'] = str(memory_fraction)
            
            # PyTorch GPU settings
            if torch.cuda.is_available():
                # Set PyTorch to use GPU
                torch.cuda.set_device(0)
                torch.backends.cudnn.benchmark = True
                torch.backends.cudnn.deterministic = False
                
                # Memory management
                torch.cuda.empty_cache()
                
                logger.info(f"[GPU_OPTIMIZATION] PyTorch GPU initialized: {torch.cuda.get_device_name(0)}")
            
            # Mixed precision
            if gpu_config.get('mixed_precision', True):
                os.environ['TF_ENABLE_MIXED_PRECISION'] = '1'
                if hasattr(torch, 'set_float32_matmul_precision'):
                    torch.set_float32_matmul_precision('high')
            
            # Tensor cores
            if gpu_config.get('tensor_cores', True):
                os.environ['TF_ENABLE_TENSOR_CORES'] = '1'
            
            # CUDA graphs
            if gpu_config.get('cuda_graphs', True):
                os.environ['CUDA_GRAPH_CAPTURE_MODE'] = '1'
            
            # Optimization level
            optimization_level = gpu_config.get('optimization_level', 'O2')
            os.environ['TF_OPTIMIZATION_LEVEL'] = optimization_level
            
            logger.info(f"[GPU_OPTIMIZATION] Applied GPU optimizations: memory_fraction={memory_fraction}, mixed_precision=True, tensor_cores=True")
            
        except Exception as e:
            logger.warning(f"Failed to setup GPU optimization: {e}")
    
    def _initialize_engines(self):
        """Initialize OCR engines with GPU prioritization."""
        # Try GPU engines first
        self._initialize_gpu_engines()
        
        # Fall back to CPU engines if needed
        if not self.engines:
            self._initialize_cpu_engines()
        
        if not self.engines:
            raise ValueError("No OCR engines could be initialized")
        
        logger.info(f"Initialized engines: {list(self.engines.keys())}")
    
    def _initialize_gpu_engines(self):
        """Initialize GPU-enabled OCR engines."""
        # Check GPU availability
        if not self._check_gpu_availability():
            logger.info("Skipping GPU engines - no GPU available")
            return
        
        # Try PaddleOCR with GPU
        try:
            from paddleocr import PaddleOCR
            self.engines['paddleocr_gpu'] = PaddleOCR(
                use_angle_cls=True,
                lang='en',
                use_gpu=True,
                show_log=False
            )
            logger.info("[SUCCESS] PaddleOCR GPU engine initialized")
        except Exception as e:
            logger.debug(f"PaddleOCR GPU not available: {e}")
        
        # Try EasyOCR with GPU - with proper GPU detection
        try:
            import easyocr
            import torch
            import os
            
            # Force GPU environment variables
            os.environ['CUDA_VISIBLE_DEVICES'] = '0'
            os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
            
            # Ensure PyTorch is using GPU
            if torch.cuda.is_available():
                torch.cuda.set_device(0)
                torch.cuda.empty_cache()
                
                # Force GPU usage for EasyOCR
                self.engines['easyocr_gpu'] = easyocr.Reader(
                    self.languages,
                    gpu=True,
                    model_storage_directory=None,
                    download_enabled=True,
                    recog_network='standard',
                    verbose=False
                )
                
                # Verify GPU is being used
                if hasattr(self.engines['easyocr_gpu'], 'detector') and hasattr(self.engines['easyocr_gpu'].detector, 'device'):
                    device = self.engines['easyocr_gpu'].detector.device
                    logger.info(f"[SUCCESS] EasyOCR GPU engine initialized on {device}")
                else:
                    logger.info(f"[SUCCESS] EasyOCR GPU engine initialized on GPU")
            else:
                logger.debug("CUDA not available for EasyOCR GPU")
        except Exception as e:
            logger.debug(f"EasyOCR GPU not available: {e}")
    
    def _initialize_cpu_engines(self):
        """Initialize CPU-only OCR engines."""
        # Try PaddleOCR with CPU
        try:
            from paddleocr import PaddleOCR
            self.engines['paddleocr_cpu'] = PaddleOCR(
                use_angle_cls=True,
                lang='en',
                use_gpu=False,
                show_log=False
            )
            logger.info("[SUCCESS] PaddleOCR CPU engine initialized")
        except Exception as e:
            logger.debug(f"PaddleOCR CPU not available: {e}")
        
        # Try EasyOCR with CPU
        try:
            import easyocr
            self.engines['easyocr_cpu'] = easyocr.Reader(
                self.languages,
                gpu=False,
                model_storage_directory=None,
                download_enabled=True,
                recog_network='standard'
            )
            logger.info("[SUCCESS] EasyOCR CPU engine initialized")
        except Exception as e:
            logger.debug(f"EasyOCR CPU not available: {e}")
        
        # Try Tesseract (CPU only)
        try:
            import pytesseract
            pytesseract.pytesseract.tesseract_cmd = self.config.get('tesseract_path', 'tesseract')
            self.engines['tesseract'] = pytesseract
            logger.info("[SUCCESS] Tesseract engine initialized")
        except Exception as e:
            logger.debug(f"Tesseract not available: {e}")
    
    def _initialize_content_detector(self):
        """Initialize content detector for image classification."""
        try:
            from .content_detector import ContentDetector
            content_config = self.config.get('content_detection', {})
            self.content_detector = ContentDetector(content_config)
            logger.info("Content detector initialized")
        except Exception as e:
            logger.debug(f"Content detector not available: {e}")
    
    def extract_text(self, image_path: Path) -> Dict:
        """
        Extract text using multiple OCR engines with GPU prioritization.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Dictionary containing:
            - final_text: Best consensus text
            - confidence: Overall confidence score
            - engine_results: Individual engine results
            - consensus_method: Method used for consensus
            - corrections: Applied corrections
            - image_reference: Reference to source image
            - processing_time: Total processing time
            - engines_used: List of engines used
        """
        start_time = time.time()
        
        # Check if image exists
        if not image_path.exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        # Content detection (skip OCR for drawings)
        content_detection = None
        if self.content_detector:
            content_detection = self.content_detector.detect_content_type(image_path)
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
                text = self._extract_with_engine(engine, engine_name, image_path)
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
        
        # Build consensus from results
        consensus_result = self._build_consensus(engine_results)
        
        # Apply error correction
        if consensus_result['final_text']:
            corrected_text = self._apply_error_correction(consensus_result['final_text'])
            consensus_result['final_text'] = corrected_text
        
        # Add metadata
        consensus_result['image_reference'] = str(image_path)
        consensus_result['processing_time'] = time.time() - start_time
        consensus_result['engines_used'] = list(self.engines.keys())
        consensus_result['content_detection'] = content_detection
        
        return consensus_result
    
    def _extract_with_engine(self, engine, engine_name: str, image_path: Path) -> str:
        """Extract text using a specific engine with timeout handling."""
        if engine_name.startswith('paddleocr'):
            return self._extract_paddleocr_text(engine, image_path)
        elif engine_name.startswith('easyocr'):
            return self._extract_easyocr_text(engine, image_path)
        elif engine_name == 'tesseract':
            return self._extract_tesseract_text(engine, image_path)
        else:
            raise ValueError(f"Unknown engine type: {engine_name}")
    
    def _extract_paddleocr_text(self, engine, image_path: Path) -> str:
        """Extract text using PaddleOCR."""
        try:
            result = engine.ocr(str(image_path), cls=True)
            if result and result[0]:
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
    
    def _extract_easyocr_text(self, engine, image_path: Path) -> str:
        """Extract text using EasyOCR with timeout."""
        try:
            result_queue = queue.Queue()
            
            def extract_text():
                try:
                    results = engine.readtext(str(image_path))
                    text_parts = [result[1] for result in results]
                    result_queue.put('\n'.join(text_parts))
                except Exception as e:
                    result_queue.put(f"ERROR: {e}")
            
            # Start extraction in a separate thread
            thread = threading.Thread(target=extract_text)
            thread.daemon = True
            thread.start()
            
            # Wait for result with timeout
            try:
                result = result_queue.get(timeout=self.timeout)
                if result.startswith("ERROR: "):
                    raise Exception(result[7:])
                return result
            except queue.Empty:
                logger.warning(f"EasyOCR extraction timeout after {self.timeout}s")
                return ""
                
        except Exception as e:
            logger.warning(f"EasyOCR extraction failed: {e}")
            return ""
    
    def _extract_tesseract_text(self, engine, image_path: Path) -> str:
        """Extract text using Tesseract."""
        try:
            config = '--oem 3 --psm 6'
            text = engine.image_to_string(
                str(image_path),
                config=config,
                timeout=self.timeout
            )
            return text.strip()
        except Exception as e:
            logger.warning(f"Tesseract extraction failed: {e}")
            return ""
    
    def _calculate_engine_confidence(self, text: str) -> float:
        """Calculate confidence score for engine result."""
        if not text:
            return 0.0
        
        # Base confidence
        confidence = 0.5
        
        # Length factor
        length_factor = min(len(text) / 100, 1.0)
        confidence += length_factor * 0.2
        
        # Word count factor
        word_count = len(text.split())
        word_factor = min(word_count / 20, 1.0)
        confidence += word_factor * 0.1
        
        # Character quality factor
        alphanumeric = sum(1 for c in text if c.isalnum())
        if len(text) > 0:
            char_quality = alphanumeric / len(text)
            confidence += char_quality * 0.2
        
        return min(confidence, 1.0)
    
    def _build_consensus(self, engine_results: Dict) -> Dict:
        """Build consensus from multiple engine results."""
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
                'confidence': result['confidence'] * 0.8,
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
        # Sort by weighted confidence
        sorted_results = sorted(
            valid_results.items(),
            key=lambda x: x[1]['confidence'] * self.engine_weights.get(x[0], 1.0),
            reverse=True
        )
        
        # Get the two highest weighted confidence results
        if len(sorted_results) >= 2:
            primary = sorted_results[0]
            secondary = sorted_results[1]
            
            # If confidence is very close, use both
            primary_score = primary[1]['confidence'] * self.engine_weights.get(primary[0], 1.0)
            secondary_score = secondary[1]['confidence'] * self.engine_weights.get(secondary[0], 1.0)
            
            if abs(primary_score - secondary_score) < 0.1:
                return self._merge_texts(primary[1]['text'], secondary[1]['text'])
            else:
                # Use primary with corrections from secondary
                return self._apply_corrections(primary[1]['text'], secondary[1]['text'])
        else:
            return sorted_results[0][1]['text']
    
    def _merge_texts(self, text1: str, text2: str) -> str:
        """Merge two texts intelligently."""
        # Use the longer text as base
        if len(text1) > len(text2):
            base_text = text1
            correction_text = text2
        else:
            base_text = text2
            correction_text = text1
        
        return self._apply_corrections(base_text, correction_text)
    
    def _apply_corrections(self, base_text: str, correction_text: str) -> str:
        """Apply corrections from secondary text to base text."""
        base_words = base_text.split()
        correction_words = correction_text.split()
        
        corrected_words = []
        for i, word in enumerate(base_words):
            if i < len(correction_words):
                # If words are similar, use the longer one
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
        
        # Basic spell checking
        if self.enable_spell_check:
            text = self._fix_common_ocr_errors(text)
        
        # Context validation
        if self.enable_context_validation:
            text = self._apply_context_validation(text)
        
        return text
    
    def _fix_common_ocr_errors(self, text: str) -> str:
        """Fix common OCR errors in text."""
        # Common OCR substitutions
        ocr_fixes = {
            '0': 'o',  # Zero to letter O
            '1': 'l',  # One to letter L
            '5': 's',  # Five to letter S
            '8': 'b',  # Eight to letter B
            '|': 'l',  # Pipe to letter L
        }
        
        # Apply fixes to words
        words = text.split()
        corrected_words = []
        
        for word in words:
            corrected_word = word
            for wrong, right in ocr_fixes.items():
                corrected_word = corrected_word.replace(wrong, right)
            corrected_words.append(corrected_word)
        
        return ' '.join(corrected_words)
    
    def _apply_context_validation(self, text: str) -> str:
        """Apply context-based validation and correction."""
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
            corrected_sentences.append(sentence)
        
        return '. '.join(corrected_sentences)
    
    def get_engine_status(self) -> Dict:
        """Get status of all OCR engines."""
        status = {}
        for engine_name in self.engines.keys():
            status[engine_name] = {
                'available': True,
                'type': 'gpu' if 'gpu' in engine_name else 'cpu'
            }
        return status
    
    def get_available_engines(self) -> List[str]:
        """Get list of available OCR engines."""
        return list(self.engines.keys())
    
    def cleanup(self):
        """Cleanup all OCR engines."""
        for engine_name, engine in self.engines.items():
            try:
                if hasattr(engine, 'cleanup'):
                    engine.cleanup()
            except Exception as e:
                logger.debug(f"Error cleaning up {engine_name}: {e}")
