"""
Content type detector for OCR processing.
"""

import logging
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, List
from enum import Enum

logger = logging.getLogger(__name__)


class ContentType(Enum):
    """Types of content that can be detected in images."""
    TEXT = "text"
    DRAWING = "drawing"
    MIXED = "mixed"
    UNKNOWN = "unknown"


class ContentDetector:
    """Detects content type in images to determine if OCR should be applied."""
    
    def __init__(self, config: Dict):
        """
        Initialize content detector.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        
        # Detection thresholds
        self.text_ratio_threshold = config.get('text_ratio_threshold', 0.1)
        self.edge_density_threshold = config.get('edge_density_threshold', 0.05)
        self.contour_density_threshold = config.get('contour_density_threshold', 0.02)
        self.color_variance_threshold = config.get('color_variance_threshold', 1000)
        
        # OCR confidence thresholds
        self.min_text_confidence = config.get('min_text_confidence', 0.5)
        self.min_text_length = config.get('min_text_length', 10)
        
        # Content type weights
        self.text_weight = config.get('text_weight', 0.6)
        self.drawing_weight = config.get('drawing_weight', 0.4)
        
    def detect_content_type(self, image_path: Path, ocr_result: Dict = None) -> Dict:
        """
        Detect the type of content in an image.
        
        Args:
            image_path: Path to the image file
            ocr_result: Optional OCR result to consider in detection
            
        Returns:
            Dictionary containing:
            - content_type: ContentType enum
            - confidence: Detection confidence (0-1)
            - text_ratio: Ratio of text-like regions
            - edge_density: Edge density in image
            - contour_density: Contour density
            - color_variance: Color variance
            - should_ocr: Whether OCR should be applied
            - reasoning: Explanation of detection
        """
        try:
            # Load image
            image = cv2.imread(str(image_path))
            if image is None:
                return self._create_result(ContentType.UNKNOWN, 0.0, "Failed to load image")
            
            # Analyze image characteristics
            text_ratio = self._calculate_text_ratio(image)
            edge_density = self._calculate_edge_density(image)
            contour_density = self._calculate_contour_density(image)
            color_variance = self._calculate_color_variance(image)
            
            # Determine content type
            content_type, confidence, reasoning = self._classify_content(
                text_ratio, edge_density, contour_density, color_variance, ocr_result
            )
            
            # Determine if OCR should be applied
            should_ocr = self._should_apply_ocr(content_type, confidence, ocr_result)
            
            return {
                'content_type': content_type,
                'confidence': confidence,
                'text_ratio': text_ratio,
                'edge_density': edge_density,
                'contour_density': contour_density,
                'color_variance': color_variance,
                'should_ocr': should_ocr,
                'reasoning': reasoning
            }
            
        except Exception as e:
            logger.warning(f"Content detection failed for {image_path.name}: {e}")
            return self._create_result(ContentType.UNKNOWN, 0.0, f"Detection error: {e}")
    
    def _calculate_text_ratio(self, image: np.ndarray) -> float:
        """Calculate the ratio of text-like regions in the image."""
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Apply morphological operations to find text-like regions
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            morph = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
            
            # Find contours
            contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Filter contours that look like text (rectangular, small, dense)
            text_contours = []
            total_area = image.shape[0] * image.shape[1]
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < 100:  # Skip very small contours
                    continue
                
                # Calculate aspect ratio
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h if h > 0 else 0
                
                # Text-like characteristics: rectangular, reasonable aspect ratio
                if 0.1 < aspect_ratio < 10 and area / total_area < 0.1:
                    text_contours.append(contour)
            
            # Calculate text ratio
            text_area = sum(cv2.contourArea(c) for c in text_contours)
            return text_area / total_area if total_area > 0 else 0.0
            
        except Exception as e:
            logger.debug(f"Text ratio calculation failed: {e}")
            return 0.0
    
    def _calculate_edge_density(self, image: np.ndarray) -> float:
        """Calculate edge density in the image."""
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Apply Canny edge detection
            edges = cv2.Canny(gray, 50, 150)
            
            # Calculate edge density
            edge_pixels = np.count_nonzero(edges)
            total_pixels = edges.shape[0] * edges.shape[1]
            
            return edge_pixels / total_pixels if total_pixels > 0 else 0.0
            
        except Exception as e:
            logger.debug(f"Edge density calculation failed: {e}")
            return 0.0
    
    def _calculate_contour_density(self, image: np.ndarray) -> float:
        """Calculate contour density in the image."""
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Apply threshold to find contours
            _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Calculate total contour area
            total_area = image.shape[0] * image.shape[1]
            contour_area = sum(cv2.contourArea(c) for c in contours)
            
            return contour_area / total_area if total_area > 0 else 0.0
            
        except Exception as e:
            logger.debug(f"Contour density calculation failed: {e}")
            return 0.0
    
    def _calculate_color_variance(self, image: np.ndarray) -> float:
        """Calculate color variance in the image."""
        try:
            # Convert to LAB color space for better color analysis
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            
            # Calculate variance for each channel
            variances = []
            for i in range(3):
                channel = lab[:, :, i]
                variance = np.var(channel)
                variances.append(variance)
            
            # Return average variance
            return np.mean(variances)
            
        except Exception as e:
            logger.debug(f"Color variance calculation failed: {e}")
            return 0.0
    
    def _classify_content(self, text_ratio: float, edge_density: float, 
                         contour_density: float, color_variance: float,
                         ocr_result: Dict = None) -> Tuple[ContentType, float, str]:
        """Classify content type based on image characteristics."""
        
        # Initialize scores
        text_score = 0.0
        drawing_score = 0.0
        
        # Text indicators
        if text_ratio > self.text_ratio_threshold:
            text_score += 0.3
        if edge_density > self.edge_density_threshold:
            text_score += 0.2
        if contour_density > self.contour_density_threshold:
            text_score += 0.2
        
        # Drawing indicators
        if color_variance > self.color_variance_threshold:
            drawing_score += 0.3
        if edge_density < self.edge_density_threshold * 0.5:
            drawing_score += 0.2
        if text_ratio < self.text_ratio_threshold * 0.5:
            drawing_score += 0.3
        
        # Consider OCR results if available
        if ocr_result:
            ocr_text = ocr_result.get('final_text', '')
            ocr_confidence = ocr_result.get('confidence', 0.0)
            
            # If OCR found meaningful text, boost text score
            if (len(ocr_text) > self.min_text_length and 
                ocr_confidence > self.min_text_confidence):
                text_score += 0.4
                reasoning = f"OCR found {len(ocr_text)} chars with {ocr_confidence:.2f} confidence"
            elif len(ocr_text) > 0:
                # OCR found some text but low confidence - might be noise
                drawing_score += 0.2
                reasoning = f"OCR found low-confidence text ({ocr_confidence:.2f}) - likely noise"
            else:
                reasoning = "OCR found no text"
        else:
            reasoning = "No OCR results available"
        
        # Determine content type
        if text_score > drawing_score and text_score > 0.5:
            content_type = ContentType.TEXT
            confidence = min(text_score, 1.0)
            reasoning += f" - Classified as TEXT (score: {text_score:.2f})"
        elif drawing_score > text_score and drawing_score > 0.5:
            content_type = ContentType.DRAWING
            confidence = min(drawing_score, 1.0)
            reasoning += f" - Classified as DRAWING (score: {drawing_score:.2f})"
        elif text_score > 0.3 and drawing_score > 0.3:
            content_type = ContentType.MIXED
            confidence = (text_score + drawing_score) / 2
            reasoning += f" - Classified as MIXED (text: {text_score:.2f}, drawing: {drawing_score:.2f})"
        else:
            content_type = ContentType.UNKNOWN
            confidence = 0.0
            reasoning += " - Classified as UNKNOWN (insufficient indicators)"
        
        return content_type, confidence, reasoning
    
    def _should_apply_ocr(self, content_type: ContentType, confidence: float, 
                         ocr_result: Dict = None) -> bool:
        """Determine if OCR should be applied based on content type."""
        
        if content_type == ContentType.TEXT:
            return True
        elif content_type == ContentType.DRAWING:
            return False
        elif content_type == ContentType.MIXED:
            # For mixed content, apply OCR but with lower confidence
            return True
        else:  # UNKNOWN
            # For unknown content, apply OCR but be cautious
            return True
    
    def _create_result(self, content_type: ContentType, confidence: float, 
                      reasoning: str) -> Dict:
        """Create a standardized result dictionary."""
        return {
            'content_type': content_type,
            'confidence': confidence,
            'text_ratio': 0.0,
            'edge_density': 0.0,
            'contour_density': 0.0,
            'color_variance': 0.0,
            'should_ocr': content_type != ContentType.DRAWING,
            'reasoning': reasoning
        }
