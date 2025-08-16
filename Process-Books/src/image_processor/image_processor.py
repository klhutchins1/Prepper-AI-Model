"""
Comprehensive image processing system for document images.
Handles extraction, optimization, categorization, and metadata generation.
"""

import logging
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
import json
import hashlib
from PIL import Image, ImageDraw, ImageFont
import io
import base64
from datetime import datetime
from collections import Counter

logger = logging.getLogger(__name__)


@dataclass
class DetectionResult:
    """Result from a single detection method."""
    method: str
    content_type: str
    confidence: float
    features: Dict
    reasoning: str


@dataclass
class QuorumDecision:
    """Final decision from quorum voting."""
    content_type: str
    confidence: float
    method_votes: Dict[str, str]
    vote_counts: Dict[str, int]
    winning_methods: List[str]
    consensus_reasoning: str


@dataclass
class ImageMetadata:
    """Metadata for processed images."""
    filename: str
    original_path: str
    processed_path: str
    image_type: str  # diagram, chart, photo, illustration, etc.
    category: str    # medical, technical, agricultural, etc.
    dimensions: Tuple[int, int]
    file_size_original: int
    file_size_processed: int
    compression_ratio: float
    quality_score: float
    alt_text: str
    description: str
    tags: List[str]
    processing_timestamp: str
    hash: str
    quorum_decision: Optional[QuorumDecision] = None


@dataclass
class ImageAnalysis:
    """Analysis results for an image."""
    content_type: str
    confidence: float
    features: Dict
    text_content: Optional[str]
    color_palette: List[Tuple[int, int, int]]
    dominant_colors: List[Tuple[int, int, int]]
    brightness: float
    contrast: float
    sharpness: float
    complexity_score: float
    quorum_decision: Optional[QuorumDecision] = None


class ImageProcessor:
    """Comprehensive image processing system."""
    
    def __init__(self, config: Dict):
        """
        Initialize image processor.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        
        # Processing settings
        self.extract_images = config.get('extract_images', True)
        self.optimize_images = config.get('optimize_images', True)
        self.categorize_images = config.get('categorize_images', True)
        self.generate_metadata = config.get('generate_metadata', True)
        
        # Optimization settings
        self.max_width = config.get('max_width', 2000)
        self.max_height = config.get('max_height', 2000)
        self.quality = config.get('quality', 85)
        self.format = config.get('format', 'JPEG')
        
        # Categorization settings
        self.confidence_threshold = config.get('confidence_threshold', 0.6)
        
        # Quorum detection settings
        self.use_quorum_detection = config.get('use_quorum_detection', True)
        self.quorum_threshold = config.get('quorum_threshold', 0.6)  # Minimum agreement ratio
        self.method_weights = config.get('method_weights', {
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
        })
        
        # Image type patterns
        self.image_patterns = {
            'text': {
                'keywords': ['text', 'document', 'page', 'letter', 'print'],
                'features': ['text_lines', 'regular_patterns', 'low_color_variance', 'high_contrast']
            },
            'drawing': {
                'keywords': ['drawing', 'sketch', 'hand_drawn', 'artistic', 'organic'],
                'features': ['organic_shapes', 'hand_drawn_lines', 'artistic_style', 'irregular_contours']
            },
            'diagram': {
                'keywords': ['diagram', 'schematic', 'flowchart', 'blueprint', 'layout'],
                'features': ['geometric_shapes', 'lines', 'text_labels', 'low_color_variance']
            },
            'chart': {
                'keywords': ['chart', 'graph', 'plot', 'bar', 'pie', 'line'],
                'features': ['grid_lines', 'axes', 'data_points', 'regular_patterns']
            },
            'photo': {
                'keywords': ['photo', 'photograph', 'image', 'picture'],
                'features': ['natural_colors', 'texture', 'high_detail', 'irregular_shapes']
            },
            'illustration': {
                'keywords': ['illustration', 'artwork', 'design'],
                'features': ['artistic_style', 'creative_elements', 'balanced_composition']
            },
            'medical': {
                'keywords': ['medical', 'anatomy', 'surgery', 'diagnosis', 'treatment'],
                'features': ['anatomical_shapes', 'medical_symbols', 'clinical_appearance']
            },
            'technical': {
                'keywords': ['technical', 'engineering', 'mechanical', 'electrical'],
                'features': ['technical_symbols', 'precision_lines', 'engineering_diagrams']
            }
        }
        
        logger.info("Image processor initialized")
    
    def process_images(self, image_paths: List[Path], output_dir: Path) -> List[ImageMetadata]:
        """
        Process a list of images through the complete pipeline.
        
        Args:
            image_paths: List of image file paths
            output_dir: Output directory for processed images
            
        Returns:
            List of image metadata
        """
        logger.info(f"Processing {len(image_paths)} images")
        
        processed_images = []
        
        for image_path in image_paths:
            try:
                metadata = self.process_single_image(image_path, output_dir)
                if metadata:
                    processed_images.append(metadata)
            except Exception as e:
                logger.warning(f"Failed to process image {image_path.name}: {e}")
        
        logger.info(f"Successfully processed {len(processed_images)} images")
        return processed_images
    
    def process_single_image(self, image_path: Path, output_dir: Path) -> Optional[ImageMetadata]:
        """
        Process a single image through the complete pipeline.
        
        Args:
            image_path: Path to the image file
            output_dir: Output directory for processed image
            
        Returns:
            Image metadata or None if processing failed
        """
        try:
            logger.debug(f"Processing image: {image_path.name}")
            
            # Step 1: Load and analyze image (needed for both optimized and non-optimized paths)
            image = self._load_image(image_path)
            if image is None:
                return None
            
            analysis = self._analyze_image(image)
            
            # Step 2: Categorize image
            category = self._categorize_image(analysis, image_path.name)
            
            # Check if image is already optimized
            if self._is_already_optimized(image_path):
                logger.info(f"Skipping optimization for already optimized image: {image_path.name}")
                # Use the original image as processed image
                processed_path = image_path
                optimization_info = {'skipped': True, 'reason': 'Already optimized'}
            else:
                # Step 3: Optimize image
                optimized_image, optimization_info = self._optimize_image(image)
                
                # Step 4: Save optimized image
                processed_path = self._save_optimized_image(optimized_image, image_path, output_dir, optimization_info)
            
            # Step 5: Generate metadata
            metadata = self._generate_metadata(
                image_path, processed_path, analysis, category, optimization_info
            )
            
            # Step 6: Save metadata
            self._save_metadata(metadata, output_dir)
            
            return metadata
            
        except Exception as e:
            logger.error(f"Error processing image {image_path.name}: {e}")
            return None
    
    def _load_image(self, image_path: Path) -> Optional[np.ndarray]:
        """Load image from file."""
        try:
            image = cv2.imread(str(image_path))
            if image is None:
                logger.warning(f"Failed to load image: {image_path}")
                return None
            return image
        except Exception as e:
            logger.error(f"Error loading image {image_path}: {e}")
            return None
    
    def _is_already_optimized(self, image_path: Path) -> bool:
        """
        Check if an image is already optimized by looking for '_optimized' in the filename.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            True if the image appears to be already optimized, False otherwise
        """
        filename = image_path.name.lower()
        return '_optimized' in filename
    
    def _analyze_image(self, image: np.ndarray) -> ImageAnalysis:
        """Analyze image content and features."""
        try:
            # Convert to RGB for analysis
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Basic image properties
            height, width = image.shape[:2]
            aspect_ratio = width / height
            
            # Color analysis
            color_palette = self._extract_color_palette(rgb_image)
            dominant_colors = self._extract_dominant_colors(rgb_image)
            
            # Brightness and contrast
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            brightness = np.mean(gray)
            contrast = np.std(gray)
            
            # Sharpness
            sharpness = self._calculate_sharpness(gray)
            
            # Complexity score
            complexity = self._calculate_complexity(gray)
            
            # Feature extraction
            features = self._extract_features(image)
            
            # Content type detection using quorum system
            if self.use_quorum_detection:
                content_type, confidence, quorum_decision = self._detect_content_type_quorum(features, aspect_ratio)
            else:
                content_type, confidence = self._detect_content_type(features, aspect_ratio)
                quorum_decision = None
            
            # Text detection (basic)
            text_content = self._extract_text_content(image)
            
            return ImageAnalysis(
                content_type=content_type,
                confidence=confidence,
                features=features,
                text_content=text_content,
                color_palette=color_palette,
                dominant_colors=dominant_colors,
                brightness=brightness,
                contrast=contrast,
                sharpness=sharpness,
                complexity_score=complexity,
                quorum_decision=quorum_decision
            )
            
        except Exception as e:
            logger.error(f"Error analyzing image: {e}")
            return ImageAnalysis(
                content_type="unknown",
                confidence=0.0,
                features={},
                text_content=None,
                color_palette=[],
                dominant_colors=[],
                brightness=0.0,
                contrast=0.0,
                sharpness=0.0,
                complexity_score=0.0
            )
    
    def _extract_color_palette(self, image: np.ndarray) -> List[Tuple[int, int, int]]:
        """Extract color palette from image."""
        try:
            # Reshape image to 2D array of pixels
            pixels = image.reshape(-1, 3)
            
            # Determine optimal number of clusters based on unique colors
            unique_colors = np.unique(pixels, axis=0)
            n_unique = len(unique_colors)
            
            # Use adaptive clustering - don't try to cluster more than unique colors
            n_clusters = min(8, max(2, n_unique))
            
            # Use k-means to find dominant colors
            from sklearn.cluster import KMeans
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            kmeans.fit(pixels)
            
            # Get cluster centers (colors)
            colors = kmeans.cluster_centers_.astype(int)
            
            return [tuple(color) for color in colors]
        except Exception as e:
            logger.debug(f"Error extracting color palette: {e}")
            return []
    
    def _extract_dominant_colors(self, image: np.ndarray) -> List[Tuple[int, int, int]]:
        """Extract dominant colors from image."""
        try:
            # Simple histogram-based approach
            hist_r = cv2.calcHist([image], [0], None, [256], [0, 256])
            hist_g = cv2.calcHist([image], [1], None, [256], [0, 256])
            hist_b = cv2.calcHist([image], [2], None, [256], [0, 256])
            
            # Find peaks in histograms
            peaks_r = self._find_peaks(hist_r.flatten())
            peaks_g = self._find_peaks(hist_g.flatten())
            peaks_b = self._find_peaks(hist_b.flatten())
            
            # Combine peaks to form colors
            colors = []
            for r in peaks_r[:3]:
                for g in peaks_g[:3]:
                    for b in peaks_b[:3]:
                        colors.append((r, g, b))
            
            return colors[:5]  # Return top 5 colors
        except Exception as e:
            logger.debug(f"Error extracting dominant colors: {e}")
            return []
    
    def _find_peaks(self, data: np.ndarray, threshold: float = 0.1) -> List[int]:
        """Find peaks in 1D data."""
        peaks = []
        for i in range(1, len(data) - 1):
            if data[i] > data[i-1] and data[i] > data[i+1] and data[i] > threshold * np.max(data):
                peaks.append(i)
        return peaks
    
    def _calculate_sharpness(self, gray_image: np.ndarray) -> float:
        """Calculate image sharpness using Laplacian variance."""
        try:
            laplacian = cv2.Laplacian(gray_image, cv2.CV_64F)
            return laplacian.var()
        except Exception as e:
            logger.debug(f"Error calculating sharpness: {e}")
            return 0.0
    
    def _calculate_complexity(self, gray_image: np.ndarray) -> float:
        """Calculate image complexity score."""
        try:
            # Use edge density as complexity measure
            edges = cv2.Canny(gray_image, 50, 150)
            edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
            return edge_density
        except Exception as e:
            logger.debug(f"Error calculating complexity: {e}")
            return 0.0
    
    def _extract_features(self, image: np.ndarray) -> Dict:
        """Extract various features from image."""
        features = {}
        
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            height, width = gray.shape
            
            # Edge detection
            edges = cv2.Canny(gray, 50, 150)
            features['edge_density'] = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
            
            # Contour analysis
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            features['contour_count'] = len(contours)
            
            # Text-specific features
            # Count small contours (likely text characters)
            small_contours = 0
            medium_contours = 0
            large_contours = 0
            total_area = height * width
            
            for contour in contours:
                area = cv2.contourArea(contour)
                area_ratio = area / total_area
                
                if area_ratio < 0.001:  # Very small (text characters)
                    small_contours += 1
                elif area_ratio < 0.01:  # Medium (words/lines)
                    medium_contours += 1
                else:  # Large (images/drawings)
                    large_contours += 1
            
            features['small_contours'] = small_contours
            features['medium_contours'] = medium_contours
            features['large_contours'] = large_contours
            features['text_ratio'] = small_contours / max(len(contours), 1)  # Ratio of small contours
            
            # Line detection
            lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=100)
            features['line_count'] = len(lines) if lines is not None else 0
            
            # Horizontal line detection (text lines)
            horizontal_lines = 0
            if lines is not None:
                for line in lines:
                    rho, theta = line[0]
                    if abs(theta) < 0.1 or abs(theta - np.pi) < 0.1:  # Nearly horizontal
                        horizontal_lines += 1
            features['horizontal_lines'] = horizontal_lines
            
            # Color variance
            color_variance = np.var(image, axis=(0, 1))
            features['color_variance'] = np.mean(color_variance)
            
            # Texture analysis
            features['texture_score'] = self._calculate_texture_score(gray)
            
            # Geometric shapes
            features['geometric_shapes'] = self._detect_geometric_shapes(contours)
            
            # Store dimensions
            features['width'] = width
            features['height'] = height
            
        except Exception as e:
            logger.debug(f"Error extracting features: {e}")
        
        return features
    
    def _calculate_texture_score(self, gray_image: np.ndarray) -> float:
        """Calculate texture score using GLCM-like approach."""
        try:
            # Simple texture measure using local variance
            kernel = np.ones((3, 3)) / 9
            mean_img = cv2.filter2D(gray_image.astype(float), -1, kernel)
            variance = np.var(gray_image - mean_img)
            return variance
        except Exception as e:
            logger.debug(f"Error calculating texture score: {e}")
            return 0.0
    
    def _detect_geometric_shapes(self, contours: List) -> Dict:
        """Detect geometric shapes in contours."""
        shapes = {'rectangles': 0, 'circles': 0, 'triangles': 0}
        
        try:
            for contour in contours:
                if len(contour) < 3:
                    continue
                
                # Approximate contour
                epsilon = 0.02 * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True)
                
                # Classify shape
                if len(approx) == 3:
                    shapes['triangles'] += 1
                elif len(approx) == 4:
                    shapes['rectangles'] += 1
                elif len(approx) > 8:
                    # Check if it's approximately circular
                    area = cv2.contourArea(contour)
                    perimeter = cv2.arcLength(contour, True)
                    if perimeter > 0:
                        circularity = 4 * np.pi * area / (perimeter * perimeter)
                        if circularity > 0.8:
                            shapes['circles'] += 1
        except Exception as e:
            logger.debug(f"Error detecting geometric shapes: {e}")
        
        return shapes
    
    def _detect_content_type(self, features: Dict, aspect_ratio: float) -> Tuple[str, float]:
        """Detect content type based on features."""
        try:
            scores = {}
            
            # Get feature values
            line_count = features.get('line_count', 0)
            edge_density = features.get('edge_density', 0)
            contour_count = features.get('contour_count', 0)
            texture_score = features.get('texture_score', 0)
            color_variance = features.get('color_variance', 0)
            geometric_shapes = features.get('geometric_shapes', {})
            
            # Text detection (high priority - check first)
            # Text has many small, regular contours, moderate edge density, and low color variance
            text_ratio = features.get('text_ratio', 0)
            small_contours = features.get('small_contours', 0)
            horizontal_lines = features.get('horizontal_lines', 0)
            
            if (small_contours > 30 and  # Many small text contours
                text_ratio > 0.8 and  # Very high ratio of small contours
                edge_density > 0.02 and edge_density < 0.1 and  # Moderate edge density
                horizontal_lines > 10 and  # Many horizontal text lines
                color_variance < 2000):  # Lower color variance (more monochrome)
                scores['text'] = 0.9
            
            # Drawing detection (hand-drawn, artistic, organic shapes)
            # Drawings have organic contours, moderate edge density, but higher texture
            # AND should NOT have high text characteristics
            if (contour_count > 20 and contour_count < 2000 and  # Moderate to high organic contours
                edge_density > 0.03 and edge_density < 0.15 and  # Moderate edge density
                color_variance > 2000 and  # Higher color variance (artistic)
                text_ratio > 0.5 and text_ratio < 0.99):  # Some text-like features but not pure text
                scores['drawing'] = 0.8
            
            # Diagram detection (technical, structured, precise lines)
            if (geometric_shapes.get('rectangles', 0) > 2 or  # Multiple rectangles
                (line_count > 8 and edge_density < 0.05 and contour_count < 30)):  # Many straight lines, low edge density
                scores['diagram'] = 0.8
            
            # Chart detection (data visualization, grids, axes)
            if (line_count > 15 and  # Many lines
                edge_density > 0.08 and  # High edge density
                geometric_shapes.get('rectangles', 0) > 0 and  # Some rectangles
                contour_count < 40):  # Fewer contours (structured)
                scores['chart'] = 0.8
            
            # Photo detection (natural, high texture, high color variance)
            if (texture_score > 800 and
                color_variance > 400 and
                contour_count < 50 and  # Fewer contours (more natural)
                edge_density < 0.05):  # Lower edge density (smooth)
                scores['photo'] = 0.6
            
            # Illustration detection (artistic, moderate complexity)
            if (contour_count > 20 and contour_count < 60 and
                edge_density > 0.04 and edge_density < 0.08 and
                texture_score > 200 and texture_score < 600 and
                color_variance > 150):
                scores['illustration'] = 0.5
            
            if not scores:
                return 'unknown', 0.0
            
            # Return best match
            best_type = max(scores, key=scores.get)
            confidence = scores[best_type]
            
            return best_type, confidence
            
        except Exception as e:
            logger.debug(f"Error detecting content type: {e}")
            return 'unknown', 0.0
    
    def _detect_content_type_quorum(self, features: Dict, aspect_ratio: float) -> Tuple[str, float, QuorumDecision]:
        """
        Detect content type using multiple methods and quorum voting.
        
        Args:
            features: Extracted image features
            aspect_ratio: Image aspect ratio
            
        Returns:
            Tuple of (content_type, confidence, quorum_decision)
        """
        try:
            # Run all detection methods
            detection_results = []
            
            # Method 1: Feature-based detection (original method)
            result1 = self._detect_by_features(features, aspect_ratio)
            detection_results.append(result1)
            
            # Method 2: Texture analysis
            result2 = self._detect_by_texture(features)
            detection_results.append(result2)
            
            # Method 3: Shape analysis
            result3 = self._detect_by_shapes(features)
            detection_results.append(result3)
            
            # Method 4: Color analysis
            result4 = self._detect_by_colors(features)
            detection_results.append(result4)
            
            # Method 5: Edge analysis
            result5 = self._detect_by_edges(features)
            detection_results.append(result5)
            
            # Method 6: Pattern recognition
            result6 = self._detect_by_patterns(features)
            detection_results.append(result6)
            
            # Method 7: Frequency analysis
            result7 = self._detect_by_frequency(features)
            detection_results.append(result7)
            
            # Method 8: Histogram analysis
            result8 = self._detect_by_histogram(features)
            detection_results.append(result8)
            
            # Method 9: Contour analysis
            result9 = self._detect_by_contours(features)
            detection_results.append(result9)
            
            # Method 10: Symmetry analysis
            result10 = self._detect_by_symmetry(features)
            detection_results.append(result10)
            
            # Method 11: Gradient analysis
            result11 = self._detect_by_gradients(features)
            detection_results.append(result11)
            
            # Method 12: Entropy analysis
            result12 = self._detect_by_entropy(features)
            detection_results.append(result12)
            
            # Calculate quorum decision
            quorum_decision = self._calculate_quorum_decision(detection_results)
            
            return quorum_decision.content_type, quorum_decision.confidence, quorum_decision
            
        except Exception as e:
            logger.error(f"Error in quorum detection: {e}")
            return 'unknown', 0.0, None
    
    def _detect_by_features(self, features: Dict, aspect_ratio: float) -> DetectionResult:
        """Original feature-based detection method."""
        try:
            scores = {}
            
            # Get feature values
            line_count = features.get('line_count', 0)
            edge_density = features.get('edge_density', 0)
            contour_count = features.get('contour_count', 0)
            texture_score = features.get('texture_score', 0)
            color_variance = features.get('color_variance', 0)
            geometric_shapes = features.get('geometric_shapes', {})
            
            # Text detection
            text_ratio = features.get('text_ratio', 0)
            small_contours = features.get('small_contours', 0)
            horizontal_lines = features.get('horizontal_lines', 0)
            
            if (small_contours > 30 and text_ratio > 0.8 and 
                edge_density > 0.02 and edge_density < 0.1 and 
                horizontal_lines > 10 and color_variance < 2000):
                scores['text'] = 0.9
            
            # Drawing detection (more specific criteria)
            if (contour_count > 20 and contour_count < 2000 and 
                edge_density > 0.03 and edge_density < 0.15 and 
                color_variance > 3000 and  # Higher color variance threshold
                text_ratio > 0.5 and text_ratio < 0.95):  # Lower upper bound
                scores['drawing'] = 0.8
            
            # Diagram detection
            if (geometric_shapes.get('rectangles', 0) > 2 or 
                (line_count > 8 and edge_density < 0.05 and contour_count < 30)):
                scores['diagram'] = 0.8
            
            # Chart detection
            if (line_count > 15 and edge_density > 0.08 and 
                geometric_shapes.get('rectangles', 0) > 0 and contour_count < 40):
                scores['chart'] = 0.8
            
            # Photo detection
            if (texture_score > 800 and color_variance > 400 and 
                contour_count < 50 and edge_density < 0.05):
                scores['photo'] = 0.6
            
            # Illustration detection
            if (contour_count > 20 and contour_count < 60 and
                edge_density > 0.04 and edge_density < 0.08 and
                texture_score > 200 and texture_score < 600 and color_variance > 150):
                scores['illustration'] = 0.5
            
            if not scores:
                return DetectionResult(
                    method='feature_based',
                    content_type='unknown',
                    confidence=0.0,
                    features=features,
                    reasoning='No clear pattern detected'
                )
            
            best_type = max(scores, key=scores.get)
            confidence = scores[best_type]
            
            reasoning = f"Detected {best_type} based on feature analysis: "
            reasoning += f"contours={contour_count}, edges={edge_density:.3f}, "
            reasoning += f"text_ratio={text_ratio:.3f}, color_var={color_variance:.1f}"
            
            return DetectionResult(
                method='feature_based',
                content_type=best_type,
                confidence=confidence,
                features=features,
                reasoning=reasoning
            )
            
        except Exception as e:
            logger.error(f"Error in feature-based detection: {e}")
            return DetectionResult(
                method='feature_based',
                content_type='unknown',
                confidence=0.0,
                features=features,
                reasoning=f'Error: {str(e)}'
            )
    
    def _detect_by_texture(self, features: Dict) -> DetectionResult:
        """Detect content type based on texture analysis."""
        try:
            texture_score = features.get('texture_score', 0)
            edge_density = features.get('edge_density', 0)
            color_variance = features.get('color_variance', 0)
            
            # High texture, high color variance = photo/illustration
            if texture_score > 600 and color_variance > 300:
                return DetectionResult(
                    method='texture_analysis',
                    content_type='photo',
                    confidence=0.7,
                    features=features,
                    reasoning=f'High texture ({texture_score:.1f}) and color variance ({color_variance:.1f}) suggest photo'
                )
            
            # Low texture, low edge density = smooth content
            elif texture_score < 200 and edge_density < 0.03:
                return DetectionResult(
                    method='texture_analysis',
                    content_type='illustration',
                    confidence=0.6,
                    features=features,
                    reasoning=f'Low texture ({texture_score:.1f}) and edge density ({edge_density:.3f}) suggest smooth content'
                )
            
            # Medium texture, moderate edges = drawing
            elif 200 < texture_score < 600 and 0.03 < edge_density < 0.1:
                return DetectionResult(
                    method='texture_analysis',
                    content_type='drawing',
                    confidence=0.65,
                    features=features,
                    reasoning=f'Medium texture ({texture_score:.1f}) and edge density ({edge_density:.3f}) suggest drawing'
                )
            
            # Low texture, high edge density = text/diagram
            elif texture_score < 300 and edge_density > 0.05:
                return DetectionResult(
                    method='texture_analysis',
                    content_type='text',
                    confidence=0.6,
                    features=features,
                    reasoning=f'Low texture ({texture_score:.1f}) but high edge density ({edge_density:.3f}) suggest text'
                )
            
            else:
                return DetectionResult(
                    method='texture_analysis',
                    content_type='unknown',
                    confidence=0.3,
                    features=features,
                    reasoning=f'Texture analysis inconclusive: texture={texture_score:.1f}, edges={edge_density:.3f}'
                )
                
        except Exception as e:
            logger.error(f"Error in texture detection: {e}")
            return DetectionResult(
                method='texture_analysis',
                content_type='unknown',
                confidence=0.0,
                features=features,
                reasoning=f'Error: {str(e)}'
            )
    
    def _detect_by_shapes(self, features: Dict) -> DetectionResult:
        """Detect content type based on geometric shape analysis."""
        try:
            geometric_shapes = features.get('geometric_shapes', {})
            rectangles = geometric_shapes.get('rectangles', 0)
            circles = geometric_shapes.get('circles', 0)
            triangles = geometric_shapes.get('triangles', 0)
            contour_count = features.get('contour_count', 0)
            
            # Many rectangles = diagram/chart
            if rectangles > 3:
                return DetectionResult(
                    method='shape_analysis',
                    content_type='diagram',
                    confidence=0.8,
                    features=features,
                    reasoning=f'Many rectangles ({rectangles}) suggest diagram'
                )
            
            # Mix of shapes = technical diagram
            elif rectangles > 0 and (circles > 0 or triangles > 0):
                return DetectionResult(
                    method='shape_analysis',
                    content_type='diagram',
                    confidence=0.7,
                    features=features,
                    reasoning=f'Mixed shapes: {rectangles} rectangles, {circles} circles, {triangles} triangles'
                )
            
            # Many small contours = text
            elif contour_count > 1000:
                return DetectionResult(
                    method='shape_analysis',
                    content_type='text',
                    confidence=0.7,
                    features=features,
                    reasoning=f'Many small contours ({contour_count}) suggest text'
                )
            
            # Few contours, some circles = illustration
            elif contour_count < 100 and circles > 0:
                return DetectionResult(
                    method='shape_analysis',
                    content_type='illustration',
                    confidence=0.6,
                    features=features,
                    reasoning=f'Few contours ({contour_count}) with circles ({circles}) suggest illustration'
                )
            
            # Organic shapes = drawing
            elif contour_count > 20 and contour_count < 500:
                return DetectionResult(
                    method='shape_analysis',
                    content_type='drawing',
                    confidence=0.6,
                    features=features,
                    reasoning=f'Moderate organic contours ({contour_count}) suggest drawing'
                )
            
            else:
                return DetectionResult(
                    method='shape_analysis',
                    content_type='unknown',
                    confidence=0.3,
                    features=features,
                    reasoning=f'Shape analysis inconclusive: contours={contour_count}, shapes={geometric_shapes}'
                )
                
        except Exception as e:
            logger.error(f"Error in shape detection: {e}")
            return DetectionResult(
                method='shape_analysis',
                content_type='unknown',
                confidence=0.0,
                features=features,
                reasoning=f'Error: {str(e)}'
            )
    
    def _detect_by_colors(self, features: Dict) -> DetectionResult:
        """Detect content type based on color analysis."""
        try:
            color_variance = features.get('color_variance', 0)
            brightness = features.get('brightness', 0)
            contrast = features.get('contrast', 0)
            
            # Very low color variance = monochrome text/diagram
            if color_variance < 500:
                return DetectionResult(
                    method='color_analysis',
                    content_type='text',
                    confidence=0.8,
                    features=features,
                    reasoning=f'Very low color variance ({color_variance:.1f}) suggests monochrome text'
                )
            
            # Extremely high color variance = photo
            elif color_variance > 15000:
                return DetectionResult(
                    method='color_analysis',
                    content_type='photo',
                    confidence=0.7,
                    features=features,
                    reasoning=f'Extremely high color variance ({color_variance:.1f}) suggests photo'
                )
            
            # High color variance = drawing/illustration
            elif color_variance > 3000:
                return DetectionResult(
                    method='color_analysis',
                    content_type='drawing',
                    confidence=0.6,
                    features=features,
                    reasoning=f'High color variance ({color_variance:.1f}) suggests artistic drawing'
                )
            
            # Medium color variance = drawing/illustration
            elif 500 < color_variance < 3000:
                return DetectionResult(
                    method='color_analysis',
                    content_type='drawing',
                    confidence=0.6,
                    features=features,
                    reasoning=f'Medium color variance ({color_variance:.1f}) suggests artistic content'
                )
            
            # High contrast, low brightness = technical diagram
            elif contrast > 50 and brightness < 150:
                return DetectionResult(
                    method='color_analysis',
                    content_type='diagram',
                    confidence=0.6,
                    features=features,
                    reasoning=f'High contrast ({contrast:.1f}) and low brightness ({brightness:.1f}) suggest technical diagram'
                )
            
            else:
                return DetectionResult(
                    method='color_analysis',
                    content_type='unknown',
                    confidence=0.3,
                    features=features,
                    reasoning=f'Color analysis inconclusive: variance={color_variance:.1f}, brightness={brightness:.1f}, contrast={contrast:.1f}'
                )
                
        except Exception as e:
            logger.error(f"Error in color detection: {e}")
            return DetectionResult(
                method='color_analysis',
                content_type='unknown',
                confidence=0.0,
                features=features,
                reasoning=f'Error: {str(e)}'
            )
    
    def _detect_by_edges(self, features: Dict) -> DetectionResult:
        """Detect content type based on edge analysis."""
        try:
            edge_density = features.get('edge_density', 0)
            line_count = features.get('line_count', 0)
            horizontal_lines = features.get('horizontal_lines', 0)
            
            # Many horizontal lines = text
            if horizontal_lines > 20:
                return DetectionResult(
                    method='edge_analysis',
                    content_type='text',
                    confidence=0.8,
                    features=features,
                    reasoning=f'Many horizontal lines ({horizontal_lines}) suggest text'
                )
            
            # High edge density, many lines = chart
            elif edge_density > 0.08 and line_count > 20:
                return DetectionResult(
                    method='edge_analysis',
                    content_type='chart',
                    confidence=0.7,
                    features=features,
                    reasoning=f'High edge density ({edge_density:.3f}) and many lines ({line_count}) suggest chart'
                )
            
            # Moderate edge density = drawing
            elif 0.03 < edge_density < 0.08:
                return DetectionResult(
                    method='edge_analysis',
                    content_type='drawing',
                    confidence=0.6,
                    features=features,
                    reasoning=f'Moderate edge density ({edge_density:.3f}) suggests drawing'
                )
            
            # Low edge density = smooth content
            elif edge_density < 0.02:
                return DetectionResult(
                    method='edge_analysis',
                    content_type='illustration',
                    confidence=0.6,
                    features=features,
                    reasoning=f'Low edge density ({edge_density:.3f}) suggests smooth content'
                )
            
            else:
                return DetectionResult(
                    method='edge_analysis',
                    content_type='unknown',
                    confidence=0.3,
                    features=features,
                    reasoning=f'Edge analysis inconclusive: density={edge_density:.3f}, lines={line_count}, horizontal={horizontal_lines}'
                )
                
        except Exception as e:
            logger.error(f"Error in edge detection: {e}")
            return DetectionResult(
                method='edge_analysis',
                content_type='unknown',
                confidence=0.0,
                features=features,
                reasoning=f'Error: {str(e)}'
            )
    
    def _detect_by_patterns(self, features: Dict) -> DetectionResult:
        """Detect content type based on pattern recognition."""
        try:
            text_ratio = features.get('text_ratio', 0)
            small_contours = features.get('small_contours', 0)
            medium_contours = features.get('medium_contours', 0)
            large_contours = features.get('large_contours', 0)
            contour_count = features.get('contour_count', 0)
            
            # Very high text ratio = text
            if text_ratio > 0.9:
                return DetectionResult(
                    method='pattern_recognition',
                    content_type='text',
                    confidence=0.9,
                    features=features,
                    reasoning=f'Very high text ratio ({text_ratio:.3f}) indicates text'
                )
            
            # Many small contours = text
            elif small_contours > 1000:
                return DetectionResult(
                    method='pattern_recognition',
                    content_type='text',
                    confidence=0.8,
                    features=features,
                    reasoning=f'Many small contours ({small_contours}) indicate text'
                )
            
            # Mix of small and medium = drawing with text
            elif small_contours > 100 and medium_contours > 10:
                return DetectionResult(
                    method='pattern_recognition',
                    content_type='drawing',
                    confidence=0.7,
                    features=features,
                    reasoning=f'Mix of small ({small_contours}) and medium ({medium_contours}) contours suggest drawing'
                )
            
            # Mostly large contours = illustration/photo
            elif large_contours > small_contours and large_contours > medium_contours:
                return DetectionResult(
                    method='pattern_recognition',
                    content_type='illustration',
                    confidence=0.6,
                    features=features,
                    reasoning=f'Mostly large contours ({large_contours}) suggest illustration'
                )
            
            # Balanced distribution = diagram
            elif 0.2 < text_ratio < 0.6:
                return DetectionResult(
                    method='pattern_recognition',
                    content_type='diagram',
                    confidence=0.6,
                    features=features,
                    reasoning=f'Balanced contour distribution (text_ratio={text_ratio:.3f}) suggests diagram'
                )
            
            else:
                return DetectionResult(
                    method='pattern_recognition',
                    content_type='unknown',
                    confidence=0.3,
                    features=features,
                    reasoning=f'Pattern analysis inconclusive: text_ratio={text_ratio:.3f}, contours={small_contours}/{medium_contours}/{large_contours}'
                )
                
        except Exception as e:
            logger.error(f"Error in pattern detection: {e}")
            return DetectionResult(
                method='pattern_recognition',
                content_type='unknown',
                confidence=0.0,
                features=features,
                reasoning=f'Error: {str(e)}'
            )
    
    def _detect_by_frequency(self, features: Dict) -> DetectionResult:
        """
        Detect content type based on frequency domain analysis.
        
        Args:
            features: Extracted image features
            
        Returns:
            DetectionResult with frequency-based classification
        """
        try:
            # Get frequency-related features
            texture_score = features.get('texture_score', 0)
            edge_density = features.get('edge_density', 0)
            complexity_score = features.get('complexity_score', 0)
            
            # Text typically has high frequency components (fine details)
            if texture_score > 500 and edge_density > 0.05:
                return DetectionResult(
                    method='frequency_analysis',
                    content_type='text',
                    confidence=0.8,
                    features=features,
                    reasoning=f'High frequency components (texture={texture_score:.1f}, edges={edge_density:.3f}) suggest text'
                )
            
            # Photos have medium frequency components
            elif 200 < texture_score < 800 and 0.02 < edge_density < 0.08:
                return DetectionResult(
                    method='frequency_analysis',
                    content_type='photo',
                    confidence=0.7,
                    features=features,
                    reasoning=f'Medium frequency components (texture={texture_score:.1f}, edges={edge_density:.3f}) suggest photo'
                )
            
            # Drawings have lower frequency components
            elif texture_score < 300 and edge_density < 0.05:
                return DetectionResult(
                    method='frequency_analysis',
                    content_type='drawing',
                    confidence=0.6,
                    features=features,
                    reasoning=f'Low frequency components (texture={texture_score:.1f}, edges={edge_density:.3f}) suggest drawing'
                )
            
            # Diagrams have structured frequency patterns
            elif complexity_score > 0.6 and edge_density > 0.03:
                return DetectionResult(
                    method='frequency_analysis',
                    content_type='diagram',
                    confidence=0.7,
                    features=features,
                    reasoning=f'Structured frequency pattern (complexity={complexity_score:.2f}, edges={edge_density:.3f}) suggests diagram'
                )
            
            else:
                return DetectionResult(
                    method='frequency_analysis',
                    content_type='unknown',
                    confidence=0.3,
                    features=features,
                    reasoning=f'Frequency analysis inconclusive: texture={texture_score:.1f}, edges={edge_density:.3f}'
                )
                
        except Exception as e:
            logger.error(f"Error in frequency detection: {e}")
            return DetectionResult(
                method='frequency_analysis',
                content_type='unknown',
                confidence=0.0,
                features=features,
                reasoning=f'Error: {str(e)}'
            )
    
    def _detect_by_histogram(self, features: Dict) -> DetectionResult:
        """
        Detect content type based on histogram analysis.
        
        Args:
            features: Extracted image features
            
        Returns:
            DetectionResult with histogram-based classification
        """
        try:
            # Get histogram-related features
            color_variance = features.get('color_variance', 0)
            brightness = features.get('brightness', 0)
            contrast = features.get('contrast', 0)
            
            # Text typically has high contrast and low color variance
            if contrast > 0.3 and color_variance < 2000:
                return DetectionResult(
                    method='histogram_analysis',
                    content_type='text',
                    confidence=0.8,
                    features=features,
                    reasoning=f'High contrast ({contrast:.2f}) and low color variance ({color_variance:.1f}) suggest text'
                )
            
            # Photos have high color variance and medium contrast
            elif color_variance > 8000 and 0.1 < contrast < 0.4:
                return DetectionResult(
                    method='histogram_analysis',
                    content_type='photo',
                    confidence=0.7,
                    features=features,
                    reasoning=f'High color variance ({color_variance:.1f}) and medium contrast ({contrast:.2f}) suggest photo'
                )
            
            # Drawings have medium color variance and variable contrast
            elif 2000 < color_variance < 8000:
                return DetectionResult(
                    method='histogram_analysis',
                    content_type='drawing',
                    confidence=0.6,
                    features=features,
                    reasoning=f'Medium color variance ({color_variance:.1f}) suggests drawing'
                )
            
            # Charts/diagrams have structured histograms
            elif contrast > 0.4 and color_variance < 5000:
                return DetectionResult(
                    method='histogram_analysis',
                    content_type='diagram',
                    confidence=0.7,
                    features=features,
                    reasoning=f'High contrast ({contrast:.2f}) and structured color variance ({color_variance:.1f}) suggest diagram'
                )
            
            else:
                return DetectionResult(
                    method='histogram_analysis',
                    content_type='unknown',
                    confidence=0.3,
                    features=features,
                    reasoning=f'Histogram analysis inconclusive: contrast={contrast:.2f}, color_variance={color_variance:.1f}'
                )
                
        except Exception as e:
            logger.error(f"Error in histogram detection: {e}")
            return DetectionResult(
                method='histogram_analysis',
                content_type='unknown',
                confidence=0.0,
                features=features,
                reasoning=f'Error: {str(e)}'
            )
    
    def _detect_by_contours(self, features: Dict) -> DetectionResult:
        """
        Detect content type based on detailed contour analysis.
        
        Args:
            features: Extracted image features
            
        Returns:
            DetectionResult with contour-based classification
        """
        try:
            # Get contour-related features
            contour_count = features.get('contour_count', 0)
            small_contours = features.get('small_contours', 0)
            medium_contours = features.get('medium_contours', 0)
            large_contours = features.get('large_contours', 0)
            text_ratio = features.get('text_ratio', 0)
            
            # Text has many small, uniform contours
            if small_contours > 50 and text_ratio > 0.7 and contour_count < 200:
                return DetectionResult(
                    method='contour_analysis',
                    content_type='text',
                    confidence=0.9,
                    features=features,
                    reasoning=f'Many small contours ({small_contours}) with high text ratio ({text_ratio:.2f}) suggest text'
                )
            
            # Drawings have varied contour sizes
            elif 20 < contour_count < 100 and 0.3 < text_ratio < 0.8:
                return DetectionResult(
                    method='contour_analysis',
                    content_type='drawing',
                    confidence=0.7,
                    features=features,
                    reasoning=f'Varied contour distribution ({small_contours}/{medium_contours}/{large_contours}) suggests drawing'
                )
            
            # Diagrams have structured contours
            elif contour_count < 50 and large_contours > 0:
                return DetectionResult(
                    method='contour_analysis',
                    content_type='diagram',
                    confidence=0.8,
                    features=features,
                    reasoning=f'Structured contours ({contour_count} total, {large_contours} large) suggest diagram'
                )
            
            # Photos have many small, random contours
            elif contour_count > 200 and small_contours > contour_count * 0.8:
                return DetectionResult(
                    method='contour_analysis',
                    content_type='photo',
                    confidence=0.6,
                    features=features,
                    reasoning=f'Many small, random contours ({contour_count}) suggest photo'
                )
            
            else:
                return DetectionResult(
                    method='contour_analysis',
                    content_type='unknown',
                    confidence=0.3,
                    features=features,
                    reasoning=f'Contour analysis inconclusive: contours={contour_count}, text_ratio={text_ratio:.2f}'
                )
                
        except Exception as e:
            logger.error(f"Error in contour detection: {e}")
            return DetectionResult(
                method='contour_analysis',
                content_type='unknown',
                confidence=0.0,
                features=features,
                reasoning=f'Error: {str(e)}'
            )
    
    def _detect_by_symmetry(self, features: Dict) -> DetectionResult:
        """
        Detect content type based on symmetry analysis.
        
        Args:
            features: Extracted image features
            
        Returns:
            DetectionResult with symmetry-based classification
        """
        try:
            # Get symmetry-related features
            geometric_shapes = features.get('geometric_shapes', {})
            rectangles = geometric_shapes.get('rectangles', 0)
            circles = geometric_shapes.get('circles', 0)
            triangles = geometric_shapes.get('triangles', 0)
            line_count = features.get('line_count', 0)
            
            # Diagrams often have symmetric geometric shapes
            if rectangles > 2 or circles > 1 or (rectangles > 0 and circles > 0):
                return DetectionResult(
                    method='symmetry_analysis',
                    content_type='diagram',
                    confidence=0.8,
                    features=features,
                    reasoning=f'Symmetric geometric shapes (rect={rectangles}, circles={circles}) suggest diagram'
                )
            
            # Charts have structured lines and shapes
            elif line_count > 10 and (rectangles > 0 or circles > 0):
                return DetectionResult(
                    method='symmetry_analysis',
                    content_type='chart',
                    confidence=0.7,
                    features=features,
                    reasoning=f'Structured lines ({line_count}) with shapes suggest chart'
                )
            
            # Text has low symmetry (random character placement)
            elif rectangles < 2 and circles < 1 and line_count < 5:
                return DetectionResult(
                    method='symmetry_analysis',
                    content_type='text',
                    confidence=0.6,
                    features=features,
                    reasoning=f'Low symmetry (few geometric shapes) suggests text'
                )
            
            # Drawings may have some symmetry but not structured
            elif 1 <= rectangles <= 3 and line_count < 8:
                return DetectionResult(
                    method='symmetry_analysis',
                    content_type='drawing',
                    confidence=0.5,
                    features=features,
                    reasoning=f'Moderate symmetry with limited structure suggests drawing'
                )
            
            else:
                return DetectionResult(
                    method='symmetry_analysis',
                    content_type='unknown',
                    confidence=0.3,
                    features=features,
                    reasoning=f'Symmetry analysis inconclusive: shapes={rectangles}/{circles}/{triangles}, lines={line_count}'
                )
                
        except Exception as e:
            logger.error(f"Error in symmetry detection: {e}")
            return DetectionResult(
                method='symmetry_analysis',
                content_type='unknown',
                confidence=0.0,
                features=features,
                reasoning=f'Error: {str(e)}'
            )
    
    def _detect_by_gradients(self, features: Dict) -> DetectionResult:
        """
        Detect content type based on gradient analysis.
        
        Args:
            features: Extracted image features
            
        Returns:
            DetectionResult with gradient-based classification
        """
        try:
            # Get gradient-related features
            edge_density = features.get('edge_density', 0)
            sharpness = features.get('sharpness', 0)
            complexity_score = features.get('complexity_score', 0)
            
            # Text has sharp, directional gradients
            if sharpness > 0.6 and edge_density > 0.05 and edge_density < 0.12:
                return DetectionResult(
                    method='gradient_analysis',
                    content_type='text',
                    confidence=0.8,
                    features=features,
                    reasoning=f'Sharp, directional gradients (sharpness={sharpness:.2f}, edges={edge_density:.3f}) suggest text'
                )
            
            # Photos have varied gradient directions
            elif 0.02 < edge_density < 0.08 and complexity_score > 0.5:
                return DetectionResult(
                    method='gradient_analysis',
                    content_type='photo',
                    confidence=0.7,
                    features=features,
                    reasoning=f'Varied gradient directions (edges={edge_density:.3f}, complexity={complexity_score:.2f}) suggest photo'
                )
            
            # Drawings have smooth gradients
            elif edge_density < 0.05 and sharpness < 0.5:
                return DetectionResult(
                    method='gradient_analysis',
                    content_type='drawing',
                    confidence=0.6,
                    features=features,
                    reasoning=f'Smooth gradients (edges={edge_density:.3f}, sharpness={sharpness:.2f}) suggest drawing'
                )
            
            # Diagrams have structured gradients
            elif edge_density > 0.03 and complexity_score < 0.4:
                return DetectionResult(
                    method='gradient_analysis',
                    content_type='diagram',
                    confidence=0.7,
                    features=features,
                    reasoning=f'Structured gradients (edges={edge_density:.3f}, complexity={complexity_score:.2f}) suggest diagram'
                )
            
            else:
                return DetectionResult(
                    method='gradient_analysis',
                    content_type='unknown',
                    confidence=0.3,
                    features=features,
                    reasoning=f'Gradient analysis inconclusive: edges={edge_density:.3f}, sharpness={sharpness:.2f}'
                )
                
        except Exception as e:
            logger.error(f"Error in gradient detection: {e}")
            return DetectionResult(
                method='gradient_analysis',
                content_type='unknown',
                confidence=0.0,
                features=features,
                reasoning=f'Error: {str(e)}'
            )
    
    def _detect_by_entropy(self, features: Dict) -> DetectionResult:
        """
        Detect content type based on entropy (information content) analysis.
        
        Args:
            features: Extracted image features
            
        Returns:
            DetectionResult with entropy-based classification
        """
        try:
            # Get entropy-related features
            color_variance = features.get('color_variance', 0)
            texture_score = features.get('texture_score', 0)
            complexity_score = features.get('complexity_score', 0)
            
            # Text has high information content (structured randomness)
            if texture_score > 400 and color_variance < 3000 and complexity_score > 0.4:
                return DetectionResult(
                    method='entropy_analysis',
                    content_type='text',
                    confidence=0.8,
                    features=features,
                    reasoning=f'High information content (texture={texture_score:.1f}, complexity={complexity_score:.2f}) suggests text'
                )
            
            # Photos have very high entropy (random patterns)
            elif color_variance > 10000 and texture_score > 600:
                return DetectionResult(
                    method='entropy_analysis',
                    content_type='photo',
                    confidence=0.7,
                    features=features,
                    reasoning=f'Very high entropy (color_variance={color_variance:.1f}, texture={texture_score:.1f}) suggests photo'
                )
            
            # Drawings have medium entropy
            elif 2000 < color_variance < 8000 and 200 < texture_score < 500:
                return DetectionResult(
                    method='entropy_analysis',
                    content_type='drawing',
                    confidence=0.6,
                    features=features,
                    reasoning=f'Medium entropy (color_variance={color_variance:.1f}, texture={texture_score:.1f}) suggests drawing'
                )
            
            # Diagrams have low entropy (structured information)
            elif color_variance < 2000 and complexity_score < 0.5:
                return DetectionResult(
                    method='entropy_analysis',
                    content_type='diagram',
                    confidence=0.7,
                    features=features,
                    reasoning=f'Low entropy, structured information (color_variance={color_variance:.1f}, complexity={complexity_score:.2f}) suggests diagram'
                )
            
            else:
                return DetectionResult(
                    method='entropy_analysis',
                    content_type='unknown',
                    confidence=0.3,
                    features=features,
                    reasoning=f'Entropy analysis inconclusive: color_variance={color_variance:.1f}, texture={texture_score:.1f}'
                )
                
        except Exception as e:
            logger.error(f"Error in entropy detection: {e}")
            return DetectionResult(
                method='entropy_analysis',
                content_type='unknown',
                confidence=0.0,
                features=features,
                reasoning=f'Error: {str(e)}'
            )
    
    def _calculate_quorum_decision(self, detection_results: List[DetectionResult]) -> QuorumDecision:
        """
        Calculate final decision based on quorum voting.
        
        Args:
            detection_results: List of detection results from different methods
            
        Returns:
            QuorumDecision with final result
        """
        try:
            # Count votes for each content type
            vote_counts = Counter()
            method_votes = {}
            weighted_scores = {}
            
            for result in detection_results:
                if result.content_type != 'unknown':
                    # Count simple votes
                    vote_counts[result.content_type] += 1
                    
                    # Store method votes
                    method_votes[result.method] = result.content_type
                    
                    # Calculate weighted scores
                    weight = self.method_weights.get(result.method, 1.0)
                    if result.content_type not in weighted_scores:
                        weighted_scores[result.content_type] = 0
                    weighted_scores[result.content_type] += result.confidence * weight
            
            if not vote_counts:
                return QuorumDecision(
                    content_type='unknown',
                    confidence=0.0,
                    method_votes=method_votes,
                    vote_counts=dict(vote_counts),
                    winning_methods=[],
                    consensus_reasoning='No methods detected any content type'
                )
            
            # Find the most voted content type
            most_voted = vote_counts.most_common(1)[0]
            content_type, vote_count = most_voted
            
            # Calculate confidence based on agreement ratio
            total_methods = len(detection_results)
            agreement_ratio = vote_count / total_methods
            
            # Check if we have quorum
            if agreement_ratio >= self.quorum_threshold:
                confidence = min(0.95, agreement_ratio + 0.1)  # Boost confidence for quorum
                consensus_reasoning = f"Quorum reached: {vote_count}/{total_methods} methods agree on {content_type}"
            else:
                # No quorum, use weighted scoring
                if weighted_scores:
                    best_type = max(weighted_scores, key=weighted_scores.get)
                    confidence = min(0.8, weighted_scores[best_type] / len(detection_results))
                    content_type = best_type
                    consensus_reasoning = f"No quorum. Weighted decision: {content_type} (score: {weighted_scores[best_type]:.2f})"
                else:
                    confidence = 0.3
                    consensus_reasoning = f"No quorum and no weighted consensus. Best vote: {content_type} ({vote_count} votes)"
            
            # Find winning methods
            winning_methods = [
                result.method for result in detection_results 
                if result.content_type == content_type
            ]
            
            return QuorumDecision(
                content_type=content_type,
                confidence=confidence,
                method_votes=method_votes,
                vote_counts=dict(vote_counts),
                winning_methods=winning_methods,
                consensus_reasoning=consensus_reasoning
            )
            
        except Exception as e:
            logger.error(f"Error calculating quorum decision: {e}")
            return QuorumDecision(
                content_type='unknown',
                confidence=0.0,
                method_votes={},
                vote_counts={},
                winning_methods=[],
                consensus_reasoning=f'Error in quorum calculation: {str(e)}'
            )
    
    def _extract_text_content(self, image: np.ndarray) -> Optional[str]:
        """Extract text content from image (basic OCR)."""
        try:
            # This is a placeholder - in a full implementation, you'd use OCR here
            # For now, we'll just return None
            return None
        except Exception as e:
            logger.debug(f"Error extracting text content: {e}")
            return None
    
    def _categorize_image(self, analysis: ImageAnalysis, filename: str) -> str:
        """Categorize image based on analysis and filename."""
        try:
            filename_lower = filename.lower()
            
            # Check filename for category indicators
            for category, patterns in self.image_patterns.items():
                for keyword in patterns['keywords']:
                    if keyword in filename_lower:
                        return category
            
            # Use content type as fallback
            if analysis.confidence > self.confidence_threshold:
                return analysis.content_type
            
            return 'general'
            
        except Exception as e:
            logger.debug(f"Error categorizing image: {e}")
            return 'general'
    
    def _optimize_image(self, image: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """Optimize image for storage and quality."""
        try:
            original_size = image.nbytes
            original_height, original_width = image.shape[:2]
            
            # Determine optimal quality based on image characteristics
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            edge_density = np.sum(cv2.Canny(gray, 50, 150) > 0) / (gray.shape[0] * gray.shape[1])
            
            # Adjust quality based on content type
            if edge_density > 0.1:  # High detail (drawings, diagrams)
                optimal_quality = min(self.quality, 75)  # Lower quality for better compression
            elif edge_density > 0.05:  # Medium detail
                optimal_quality = min(self.quality, 80)
            else:  # Low detail
                optimal_quality = min(self.quality, 70)
            
            # Resize if too large or if image is very large (>5MB)
            height, width = image.shape[:2]
            should_resize = False
            
            if width > self.max_width or height > self.max_height:
                scale = min(self.max_width / width, self.max_height / height)
                new_width = int(width * scale)
                new_height = int(height * scale)
                image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
                should_resize = True
            elif original_size > 5 * 1024 * 1024:  # >5MB
                # Resize large images even if within max dimensions
                scale = 0.8  # Reduce by 20%
                new_width = int(width * scale)
                new_height = int(height * scale)
                image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
                should_resize = True
            
            # Apply basic enhancement
            # Convert to LAB color space for better enhancement
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            
            # Apply CLAHE to L channel for better contrast
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            
            # Merge channels and convert back to BGR
            lab = cv2.merge([l, a, b])
            enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            
            # Store optimization parameters for saving
            optimization_info = {
                'original_size': original_size,
                'original_dimensions': (original_width, original_height),
                'enhanced': True,
                'resized': should_resize,
                'optimal_quality': optimal_quality,
                'edge_density': edge_density
            }
            
            return enhanced, optimization_info
            
        except Exception as e:
            logger.error(f"Error optimizing image: {e}")
            return image, {'original_size': image.nbytes, 'enhanced': False, 'resized': False}
    
    def _save_optimized_image(self, image: np.ndarray, original_path: Path, output_dir: Path, optimization_info: Dict = None) -> Path:
        """Save optimized image to output directory."""
        try:
            # Create output filename
            stem = original_path.stem
            extension = '.jpg' if self.format == 'JPEG' else '.png'
            output_filename = f"{stem}_optimized{extension}"
            output_path = output_dir / output_filename
            
            # Use optimal quality if available, otherwise use default
            quality = optimization_info.get('optimal_quality', self.quality) if optimization_info else self.quality
            
            # Save image
            if self.format == 'JPEG':
                cv2.imwrite(str(output_path), image, [cv2.IMWRITE_JPEG_QUALITY, quality])
                logger.debug(f"Saved optimized image: {output_path} (quality: {quality})")
            else:
                cv2.imwrite(str(output_path), image)
                logger.debug(f"Saved optimized image: {output_path}")
            
            return output_path
            
        except Exception as e:
            logger.error(f"Error saving optimized image: {e}")
            return original_path
    
    def _generate_metadata(self, original_path: Path, processed_path: Path, 
                          analysis: ImageAnalysis, category: str, 
                          optimization_info: Dict) -> ImageMetadata:
        """Generate comprehensive metadata for the image."""
        try:
            # Calculate file sizes
            original_size = original_path.stat().st_size
            processed_size = processed_path.stat().st_size
            compression_ratio = 1 - (processed_size / original_size) if original_size > 0 else 0
            
            # Generate hash
            image_hash = self._calculate_image_hash(original_path)
            
            # Generate alt text
            alt_text = self._generate_alt_text(analysis, category)
            
            # Generate description
            description = self._generate_description(analysis, category)
            
            # Generate tags
            tags = self._generate_tags(analysis, category)
            
            # Calculate quality score
            quality_score = self._calculate_quality_score(analysis)
            
            return ImageMetadata(
                filename=original_path.name,
                original_path=str(original_path),
                processed_path=str(processed_path),
                image_type=analysis.content_type,
                category=category,
                dimensions=(analysis.features.get('width', 0), analysis.features.get('height', 0)),
                file_size_original=original_size,
                file_size_processed=processed_size,
                compression_ratio=compression_ratio,
                quality_score=quality_score,
                alt_text=alt_text,
                description=description,
                tags=tags,
                processing_timestamp=datetime.now().isoformat(),
                hash=image_hash,
                quorum_decision=analysis.quorum_decision
            )
            
        except Exception as e:
            logger.error(f"Error generating metadata: {e}")
            return None
    
    def _calculate_image_hash(self, image_path: Path) -> str:
        """Calculate hash of image file."""
        try:
            with open(image_path, 'rb') as f:
                return hashlib.md5(f.read()).hexdigest()
        except Exception as e:
            logger.debug(f"Error calculating image hash: {e}")
            return ""
    
    def _generate_alt_text(self, analysis: ImageAnalysis, category: str) -> str:
        """Generate alt text for accessibility."""
        try:
            alt_text = f"{category.title()} image"
            
            if analysis.content_type != 'unknown':
                alt_text = f"{analysis.content_type.title()} {alt_text}"
            
            if analysis.text_content:
                alt_text += f" containing text: {analysis.text_content[:100]}"
            
            return alt_text
            
        except Exception as e:
            logger.debug(f"Error generating alt text: {e}")
            return "Image"
    
    def _generate_description(self, analysis: ImageAnalysis, category: str) -> str:
        """Generate detailed description of the image."""
        try:
            description = f"A {category} {analysis.content_type} with "
            
            if analysis.brightness > 150:
                description += "bright, "
            elif analysis.brightness < 100:
                description += "dark, "
            else:
                description += "moderate brightness, "
            
            if analysis.contrast > 50:
                description += "high contrast, "
            else:
                description += "low contrast, "
            
            if analysis.sharpness > 100:
                description += "sharp details, "
            else:
                description += "soft details, "
            
            description += f"and {len(analysis.dominant_colors)} dominant colors."
            
            return description
            
        except Exception as e:
            logger.debug(f"Error generating description: {e}")
            return f"{category.title()} image"
    
    def _generate_tags(self, analysis: ImageAnalysis, category: str) -> List[str]:
        """Generate tags for the image."""
        try:
            tags = [category, analysis.content_type]
            
            # Add quality tags
            if analysis.brightness > 150:
                tags.append('bright')
            elif analysis.brightness < 100:
                tags.append('dark')
            
            if analysis.contrast > 50:
                tags.append('high-contrast')
            else:
                tags.append('low-contrast')
            
            if analysis.sharpness > 100:
                tags.append('sharp')
            else:
                tags.append('soft')
            
            # Add color tags
            if len(analysis.dominant_colors) > 5:
                tags.append('colorful')
            elif len(analysis.dominant_colors) <= 2:
                tags.append('monochrome')
            
            return tags
            
        except Exception as e:
            logger.debug(f"Error generating tags: {e}")
            return [category]
    
    def _calculate_quality_score(self, analysis: ImageAnalysis) -> float:
        """Calculate overall quality score for the image."""
        try:
            # Normalize scores
            brightness_score = min(analysis.brightness / 255.0, 1.0)
            contrast_score = min(analysis.contrast / 100.0, 1.0)
            sharpness_score = min(analysis.sharpness / 200.0, 1.0)
            
            # Weighted average
            quality_score = (
                brightness_score * 0.3 +
                contrast_score * 0.3 +
                sharpness_score * 0.4
            )
            
            return quality_score
            
        except Exception as e:
            logger.debug(f"Error calculating quality score: {e}")
            return 0.5
    
    def _save_metadata(self, metadata: ImageMetadata, output_dir: Path):
        """Save metadata to JSON file."""
        try:
            metadata_path = output_dir / f"{metadata.filename}_metadata.json"
            
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(asdict(metadata), f, indent=2, ensure_ascii=False)
            
            logger.debug(f"Saved metadata: {metadata_path}")
            
        except Exception as e:
            logger.error(f"Error saving metadata: {e}")
    
    def get_processing_summary(self, processed_images: List[ImageMetadata]) -> Dict:
        """Generate processing summary."""
        if not processed_images:
            return {}
        
        total_original_size = sum(img.file_size_original for img in processed_images)
        total_processed_size = sum(img.file_size_processed for img in processed_images)
        total_savings = total_original_size - total_processed_size
        
        categories = {}
        for img in processed_images:
            categories[img.category] = categories.get(img.category, 0) + 1
        
        return {
            'total_images': len(processed_images),
            'total_original_size': total_original_size,
            'total_processed_size': total_processed_size,
            'total_savings': total_savings,
            'compression_ratio': total_savings / total_original_size if total_original_size > 0 else 0,
            'categories': categories,
            'average_quality_score': np.mean([img.quality_score for img in processed_images])
        }
