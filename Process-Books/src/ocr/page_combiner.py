#!/usr/bin/env python3
"""
Page image combiner for better OCR results.
Combines fragmented page images back into complete pages.
"""

import cv2
import numpy as np
from pathlib import Path
import logging
from typing import List, Dict, Tuple, Optional
import re
from PIL import Image
import json

logger = logging.getLogger(__name__)

class PageCombiner:
    """Combines fragmented page images into complete pages."""
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.max_page_width = self.config.get('max_page_width', 2000)
        self.max_page_height = self.config.get('max_page_height', 3000)
        self.min_fragment_height = self.config.get('min_fragment_height', 50)
        self.vertical_margin = self.config.get('vertical_margin', 0)  # No margins for seamless text flow
        self.suppress_warnings = self.config.get('suppress_warnings', False)
    
    def combine_page_fragments(self, image_dir: Path) -> Dict[str, Path]:
        """
        Combine page fragments into complete pages (only when needed).
        
        Args:
            image_dir: Directory containing page image fragments
            
        Returns:
            Dictionary mapping page numbers to combined image paths
        """
        logger.info(f"Analyzing page fragments in: {image_dir}")
        
        # Get all image files
        image_files = list(image_dir.glob("*.png"))
        if not image_files:
            if not self.suppress_warnings:
                logger.warning(f"No image files found in {image_dir}")
            return {}
        
        # Group images by page number
        page_groups = self._group_images_by_page(image_files)
        logger.info(f"Found {len(page_groups)} page groups")
        
        # Only combine pages that have multiple fragments and contain text
        combined_pages = {}
        pages_needing_combination = 0
        pages_checked = 0
        
        for page_num, image_files in page_groups.items():
            pages_checked += 1
            
            # Check if this page should be combined
            if self._should_combine_page(image_files):
                pages_needing_combination += 1
                logger.info(f"Page {page_num} has {len(image_files)} text-containing fragments - combining for better OCR")
                
                try:
                    combined_path = self._combine_page_group(image_dir, page_num, image_files)
                    if combined_path:
                        combined_pages[page_num] = combined_path
                        logger.info(f"Combined page {page_num}: {len(image_files)} fragments -> {combined_path.name}")
                except Exception as e:
                    logger.error(f"Failed to combine page {page_num}: {e}")
            else:
                pass  # Skip pages that don't need combination
        
        if pages_needing_combination == 0:
            logger.info(f"No pages need combination")
        else:
            logger.info(f"Combined {len(combined_pages)} pages that needed combination")
        
        return combined_pages
    
    def _group_images_by_page(self, image_files: List[Path]) -> Dict[str, List[Path]]:
        """
        Group image files by page number based on filename patterns.
        
        Args:
            image_files: List of image file paths
            
        Returns:
            Dictionary mapping page numbers to lists of image files
        """
        page_groups = {}
        
        for image_file in image_files:
            # Extract page number from filename
            # Pattern: page_XX_img_Y_hash.png
            match = re.search(r'page_(\d+)_img_', image_file.name)
            if match:
                page_num = match.group(1)
                if page_num not in page_groups:
                    page_groups[page_num] = []
                page_groups[page_num].append(image_file)
        
        # Sort image files within each page group by image number
        for page_num in page_groups:
            page_groups[page_num].sort(key=lambda x: self._extract_image_number(x.name))
        
        return page_groups
    
    def _extract_image_number(self, filename: str) -> int:
        """Extract image number from filename for sorting."""
        match = re.search(r'page_\d+_img_(\d+)_', filename)
        return int(match.group(1)) if match else 0
    
    def _combine_page_group(self, image_dir: Path, page_num: str, image_files: List[Path]) -> Optional[Path]:
        """
        Combine a group of image fragments into a single page.
        
        Args:
            image_dir: Directory containing images
            page_num: Page number
            image_files: List of image files for this page
            
        Returns:
            Path to combined image file
        """
        if not image_files:
            return None
        
        try:
            # Load all images
            images = []
            for img_path in image_files:
                img = self._load_image(img_path)
                if img is not None:
                    images.append(img)
            
            if not images:
                if not self.suppress_warnings:
                    logger.warning(f"No valid images found for page {page_num}")
                return None
            
            # Combine images vertically
            combined_image = self._combine_images_vertically(images)
            
            if combined_image is None:
                if not self.suppress_warnings:
                    logger.warning(f"Failed to combine images for page {page_num}")
                return None
            
            # Save combined image
            output_path = image_dir / f"page_{page_num}_combined.png"
            success = cv2.imwrite(str(output_path), combined_image)
            
            if success:
                logger.debug(f"Saved combined page {page_num}: {output_path}")
                return output_path
            else:
                logger.error(f"Failed to save combined page {page_num}")
                return None
                
        except Exception as e:
            logger.error(f"Error combining page {page_num}: {e}")
            return None
    
    def _load_image(self, image_path: Path) -> Optional[np.ndarray]:
        """Load image with error handling."""
        try:
            # Try PIL first for better format support
            try:
                pil_image = Image.open(str(image_path))
                if pil_image.mode != 'RGB':
                    pil_image = pil_image.convert('RGB')
                image = np.array(pil_image)
                # Convert RGB to BGR for OpenCV
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            except Exception:
                # Fallback to OpenCV
                image = cv2.imread(str(image_path))
            
            if image is None:
                if not self.suppress_warnings:
                    logger.warning(f"Failed to load image: {image_path}")
                return None
            
            return image
            
        except Exception as e:
            logger.error(f"Error loading image {image_path}: {e}")
            return None
    
    def _combine_images_vertically(self, images: List[np.ndarray]) -> Optional[np.ndarray]:
        """
        Combine images vertically with seamless text flow.
        
        Args:
            images: List of image arrays
            
        Returns:
            Combined image array
        """
        if not images:
            return None
        
        try:
            # Get dimensions
            heights = [img.shape[0] for img in images]
            widths = [img.shape[1] for img in images]
            
            # Use the maximum width for consistent alignment
            max_width = max(widths)
            
            # Calculate total height with minimal spacing for seamless text flow
            total_height = sum(heights) + (len(images) - 1) * self.vertical_margin
            
            # Create combined image
            combined = np.zeros((total_height, max_width, 3), dtype=np.uint8)
            combined.fill(255)  # White background
            
            # Place images vertically with seamless connection
            y_offset = 0
            for i, img in enumerate(images):
                h, w = img.shape[:2]
                
                # Center the image horizontally if it's narrower than max_width
                x_offset = (max_width - w) // 2
                
                # Place image in combined array
                combined[y_offset:y_offset + h, x_offset:x_offset + w] = img
                
                # Move to next position with minimal spacing
                y_offset += h + self.vertical_margin
            
            return combined
            
        except Exception as e:
            logger.error(f"Error combining images: {e}")
            return None
    
    def _has_text_content(self, image_path: Path) -> bool:
        """
        Check if an image contains text content using OCR.
        
        Args:
            image_path: Path to image file
            
        Returns:
            True if text is detected, False otherwise
        """
        try:
            # Quick OCR check with lower confidence threshold
            import pytesseract
            from PIL import Image
            
            # Set Tesseract path for Windows (same as OCRProcessor)
            pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
            
            # Load image
            image = Image.open(str(image_path))
            
            # Quick OCR with low confidence threshold
            text = pytesseract.image_to_string(image, config='--psm 6 --oem 3 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,;:!?()[]{}"\'-_/\\ ')
            
            # Check if meaningful text is found
            text = text.strip()
            if len(text) > 5:  # Reduced from 10 to 5 characters
                # Check if it contains mostly letters/numbers (not just symbols)
                alpha_count = sum(1 for c in text if c.isalnum())
                if alpha_count > len(text) * 0.2:  # Reduced from 0.3 to 0.2 (20% alphanumeric)
                    return True
            
            return False
            
        except Exception as e:
            return False  # Assume no text if we can't check
    
    def _should_combine_page(self, image_files: List[Path]) -> bool:
        """
        Determine if a page should be combined based on fragment analysis.
        
        Args:
            image_files: List of image files for a page
            
        Returns:
            True if page should be combined, False otherwise
        """
        # Only combine if there are multiple fragments
        if len(image_files) <= 1:
            return False
        
        # Check if any fragment contains text
        has_text = False
        for img_path in image_files:
            if self._has_text_content(img_path):
                has_text = True
                break
        
        return has_text
    
    def process_document_directory(self, doc_dir: Path) -> Dict[str, Path]:
        """
        Process a document directory to combine all page fragments.
        
        Args:
            doc_dir: Document directory containing image fragments
            
        Returns:
            Dictionary mapping page numbers to combined image paths
        """
        logger.info(f"Processing document directory: {doc_dir}")
        
        # Combine page fragments
        combined_pages = self.combine_page_fragments(doc_dir)
        
        # Save metadata about the combination
        metadata = {
            'document_dir': str(doc_dir),
            'combined_pages': len(combined_pages),
            'page_files': {page_num: str(path) for page_num, path in combined_pages.items()},
            'processing_time': str(Path(__file__).stat().st_mtime)
        }
        
        metadata_path = doc_dir / "page_combination_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Combined {len(combined_pages)} pages, metadata saved to {metadata_path}")
        return combined_pages
