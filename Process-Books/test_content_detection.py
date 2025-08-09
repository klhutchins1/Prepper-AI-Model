#!/usr/bin/env python3
"""
Test script for the content detection system.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from ocr.content_detector import ContentDetector, ContentType
from config_manager import ConfigManager

def test_content_detection():
    """Test the content detection system on the problematic image."""
    
    # Load configuration
    config = ConfigManager.load_config()
    
    # Initialize content detector
    content_config = config.get('ocr', {}).get('content_detection', {})
    detector = ContentDetector(content_config)
    
    # Test image path - use a combined page that exists
    test_image = Path("data/processed/(Psychomycological studies_ No. 1) Steven Hayden Pollock - Magic Mushroom Cultivation-Herbal Medicine Research Foundation (1977)/page_22_combined.png")
    
    if not test_image.exists():
        print(f"Test image not found: {test_image}")
        return
    
    print(f"Testing Content Detection on: {test_image.name}")
    print("=" * 60)
    
    try:
        # Test content detection
        print("Analyzing image content...")
        result = detector.detect_content_type(test_image)
        
        print(f"\nContent Detection Results:")
        print(f"Content Type: {result['content_type'].value}")
        print(f"Confidence: {result['confidence']:.3f}")
        print(f"Should OCR: {result['should_ocr']}")
        print(f"Reasoning: {result['reasoning']}")
        
        print(f"\nImage Analysis:")
        print(f"Text Ratio: {result['text_ratio']:.4f}")
        print(f"Edge Density: {result['edge_density']:.4f}")
        print(f"Contour Density: {result['contour_density']:.4f}")
        print(f"Color Variance: {result['color_variance']:.2f}")
        
        # Test with OCR result
        print(f"\nTesting with mock OCR result...")
        mock_ocr_result = {
            'final_text': 'el. NS',
            'confidence': 0.655
        }
        
        result_with_ocr = detector.detect_content_type(test_image, mock_ocr_result)
        print(f"Content Type (with OCR): {result_with_ocr['content_type'].value}")
        print(f"Confidence (with OCR): {result_with_ocr['confidence']:.3f}")
        print(f"Should OCR (with OCR): {result_with_ocr['should_ocr']}")
        print(f"Reasoning (with OCR): {result_with_ocr['reasoning']}")
        
        if result['content_type'] == ContentType.DRAWING:
            print(f"\n✅ Correctly identified as DRAWING - OCR will be skipped!")
        elif result['content_type'] == ContentType.TEXT:
            print(f"\n⚠️  Identified as TEXT - OCR will be applied")
        else:
            print(f"\n❓ Identified as {result['content_type'].value} - needs review")
            
    except Exception as e:
        print(f"❌ Error in content detection: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_content_detection()
