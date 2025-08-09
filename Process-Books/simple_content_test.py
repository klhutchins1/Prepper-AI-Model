#!/usr/bin/env python3
"""
Simple test for content detection.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

try:
    from ocr.content_detector import ContentDetector, ContentType
    from config_manager import ConfigManager
    
    print("✅ Imports successful")
    
    # Load configuration
    config = ConfigManager.load_config()
    print("✅ Config loaded")
    
    # Initialize content detector
    content_config = config.get('ocr', {}).get('content_detection', {})
    detector = ContentDetector(content_config)
    print("✅ Content detector initialized")
    
    # Test with a simple path
    test_image = Path("data/processed/(Psychomycological studies_ No. 1) Steven Hayden Pollock - Magic Mushroom Cultivation-Herbal Medicine Research Foundation (1977)/page_22_combined.png")
    
    print(f"Testing file: {test_image}")
    print(f"File exists: {test_image.exists()}")
    
    if test_image.exists():
        # Test content detection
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
        
        if result['content_type'] == ContentType.DRAWING:
            print(f"\n✅ Correctly identified as DRAWING - OCR will be skipped!")
        elif result['content_type'] == ContentType.TEXT:
            print(f"\n✅ Identified as TEXT - OCR will be applied")
        else:
            print(f"\n❓ Identified as {result['content_type'].value}")
    else:
        print("❌ Test file not found")
        
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
