#!/usr/bin/env python3
"""
Debug script to test OCR on the problematic image.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from ocr.ocr_processor import OCRProcessor
from config_manager import ConfigManager

def test_ocr_debug():
    """Test OCR on the problematic image."""
    
    # Load configuration
    config = ConfigManager.load_config()
    
    # Initialize OCR processor
    ocr_config = config.get('ocr', {})
    ocr_processor = OCRProcessor(ocr_config)
    
    # Test image path
    test_image = Path("data/processed/7 mistakes of Food Storage...By Vicki Tate/page_1_img_1_aed14404.png")
    
    if not test_image.exists():
        print(f"Test image not found: {test_image}")
        return
    
    print(f"Testing OCR on: {test_image.name}")
    print("=" * 60)
    
    try:
        # Test OCR extraction
        print("Extracting text from image...")
        text = ocr_processor.extract_text(test_image)
        
        print(f"Extracted text length: {len(text)} characters")
        print("\nFirst 500 characters:")
        print("-" * 40)
        print(text[:500])
        print("-" * 40)
        
        if len(text) > 0:
            print("✅ OCR extraction is working!")
        else:
            print("❌ No text extracted from image")
            
        # Get engine status
        status = ocr_processor.get_engine_status()
        print(f"\nOCR Engine Status:")
        print(f"Tesseract: {status['tesseract']}")
        print(f"EasyOCR: {status['easyocr']}")
            
    except Exception as e:
        print(f"❌ Error extracting text: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_ocr_debug()
