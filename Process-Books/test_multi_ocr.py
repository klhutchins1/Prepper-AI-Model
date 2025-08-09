#!/usr/bin/env python3
"""
Test script for the multi-OCR system.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from ocr.multi_ocr_processor import MultiOCRProcessor
from config_manager import ConfigManager

def test_multi_ocr():
    """Test the multi-OCR system on the problematic image."""
    
    # Load configuration
    config = ConfigManager.load_config()
    
    # Initialize multi-OCR processor
    ocr_config = config.get('ocr', {})
    ocr_config['use_multi_ocr'] = True  # Force multi-OCR
    multi_ocr = MultiOCRProcessor(ocr_config)
    
    # Test image path
    test_image = Path("data/processed/7 mistakes of Food Storage...By Vicki Tate/page_1_img_1_aed14404.png")
    
    if not test_image.exists():
        print(f"Test image not found: {test_image}")
        return
    
    print(f"Testing Multi-OCR on: {test_image.name}")
    print("=" * 60)
    
    try:
        # Test multi-OCR extraction
        print("Extracting text using multiple OCR engines...")
        result = multi_ocr.extract_text(test_image)
        
        print(f"\nMulti-OCR Results:")
        print(f"Final text length: {len(result.get('final_text', ''))} characters")
        print(f"Overall confidence: {result.get('confidence', 0):.3f}")
        print(f"Consensus method: {result.get('consensus_method', 'unknown')}")
        print(f"Engines used: {result.get('engines_used', [])}")
        
        print(f"\nFinal text (first 500 chars):")
        print("-" * 40)
        final_text = result.get('final_text', '')
        print(final_text[:500])
        print("-" * 40)
        
        # Show individual engine results
        print(f"\nIndividual Engine Results:")
        engine_results = result.get('engine_results', {})
        for engine_name, engine_result in engine_results.items():
            print(f"\n{engine_name.upper()}:")
            print(f"  Text length: {engine_result.get('length', 0)} chars")
            print(f"  Confidence: {engine_result.get('confidence', 0):.3f}")
            if 'error' in engine_result:
                print(f"  Error: {engine_result['error']}")
            else:
                text = engine_result.get('text', '')
                print(f"  Text preview: {text[:100]}...")
        
        if len(final_text) > 0:
            print(f"\n✅ Multi-OCR extraction successful!")
        else:
            print(f"\n❌ No text extracted from image")
            
    except Exception as e:
        print(f"❌ Error in multi-OCR extraction: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Cleanup
        multi_ocr.cleanup()

if __name__ == "__main__":
    test_multi_ocr()
