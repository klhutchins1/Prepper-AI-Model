#!/usr/bin/env python3
"""
Test script to verify PDF text extraction is working.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from extractors.pdf_extractor import PDFExtractor
from config_manager import ConfigManager

def test_pdf_extraction():
    """Test PDF text extraction on a sample document."""
    
    # Load configuration
    config = ConfigManager.load_config()
    
    # Initialize PDF extractor
    pdf_config = config.get('extractors', {}).get('pdf', {})
    extractor = PDFExtractor(pdf_config)
    
    # Test file path
    test_file = Path(r"\\unraid\upload\Prep Documents\test\7 mistakes of Food Storage...By Vicki Tate.pdf")
    
    if not test_file.exists():
        print(f"Test file not found: {test_file}")
        return
    
    print(f"Testing PDF text extraction on: {test_file.name}")
    print("=" * 60)
    
    try:
        # Test text extraction
        print("Extracting text from PDF...")
        text = extractor.extract_text(test_file)
        
        print(f"Extracted text length: {len(text)} characters")
        print("\nFirst 500 characters:")
        print("-" * 40)
        print(text[:500])
        print("-" * 40)
        
        if len(text) > 0:
            print("✅ PDF text extraction is working!")
        else:
            print("❌ No text extracted from PDF")
            
    except Exception as e:
        print(f"❌ Error extracting text: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_pdf_extraction()
