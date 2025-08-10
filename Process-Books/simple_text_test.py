#!/usr/bin/env python3
"""
Simple test for enhanced text processing.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

try:
    from text_processor.text_cleaner import EnhancedTextCleaner
    from config_manager import ConfigManager
    
    print("✅ Imports successful")
    
    # Load configuration
    config = ConfigManager.load_config()
    print("✅ Config loaded")
    
    # Initialize enhanced text cleaner
    text_config = config.get('text_processing', {})
    cleaner = EnhancedTextCleaner(text_config)
    print("✅ Enhanced text cleaner initialized")
    
    # Test text
    test_text = """
    MAGIC MUSHROOM CULTIVATION
    By Steven Hayden Pollock
    
    Chapter 1: Introduction
    
    This document contains medical information and survival techniques.
    """
    
    print("Processing text...")
    processed_data = cleaner.process_text(test_text, "test.pdf")
    
    print(f"✅ Processing completed!")
    print(f"Cleaned text length: {len(processed_data['cleaned_text'])}")
    
    if processed_data['metadata']:
        metadata = processed_data['metadata']
        print(f"Title: {metadata.title}")
        print(f"Author: {metadata.author}")
        print(f"Content Type: {metadata.content_type}")
    
    if processed_data['categories']:
        print(f"Categories: {list(processed_data['categories'].keys())}")
    
    print("✅ Test completed successfully!")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
