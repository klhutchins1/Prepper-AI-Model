#!/usr/bin/env python3
"""
Test script for the enhanced text processing pipeline.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from text_processor.text_cleaner import EnhancedTextCleaner
from config_manager import ConfigManager

def test_enhanced_text_processing():
    """Test the enhanced text processing pipeline."""
    
    # Load configuration
    config = ConfigManager.load_config()
    
    # Initialize enhanced text cleaner
    text_config = config.get('text_processing', {})
    cleaner = EnhancedTextCleaner(text_config)
    
    # Test text with various content
    test_text = """
    Page 1
    
    MAGIC MUSHROOM CULTIVATION
    By Steven Hayden Pollock
    
    Copyright © 1977 Herbal Medicine Research Foundation
    ISBN: 0-123456-78-9
    
    Chapter 1: Introduction
    
    Psychotropic mushrooms naturally grow throughout most of the terrestrial world and are eagerly hunted by psychomycophiles worldwide.
    
    1.1 Basic Concepts
    
    The majority of these mushrooms produce psilocin as a hallucinogenic constituent.
    
    1.2 Safety Considerations
    
    Always ensure proper identification before consumption.
    
    Page 2
    
    Chapter 2: Cultivation Methods
    
    2.1 Sterile Technique
    
    Sterile conditions are essential for successful cultivation.
    
    This document contains information about:
    - Medical applications
    - Survival techniques
    - Technical procedures
    - Agricultural methods
    """
    
    print("Testing Enhanced Text Processing Pipeline")
    print("=" * 60)
    
    try:
        # Process text through enhanced pipeline
        print("Processing text...")
        processed_data = cleaner.process_text(test_text, "test_document.pdf")
        
        print(f"\n✅ Processing completed successfully!")
        
        # Display results
        print(f"\n📊 Processing Results:")
        print(f"  - Original length: {len(test_text)} characters")
        print(f"  - Cleaned length: {len(processed_data['cleaned_text'])} characters")
        
        # Debug: Show cleaned text
        print(f"\n🔍 Cleaned Text Preview:")
        print("-" * 40)
        print(processed_data['cleaned_text'][:500])
        print("-" * 40)
        
        # Display metadata
        if processed_data['metadata']:
            metadata = processed_data['metadata']
            print(f"\n📋 Extracted Metadata:")
            print(f"  - Title: {metadata.title}")
            print(f"  - Author: {metadata.author}")
            print(f"  - ISBN: {metadata.isbn}")
            print(f"  - Publication Date: {metadata.publication_date}")
            print(f"  - Content Type: {metadata.content_type}")
            print(f"  - Word Count: {metadata.word_count}")
        
        # Display structure
        if processed_data['structure']:
            structure = processed_data['structure']
            print(f"\n📖 Document Structure:")
            print(f"  - Chapters: {len(structure.chapters)}")
            print(f"  - Sections: {len(structure.sections)}")
            print(f"  - Headings: {len(structure.headings)}")
            
            if structure.chapters:
                print(f"    Chapters found:")
                for chapter in structure.chapters:
                    print(f"      - {chapter['text']}")
        
        # Display categories
        if processed_data['categories']:
            print(f"\n🏷️  Content Categories:")
            for category, confidence in processed_data['categories'].items():
                print(f"  - {category}: {confidence:.2f}")
        
        # Display statistics
        if processed_data['statistics']:
            stats = processed_data['statistics']
            print(f"\n📈 Processing Statistics:")
            print(f"  - Text Length: {stats['text_length']}")
            print(f"  - Word Count: {stats['word_count']}")
            print(f"  - Line Count: {stats['line_count']}")
            print(f"  - Paragraph Count: {stats['paragraph_count']}")
            print(f"  - Chapter Count: {stats['chapter_count']}")
            print(f"  - Section Count: {stats['section_count']}")
            print(f"  - Heading Count: {stats['heading_count']}")
            print(f"  - Category Count: {stats['category_count']}")
            print(f"  - Has Metadata: {stats['has_metadata']}")
        
        # Test saving files
        print(f"\n💾 Testing file saving...")
        output_path = Path("test_output")
        text_path, metadata_path = cleaner.save_processed_text(processed_data, output_path)
        
        print(f"  - Text saved to: {text_path}")
        print(f"  - Metadata saved to: {metadata_path}")
        
        # Clean up test files
        if text_path.exists():
            text_path.unlink()
        if metadata_path.exists():
            metadata_path.unlink()
        
        print(f"\n✅ Enhanced text processing pipeline test completed successfully!")
        
    except Exception as e:
        print(f"❌ Error in enhanced text processing: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_enhanced_text_processing()
