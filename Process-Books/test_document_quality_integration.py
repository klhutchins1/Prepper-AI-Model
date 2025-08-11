#!/usr/bin/env python3
"""
Test script to verify text quality processing integration in document processor.
"""

import sys
from pathlib import Path
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

try:
    from document_processor import DocumentProcessor
    from config_manager import ConfigManager
    print("✅ Imports successful")
    
    # Load configuration
    config = ConfigManager.load_config()
    print("✅ Config loaded")
    
    # Initialize document processor
    processor = DocumentProcessor()
    print("✅ Document processor initialized with text quality processing")
    
    # Test with a sample document if available
    test_dir = Path("data/processed")
    if test_dir.exists():
        # Find a processed document to test
        processed_files = list(test_dir.glob("**/*_quality_assessment.json"))
        if processed_files:
            test_file = processed_files[0]
            print(f"\n🔍 TESTING QUALITY ASSESSMENT: {test_file.name}")
            print(f"{'='*80}")
            
            # Load quality assessment
            with open(test_file, 'r', encoding='utf-8') as f:
                quality_data = json.load(f)
            
            print(f"\n📊 QUALITY ASSESSMENT RESULTS:")
            print(f"{'='*40}")
            print(f"Overall Score: {quality_data.get('overall_score', 0):.3f}")
            print(f"Readability Score: {quality_data.get('readability_score', 0):.3f}")
            print(f"Spelling Score: {quality_data.get('spelling_score', 0):.3f}")
            print(f"Grammar Score: {quality_data.get('grammar_score', 0):.3f}")
            print(f"Coherence Score: {quality_data.get('coherence_score', 0):.3f}")
            print(f"Word Quality Score: {quality_data.get('word_quality_score', 0):.3f}")
            print(f"Confidence: {quality_data.get('confidence', 0):.3f}")
            print(f"Should Use Text: {quality_data.get('should_use_text', False)}")
            
            if quality_data.get('issues'):
                print(f"\n⚠️ ISSUES IDENTIFIED:")
                for issue in quality_data['issues']:
                    print(f"  - {issue}")
            
            if quality_data.get('corrections_applied'):
                print(f"\n🔧 CORRECTIONS APPLIED:")
                for correction in quality_data['corrections_applied'][:10]:  # Show first 10
                    print(f"  - {correction}")
                if len(quality_data['corrections_applied']) > 10:
                    print(f"  ... and {len(quality_data['corrections_applied']) - 10} more")
            
            # Check if corresponding text files exist
            base_name = test_file.stem.replace('_quality_assessment', '')
            text_file = test_file.parent / f"{base_name}_text.txt"
            processed_file = test_file.parent / f"{base_name}_processed.txt"
            
            print(f"\n📁 FILE STATUS:")
            print(f"{'='*40}")
            print(f"Original text file: {'✅' if text_file.exists() else '❌'} {text_file.name}")
            print(f"Processed text file: {'✅' if processed_file.exists() else '❌'} {processed_file.name}")
            print(f"Quality assessment: {'✅' if test_file.exists() else '❌'} {test_file.name}")
            
            if text_file.exists() and processed_file.exists():
                # Compare file sizes
                original_size = text_file.stat().st_size
                processed_size = processed_file.exists() and processed_file.stat().st_size or 0
                print(f"\n📏 FILE COMPARISON:")
                print(f"{'='*40}")
                print(f"Original text size: {original_size:,} bytes")
                print(f"Processed text size: {processed_size:,} bytes")
                if processed_size > 0:
                    size_diff = processed_size - original_size
                    size_diff_pct = (size_diff / original_size) * 100
                    print(f"Size difference: {size_diff:+,} bytes ({size_diff_pct:+.1f}%)")
            
        else:
            print("\n⚠️ No quality assessment files found. Run document processing first.")
            print("   Expected files: *_quality_assessment.json")
    else:
        print("\n⚠️ No processed data directory found. Run document processing first.")
        print("   Expected directory: data/processed")
    
    print(f"\n✅ Document quality integration test completed!")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
