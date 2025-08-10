#!/usr/bin/env python3
"""
Test script for the image processing system.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from image_processor.image_processor import ImageProcessor
from config_manager import ConfigManager

def test_image_processing():
    """Test the image processing system."""
    
    # Load configuration
    config = ConfigManager.load_config()
    
    # Initialize image processor
    image_config = config.get('image_processing', {})
    processor = ImageProcessor(image_config)
    
    # Find test images in processed data
    processed_dir = Path("data/processed")
    test_images = []
    
    # Look for some existing images to test with
    for doc_dir in processed_dir.iterdir():
        if doc_dir.is_dir():
            images = list(doc_dir.glob("*.png")) + list(doc_dir.glob("*.jpg"))
            test_images.extend(images[:2])  # Take first 2 images from each document
    
    if not test_images:
        print("❌ No test images found in processed data")
        return
    
    print(f"Testing Image Processing System")
    print("=" * 60)
    print(f"Found {len(test_images)} test images")
    
    # Create test output directory
    test_output_dir = Path("test_image_output")
    test_output_dir.mkdir(exist_ok=True)
    
    try:
        # Process images
        print(f"\nProcessing {len(test_images)} images...")
        processed_images = processor.process_images(test_images, test_output_dir)
        
        if not processed_images:
            print("❌ No images were processed successfully")
            return
        
        print(f"\n✅ Successfully processed {len(processed_images)} images!")
        
        # Display results
        print(f"\n📊 Processing Results:")
        for i, metadata in enumerate(processed_images, 1):
            print(f"\nImage {i}: {metadata.filename}")
            print(f"  - Type: {metadata.image_type}")
            print(f"  - Category: {metadata.category}")
            print(f"  - Dimensions: {metadata.dimensions}")
            print(f"  - Original size: {metadata.file_size_original:,} bytes")
            print(f"  - Processed size: {metadata.file_size_processed:,} bytes")
            print(f"  - Compression: {metadata.compression_ratio:.1%}")
            print(f"  - Quality score: {metadata.quality_score:.2f}")
            print(f"  - Tags: {', '.join(metadata.tags)}")
            print(f"  - Alt text: {metadata.alt_text}")
        
        # Show summary
        summary = processor.get_processing_summary(processed_images)
        print(f"\n📈 Processing Summary:")
        print(f"  - Total images: {summary.get('total_images', 0)}")
        print(f"  - Total original size: {summary.get('total_original_size', 0):,} bytes")
        print(f"  - Total processed size: {summary.get('total_processed_size', 0):,} bytes")
        print(f"  - Total savings: {summary.get('total_savings', 0):,} bytes")
        print(f"  - Overall compression: {summary.get('compression_ratio', 0):.1%}")
        print(f"  - Average quality: {summary.get('average_quality_score', 0):.2f}")
        print(f"  - Categories: {list(summary.get('categories', {}).keys())}")
        
        # Check output files
        print(f"\n📁 Output Files:")
        optimized_files = list(test_output_dir.glob("*_optimized.*"))
        metadata_files = list(test_output_dir.glob("*_metadata.json"))
        
        print(f"  - Optimized images: {len(optimized_files)}")
        print(f"  - Metadata files: {len(metadata_files)}")
        
        for file in optimized_files:
            print(f"    • {file.name}")
        
        print(f"\n✅ Image processing test completed successfully!")
        
    except Exception as e:
        print(f"❌ Error in image processing test: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_image_processing()
