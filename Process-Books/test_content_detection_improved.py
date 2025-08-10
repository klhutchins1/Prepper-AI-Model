#!/usr/bin/env python3
"""
Test script for improved content detection.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

try:
    from image_processor.image_processor import ImageProcessor
    from config_manager import ConfigManager
    print("✅ Imports successful")
    
    config = ConfigManager.load_config()
    print("✅ Config loaded")
    
    image_config = config.get('image_processing', {})
    processor = ImageProcessor(image_config)
    print("✅ Image processor initialized")
    
    # Test with a page that should be text
    test_image = Path("data/processed/(Psychomycological studies_ No. 1) Steven Hayden Pollock - Magic Mushroom Cultivation-Herbal Medicine Research Foundation (1977)/page_26_combined.png")
    print(f"Testing TEXT image: {test_image}")
    print(f"File exists: {test_image.exists()}")
    
    if test_image.exists():
        # Load and analyze the image
        image = processor._load_image(test_image)
        if image is not None:
            analysis = processor._analyze_image(image)
            print(f"\n📊 TEXT Analysis Results:")
            print(f"Content Type: {analysis.content_type}")
            print(f"Confidence: {analysis.confidence:.3f}")
            
            print(f"\n🔍 Feature Analysis:")
            features = analysis.features
            print(f"  - Contour Count: {features.get('contour_count', 0)}")
            print(f"  - Small Contours: {features.get('small_contours', 0)}")
            print(f"  - Medium Contours: {features.get('medium_contours', 0)}")
            print(f"  - Large Contours: {features.get('large_contours', 0)}")
            print(f"  - Text Ratio: {features.get('text_ratio', 0):.3f}")
            print(f"  - Edge Density: {features.get('edge_density', 0):.4f}")
            print(f"  - Color Variance: {features.get('color_variance', 0):.2f}")
            print(f"  - Texture Score: {features.get('texture_score', 0):.2f}")
            print(f"  - Horizontal Lines: {features.get('horizontal_lines', 0)}")
            print(f"  - Line Count: {features.get('line_count', 0)}")
            
            if analysis.content_type == 'text':
                print(f"\n✅ Correctly identified as TEXT!")
            elif analysis.content_type == 'drawing':
                print(f"\n❌ Incorrectly identified as DRAWING (should be text)")
            else:
                print(f"\n❓ Identified as {analysis.content_type.upper()}")
        else:
            print("❌ Failed to load image")
    else:
        print("❌ Test file not found")
    
    print("\n" + "="*60)
    
    # Test with a drawing image
    drawing_image = Path("data/processed/(Psychomycological studies_ No. 1) Steven Hayden Pollock - Magic Mushroom Cultivation-Herbal Medicine Research Foundation (1977)/page_22_combined.png")
    print(f"Testing DRAWING image: {drawing_image}")
    print(f"File exists: {drawing_image.exists()}")
    
    if drawing_image.exists():
        # Load and analyze the image
        image = processor._load_image(drawing_image)
        if image is not None:
            analysis = processor._analyze_image(image)
            print(f"\n📊 DRAWING Analysis Results:")
            print(f"Content Type: {analysis.content_type}")
            print(f"Confidence: {analysis.confidence:.3f}")
            
            print(f"\n🔍 Feature Analysis:")
            features = analysis.features
            print(f"  - Contour Count: {features.get('contour_count', 0)}")
            print(f"  - Small Contours: {features.get('small_contours', 0)}")
            print(f"  - Medium Contours: {features.get('medium_contours', 0)}")
            print(f"  - Large Contours: {features.get('large_contours', 0)}")
            print(f"  - Text Ratio: {features.get('text_ratio', 0):.3f}")
            print(f"  - Edge Density: {features.get('edge_density', 0):.4f}")
            print(f"  - Color Variance: {features.get('color_variance', 0):.2f}")
            print(f"  - Texture Score: {features.get('texture_score', 0):.2f}")
            print(f"  - Horizontal Lines: {features.get('horizontal_lines', 0)}")
            print(f"  - Line Count: {features.get('line_count', 0)}")
            
            if analysis.content_type == 'drawing':
                print(f"\n✅ Correctly identified as DRAWING!")
            elif analysis.content_type == 'text':
                print(f"\n❌ Incorrectly identified as TEXT (should be drawing)")
            else:
                print(f"\n❓ Identified as {analysis.content_type.upper()}")
        else:
            print("❌ Failed to load image")
    else:
        print("❌ Drawing test file not found")
        
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
