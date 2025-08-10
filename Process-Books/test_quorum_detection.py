#!/usr/bin/env python3
"""
Test script for quorum-based content detection system.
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
    print(f"✅ Quorum detection enabled: {processor.use_quorum_detection}")
    print(f"✅ Quorum threshold: {processor.quorum_threshold}")
    print(f"✅ Method weights: {processor.method_weights}")
    
    # Test with a text image
    test_image = Path("data/processed/(Psychomycological studies_ No. 1) Steven Hayden Pollock - Magic Mushroom Cultivation-Herbal Medicine Research Foundation (1977)/page_26_combined.png")
    print(f"\n🔍 Testing TEXT image: {test_image}")
    print(f"File exists: {test_image.exists()}")
    
    if test_image.exists():
        # Load and analyze the image
        image = processor._load_image(test_image)
        if image is not None:
            analysis = processor._analyze_image(image)
            print(f"\n📊 QUORUM Analysis Results:")
            print(f"Final Content Type: {analysis.content_type}")
            print(f"Final Confidence: {analysis.confidence:.3f}")
            
            if analysis.quorum_decision:
                print(f"\n🗳️  QUORUM DECISION DETAILS:")
                print(f"  - Consensus Reasoning: {analysis.quorum_decision.consensus_reasoning}")
                print(f"  - Vote Counts: {analysis.quorum_decision.vote_counts}")
                print(f"  - Winning Methods: {analysis.quorum_decision.winning_methods}")
                print(f"  - Method Votes:")
                for method, vote in analysis.quorum_decision.method_votes.items():
                    print(f"    • {method}: {vote}")
            
            print(f"\n🔍 Feature Analysis:")
            features = analysis.features
            print(f"  - Contour Count: {features.get('contour_count', 0)}")
            print(f"  - Small Contours: {features.get('small_contours', 0)}")
            print(f"  - Text Ratio: {features.get('text_ratio', 0):.3f}")
            print(f"  - Edge Density: {features.get('edge_density', 0):.4f}")
            print(f"  - Color Variance: {features.get('color_variance', 0):.2f}")
            print(f"  - Horizontal Lines: {features.get('horizontal_lines', 0)}")
            
            if analysis.content_type == 'text':
                print(f"\n✅ Correctly identified as TEXT!")
            else:
                print(f"\n❓ Identified as {analysis.content_type.upper()}")
        else:
            print("❌ Failed to load image")
    else:
        print("❌ Test file not found")
    
    print("\n" + "="*80)
    
    # Test with a drawing image
    drawing_image = Path("data/processed/(Psychomycological studies_ No. 1) Steven Hayden Pollock - Magic Mushroom Cultivation-Herbal Medicine Research Foundation (1977)/page_22_combined.png")
    print(f"🔍 Testing DRAWING image: {drawing_image}")
    print(f"File exists: {drawing_image.exists()}")
    
    if drawing_image.exists():
        # Load and analyze the image
        image = processor._load_image(drawing_image)
        if image is not None:
            analysis = processor._analyze_image(image)
            print(f"\n📊 QUORUM Analysis Results:")
            print(f"Final Content Type: {analysis.content_type}")
            print(f"Final Confidence: {analysis.confidence:.3f}")
            
            if analysis.quorum_decision:
                print(f"\n🗳️  QUORUM DECISION DETAILS:")
                print(f"  - Consensus Reasoning: {analysis.quorum_decision.consensus_reasoning}")
                print(f"  - Vote Counts: {analysis.quorum_decision.vote_counts}")
                print(f"  - Winning Methods: {analysis.quorum_decision.winning_methods}")
                print(f"  - Method Votes:")
                for method, vote in analysis.quorum_decision.method_votes.items():
                    print(f"    • {method}: {vote}")
            
            print(f"\n🔍 Feature Analysis:")
            features = analysis.features
            print(f"  - Contour Count: {features.get('contour_count', 0)}")
            print(f"  - Small Contours: {features.get('small_contours', 0)}")
            print(f"  - Text Ratio: {features.get('text_ratio', 0):.3f}")
            print(f"  - Edge Density: {features.get('edge_density', 0):.4f}")
            print(f"  - Color Variance: {features.get('color_variance', 0):.2f}")
            print(f"  - Horizontal Lines: {features.get('horizontal_lines', 0)}")
            
            if analysis.content_type == 'drawing':
                print(f"\n✅ Correctly identified as DRAWING!")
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
