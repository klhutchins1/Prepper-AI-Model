#!/usr/bin/env python3
"""
Test script for the extended quorum detection system with 12 detection methods.
"""

import sys
import os
from pathlib import Path

# Add the src directory to the Python path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from image_processor.image_processor import ImageProcessor
import json

def load_config():
    """Load configuration from default_config.json"""
    config_path = Path(__file__).parent / 'config' / 'default_config.json'
    with open(config_path, 'r') as f:
        return json.load(f)

def test_quorum_detection():
    """Test the extended quorum detection system"""
    print("🧪 Testing Extended Quorum Detection System")
    print("=" * 60)
    
    # Load configuration
    config = load_config()
    image_config = config.get('image_processing', {})
    
    # Initialize image processor
    processor = ImageProcessor(image_config)
    
    print(f"✅ Image processor initialized with {len(processor.method_weights)} detection methods:")
    for method, weight in processor.method_weights.items():
        print(f"   - {method}: weight {weight}")
    
    print(f"\n📊 Quorum threshold: {processor.quorum_threshold}")
    print(f"🔧 Using quorum detection: {processor.use_quorum_detection}")
    
    # Test images
    test_images = [
        "data/processed/(Psychomycological studies_ No. 1) Steven Hayden Pollock - Magic Mushroom Cultivation-Herbal Medicine Research Foundation (1977)/page_26_combined.png",  # Text
        "data/processed/(Psychomycological studies_ No. 1) Steven Hayden Pollock - Magic Mushroom Cultivation-Herbal Medicine Research Foundation (1977)/page_22_combined.png"   # Drawing
    ]
    
    for image_path in test_images:
        print(f"\n{'='*60}")
        print(f"🔍 Testing: {Path(image_path).name}")
        print(f"{'='*60}")
        
        if not os.path.exists(image_path):
            print(f"❌ Test image not found: {image_path}")
            continue
        
        try:
            # Load and analyze image
            image = processor._load_image(Path(image_path))
            if image is None:
                print(f"❌ Failed to load image: {image_path}")
                continue
            
            # Extract features
            features = processor._extract_features(image)
            aspect_ratio = image.shape[1] / image.shape[0]
            
            print(f"📐 Image dimensions: {image.shape[1]}x{image.shape[0]} (aspect ratio: {aspect_ratio:.2f})")
            print(f"🔍 Extracted {len(features)} features")
            
            # Run quorum detection
            content_type, confidence, quorum_decision = processor._detect_content_type_quorum(features, aspect_ratio)
            
            print(f"\n🎯 FINAL RESULT:")
            print(f"   Content Type: {content_type}")
            print(f"   Confidence: {confidence:.3f}")
            
            if quorum_decision:
                print(f"\n📊 QUORUM DECISION DETAILS:")
                print(f"   Consensus Reasoning: {quorum_decision.consensus_reasoning}")
                print(f"   Vote Counts: {quorum_decision.vote_counts}")
                print(f"   Winning Methods: {quorum_decision.winning_methods}")
                
                print(f"\n🗳️ INDIVIDUAL METHOD VOTES:")
                for method, vote in quorum_decision.method_votes.items():
                    weight = processor.method_weights.get(method, 1.0)
                    print(f"   - {method} (weight {weight}): {vote}")
            
            print(f"\n🔬 FEATURE ANALYSIS:")
            key_features = ['text_ratio', 'edge_density', 'color_variance', 'contour_count', 
                          'small_contours', 'texture_score', 'sharpness', 'complexity_score']
            for feature in key_features:
                if feature in features:
                    print(f"   - {feature}: {features[feature]:.3f}")
            
        except Exception as e:
            print(f"❌ Error processing {image_path}: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    test_quorum_detection()
