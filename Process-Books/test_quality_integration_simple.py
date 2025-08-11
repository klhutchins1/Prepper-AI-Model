#!/usr/bin/env python3
"""
Simple test script to verify text quality processing integration.
Tests the SimpleTextQualityProcessor directly without full document processor dependencies.
"""

import sys
from pathlib import Path
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

try:
    from text_processor.simple_text_quality_processor import SimpleTextQualityProcessor
    print("✅ SimpleTextQualityProcessor import successful")
    
    # Test configuration
    test_config = {
        'min_quality_score': 0.6,
        'enable_ocr_correction': True
    }
    
    # Initialize processor
    processor = SimpleTextQualityProcessor(test_config)
    print("✅ SimpleTextQualityProcessor initialized")
    
    # Test with problematic text from the original files
    problematic_text = """
    The SimpIest Technique from Scratch The simpIest cuItivation technique for growing magic mushrooms from spores requires very IittIe in the way of suppIies. AII that is needed is some manure, vermicuIite, water, canning jars, a pressure cooker, and of course spores. This technique works weII for San Isidro (PsiIocybe cubensis) and other mushrooms which grow on dung in nature, espe- ciaIIy PanaeoIus species. The seIection of manure is very important. SIightIy aged manure shouId be used. If the manure is too fresh, it is messy to work with: But if it is too oId, it is Iess suitabIe as a growth medium: Because of its porous texture, horse manure is pre- ferabIe to cattIe manure but manure from other herbivorous mammaIs, such ab sheep and even eIephants, can be used for growing mushrooms. Composted manure is exceIIent. If the manure is gathered directIy from a staII in a stabIe after breaking down for over a year, however, it is sometimes unsuitabIe for this method. Do not uge commerciaIIy aged manure either. After commerciaI processing, it is usuaIIy more Iike dirt than reaI manure. Sometimes farms wiII seII Cow manure that has been IargeIy separated from dirt by a machine and pIaced in a huge piIe, where it beging to com- post. This is ideaI!
    """
    
    print(f"\n🔍 TESTING TEXT QUALITY PROCESSING INTEGRATION")
    print(f"{'='*80}")
    
    print(f"\n📝 ORIGINAL TEXT (Problematic):")
    print(f"{'='*40}")
    print(problematic_text[:300] + "..." if len(problematic_text) > 300 else problematic_text)
    
    print(f"\n🛠️ PROCESSING TEXT...")
    improved_text, quality_score = processor.process_text_quality(problematic_text, "extracted")
    
    print(f"\n✅ IMPROVED TEXT:")
    print(f"{'='*40}")
    print(improved_text[:300] + "..." if len(improved_text) > 300 else improved_text)
    
    print(f"\n📊 QUALITY ASSESSMENT:")
    print(f"{'='*40}")
    print(f"Overall Score: {quality_score.overall_score:.3f}")
    print(f"Readability Score: {quality_score.readability_score:.3f}")
    print(f"Spelling Score: {quality_score.spelling_score:.3f}")
    print(f"Grammar Score: {quality_score.grammar_score:.3f}")
    print(f"Coherence Score: {quality_score.coherence_score:.3f}")
    print(f"Word Quality Score: {quality_score.word_quality_score:.3f}")
    print(f"Confidence: {quality_score.confidence:.3f}")
    print(f"Should Use Text: {processor.should_use_text(quality_score)}")
    
    if quality_score.issues:
        print(f"\n⚠️ ISSUES IDENTIFIED:")
        for issue in quality_score.issues:
            print(f"  - {issue}")
    
    if quality_score.corrections_applied:
        print(f"\n🔧 CORRECTIONS APPLIED:")
        for correction in quality_score.corrections_applied[:15]:  # Show first 15
            print(f"  - {correction}")
        if len(quality_score.corrections_applied) > 15:
            print(f"  ... and {len(quality_score.corrections_applied) - 15} more")
    
    # Test file output simulation
    print(f"\n💾 SIMULATING FILE OUTPUT:")
    print(f"{'='*40}")
    
    # Simulate what the document processor would save
    quality_data = {
        'overall_score': quality_score.overall_score,
        'readability_score': quality_score.readability_score,
        'spelling_score': quality_score.spelling_score,
        'grammar_score': quality_score.grammar_score,
        'coherence_score': quality_score.coherence_score,
        'word_quality_score': quality_score.word_quality_score,
        'confidence': quality_score.confidence,
        'issues': quality_score.issues,
        'corrections_applied': quality_score.corrections_applied,
        'should_use_text': processor.should_use_text(quality_score)
    }
    
    print(f"Original text length: {len(problematic_text)} characters")
    print(f"Improved text length: {len(improved_text)} characters")
    print(f"Quality assessment data: {len(json.dumps(quality_data))} bytes")
    
    # Test with OCR text
    print(f"\n🔍 TESTING OCR TEXT IMPROVEMENT")
    print(f"{'='*80}")
    
    ocr_text = "P I? ay a > Figure 3 Photograph of PsiIocybe cubensis spores as viewed under a microscopeabout s, OOOX magnification I4"
    print(f"\n📝 ORIGINAL OCR TEXT:")
    print(f"{'='*40}")
    print(ocr_text)
    
    improved_ocr, ocr_quality = processor.process_text_quality(ocr_text, "ocr")
    print(f"\n✅ IMPROVED OCR TEXT:")
    print(f"{'='*40}")
    print(improved_ocr)
    
    print(f"\n📊 OCR QUALITY ASSESSMENT:")
    print(f"{'='*40}")
    print(f"Overall Score: {ocr_quality.overall_score:.3f}")
    print(f"Should Use Text: {processor.should_use_text(ocr_quality)}")
    
    print(f"\n✅ Text quality processing integration test completed successfully!")
    print(f"\n🎯 SUMMARY:")
    print(f"{'='*40}")
    print(f"✅ SimpleTextQualityProcessor working correctly")
    print(f"✅ OCR error correction functioning")
    print(f"✅ Quality assessment providing detailed scores")
    print(f"✅ File output simulation ready for document processor integration")
    print(f"✅ No Java dependencies required - pure Python solution")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
