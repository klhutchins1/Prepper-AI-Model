#!/usr/bin/env python3
"""
Test script for text quality improvement.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

try:
    from text_processor.text_quality_processor import TextQualityProcessor
    from config_manager import ConfigManager
    
    print("✅ Imports successful")
    
    # Load configuration
    config = ConfigManager.load_config()
    print("✅ Config loaded")
    
    # Initialize text quality processor
    quality_config = {
        'min_quality_score': 0.6,
        'enable_spell_check': True,
        'enable_grammar_check': True,
        'enable_language_validation': True,
        'enable_ocr_correction': True
    }
    
    processor = TextQualityProcessor(quality_config)
    print("✅ Text quality processor initialized")
    
    # Test with problematic text from your examples
    problematic_text = """
    The SimpIest Technique from Scratch The simpIest cuItivation technique for growing magic mushrooms from spores requires very IittIe in the way of suppIies. AII that is needed is some manure, vermicuIite, water, canning jars, a pressure cooker, and of course spores. This technique works weII for San Isidro (PsiIocybe cubensis) and other mushrooms which grow on dung in nature, espe- ciaIIy PanaeoIus species. The seIection of manure is very important. SIightIy aged manure shouId be used. If the manure is too fresh, it is messy to work with: But if it is too oId, it is Iess suitabIe as a growth medium: Because of its porous texture, horse manure is pre- ferabIe to cattIe manure but manure from other herbivorous mammaIs, such ab sheep and even eIephants, can be used for growing mushrooms. Composted manure is exceIIent. If the manure is gathered directIy from a staII in a stabIe after breaking down for over a year, however, it is sometimes unsuitabIe for this method. Do not uge commerciaIIy aged manure either. After commerciaI processing, it is usuaIIy more Iike dirt than reaI manure. Sometimes farms wiII seII Cow manure that has been IargeIy separated from dirt by a machine and pIaced in a huge piIe, where it beging to com- post. This is ideaI!
    """
    
    print(f"\n🔍 TESTING TEXT QUALITY IMPROVEMENT")
    print(f"{'='*80}")
    
    print(f"\n📝 ORIGINAL TEXT (Problematic):")
    print(f"{'='*40}")
    print(problematic_text[:500] + "..." if len(problematic_text) > 500 else problematic_text)
    
    # Process the text
    print(f"\n🛠️ PROCESSING TEXT...")
    improved_text, quality_score = processor.process_text_quality(problematic_text, "extracted")
    
    print(f"\n✅ IMPROVED TEXT:")
    print(f"{'='*40}")
    print(improved_text[:500] + "..." if len(improved_text) > 500 else improved_text)
    
    print(f"\n📊 QUALITY ASSESSMENT:")
    print(f"{'='*40}")
    print(f"Overall Score: {quality_score.overall_score:.3f}")
    print(f"Readability Score: {quality_score.readability_score:.3f}")
    print(f"Spelling Score: {quality_score.spelling_score:.3f}")
    print(f"Grammar Score: {quality_score.grammar_score:.3f}")
    print(f"Coherence Score: {quality_score.coherence_score:.3f}")
    print(f"Word Quality Score: {quality_score.word_quality_score:.3f}")
    print(f"Confidence: {quality_score.confidence:.3f}")
    
    if quality_score.issues:
        print(f"\n⚠️ ISSUES IDENTIFIED:")
        for issue in quality_score.issues:
            print(f"  - {issue}")
    
    if quality_score.corrections_applied:
        print(f"\n🔧 CORRECTIONS APPLIED:")
        for correction in quality_score.corrections_applied[:10]:  # Show first 10
            print(f"  - {correction}")
        if len(quality_score.corrections_applied) > 10:
            print(f"  ... and {len(quality_score.corrections_applied) - 10} more")
    
    # Test with OCR results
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
    print(f"Readability Score: {ocr_quality.readability_score:.3f}")
    print(f"Spelling Score: {ocr_quality.spelling_score:.3f}")
    print(f"Grammar Score: {ocr_quality.grammar_score:.3f}")
    print(f"Coherence Score: {ocr_quality.coherence_score:.3f}")
    print(f"Word Quality Score: {ocr_quality.word_quality_score:.3f}")
    
    # Test text version selection
    print(f"\n🏆 TESTING BEST TEXT VERSION SELECTION")
    print(f"{'='*80}")
    
    # Create multiple text versions with different quality
    text_versions = [
        (problematic_text, quality_score),
        (improved_text, quality_score),
        (ocr_text, ocr_quality),
        (improved_ocr, ocr_quality)
    ]
    
    best_text, best_quality = processor.get_best_text_version(text_versions)
    
    print(f"\n🎯 BEST TEXT VERSION SELECTED:")
    print(f"{'='*40}")
    print(f"Quality Score: {best_quality.overall_score:.3f}")
    print(f"Text Preview: {best_text[:200]}...")
    
    # Test quality threshold
    print(f"\n✅ QUALITY THRESHOLD TESTING")
    print(f"{'='*80}")
    
    threshold = 0.6
    should_use = processor.should_use_text(quality_score)
    
    print(f"Quality Score: {quality_score.overall_score:.3f}")
    print(f"Threshold: {threshold}")
    print(f"Should Use: {should_use}")
    
    if should_use:
        print("✅ Text quality is acceptable for use")
    else:
        print("❌ Text quality is below threshold - needs improvement")
    
    print(f"\n✅ Text quality improvement test completed successfully!")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
