"""
Simple text quality processor with pattern-based corrections and quality assessment.
No external dependencies required.
"""

import logging
import re
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import time

logger = logging.getLogger(__name__)


@dataclass
class TextQualityScore:
    """Text quality assessment results."""
    overall_score: float
    readability_score: float
    spelling_score: float
    grammar_score: float
    coherence_score: float
    word_quality_score: float
    issues: List[str]
    corrections_applied: List[str]
    confidence: float


class SimpleTextQualityProcessor:
    """Simple text quality processor with pattern-based corrections."""
    
    def __init__(self, config: Dict):
        """
        Initialize simple text quality processor.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        
        # Quality settings
        self.min_quality_score = config.get('min_quality_score', 0.6)
        self.enable_ocr_correction = config.get('enable_ocr_correction', True)
        
        # Common OCR error patterns
        self.ocr_error_patterns = {
            # Character substitutions
            r'\b([A-Za-z])I([A-Za-z])\b': r'\1l\2',  # I -> l in middle of words
            r'\bI([A-Za-z])\b': r'l\1',  # I -> l at start of words
            r'\b([A-Za-z])I\b': r'\1l',  # I -> l at end of words
            r'\b0([A-Za-z])\b': r'O\1',  # 0 -> O at start of words
            r'\b([A-Za-z])0\b': r'\1O',  # 0 -> O at end of words
            r'\b1([A-Za-z])\b': r'l\1',  # 1 -> l at start of words
            r'\b([A-Za-z])1\b': r'\1l',  # 1 -> l at end of words
            r'\b5([A-Za-z])\b': r'S\1',  # 5 -> S at start of words
            r'\b([A-Za-z])5\b': r'\1S',  # 5 -> S at end of words
            r'\b8([A-Za-z])\b': r'B\1',  # 8 -> B at start of words
            r'\b([A-Za-z])8\b': r'\1B',  # 8 -> B at end of words
            r'\b\|([A-Za-z])\b': r'l\1',  # | -> l at start of words
            r'\b([A-Za-z])\|\b': r'\1l',  # | -> l at end of words
            
            # Common word errors
            r'\btne\b': 'the',
            r'\bAitnougn\b': 'Although',
            r'\bniurelane\b': 'nucleus',
            r'\bnf\b': 'of',
            r'\bAinlnin\b': 'basidium',
            r'\bhadcidium\b': 'basidium',
            r'\beanntaing\b': 'containing',
            r'\bnaired\b': 'paired',
            r'\bsimpIest\b': 'simplest',
            r'\bcuItivation\b': 'cultivation',
            r'\bIittIe\b': 'little',
            r'\bsuppIies\b': 'supplies',
            r'\bAII\b': 'All',
            r'\bvermicuIite\b': 'vermiculite',
            r'\bweII\b': 'well',
            r'\bPsiIocybe\b': 'Psilocybe',
            r'\bespe-\b': 'especially',
            r'\bciaIIy\b': 'especially',
            r'\bPanaeoIus\b': 'Panaeolus',
            r'\bseIection\b': 'selection',
            r'\bSIightIy\b': 'Slightly',
            r'\bshouId\b': 'should',
            r'\boId\b': 'old',
            r'\bIess\b': 'less',
            r'\bsuitabIe\b': 'suitable',
            r'\bpre-\b': 'pre',
            r'\bferabIe\b': 'ferable',
            r'\bcattIe\b': 'cattle',
            r'\bmammaIs\b': 'mammals',
            r'\beIephants\b': 'elephants',
            r'\bexceIIent\b': 'excellent',
            r'\bdirectIy\b': 'directly',
            r'\bstaII\b': 'stall',
            r'\bstabIe\b': 'stable',
            r'\bunsuitabIe\b': 'unsuitable',
            r'\bcommerciaIIy\b': 'commercially',
            r'\bcommerciaI\b': 'commercial',
            r'\busuaIIy\b': 'usually',
            r'\bIike\b': 'like',
            r'\breaI\b': 'real',
            r'\bwiII\b': 'will',
            r'\bseII\b': 'sell',
            r'\bIargeIy\b': 'largely',
            r'\bpIaced\b': 'placed',
            r'\bpiIe\b': 'pile',
            r'\bbeging\b': 'beginning',
            r'\bcom-\b': 'com',
            r'\bideaI\b': 'ideal',
        }
        
        # Common word patterns for validation
        self.common_words = {
            'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by',
            'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had',
            'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might',
            'can', 'must', 'shall', 'this', 'that', 'these', 'those', 'a', 'an', 'the',
            'manure', 'vermiculite', 'water', 'jars', 'pressure', 'cooker', 'spores',
            'mushrooms', 'growing', 'cultivation', 'technique', 'method', 'process',
            'sterilization', 'inoculation', 'mycelium', 'substrate', 'temperature',
            'humidity', 'growth', 'development', 'harvest', 'yield', 'quality'
        }
        
    def process_text_quality(self, text: str, source_type: str = "extracted") -> Tuple[str, TextQualityScore]:
        """
        Process text through quality assessment and improvement pipeline.
        
        Args:
            text: Raw text to process
            source_type: Type of text source ("extracted", "ocr", "combined")
            
        Returns:
            Tuple of (improved_text, quality_score)
        """
        start_time = time.time()
        
        logger.info(f"Starting simple text quality processing for {source_type} text")
        
        # Step 1: Apply OCR-specific corrections
        if self.enable_ocr_correction:
            text, ocr_corrections = self._apply_ocr_corrections(text)
        else:
            ocr_corrections = []
        
        # Step 2: Apply basic text cleaning
        text, cleaning_corrections = self._apply_basic_cleaning(text)
        
        # Step 3: Assess overall quality
        quality_score = self._assess_text_quality(text)
        
        # Combine all corrections
        all_corrections = ocr_corrections + cleaning_corrections
        
        # Update quality score with corrections
        quality_score.corrections_applied = all_corrections
        
        processing_time = time.time() - start_time
        logger.info(f"Simple text quality processing completed in {processing_time:.2f}s")
        logger.info(f"Quality score: {quality_score.overall_score:.3f}")
        logger.info(f"Corrections applied: {len(all_corrections)}")
        
        return text, quality_score
    
    def _apply_ocr_corrections(self, text: str) -> Tuple[str, List[str]]:
        """Apply OCR-specific error corrections."""
        corrections = []
        original_text = text
        
        # Apply pattern-based corrections
        for pattern, replacement in self.ocr_error_patterns.items():
            if re.search(pattern, text):
                text = re.sub(pattern, replacement, text)
                corrections.append(f"OCR pattern: {pattern} -> {replacement}")
        
        # Fix common word splits
        word_split_patterns = [
            (r'\b(\w+)-\s*\n\s*(\w+)\b', r'\1\2'),  # Hyphenated words across lines
        ]
        
        for pattern, replacement in word_split_patterns:
            if re.search(pattern, text):
                text = re.sub(pattern, replacement, text)
                corrections.append(f"Word split: {pattern} -> {replacement}")
        
        # Fix capitalization issues
        text = self._fix_capitalization(text)
        
        if text != original_text:
            corrections.append("Applied OCR corrections")
        
        return text, corrections
    
    def _apply_basic_cleaning(self, text: str) -> Tuple[str, List[str]]:
        """Apply basic text cleaning."""
        corrections = []
        
        # Fix double spaces
        if '  ' in text:
            text = re.sub(r' +', ' ', text)
            corrections.append("Fixed double spaces")
        
        # Fix punctuation spacing
        text = re.sub(r'\s+([.,!?;:])', r'\1', text)
        text = re.sub(r'([.,!?;:])([A-Za-z])', r'\1 \2', text)
        corrections.append("Fixed punctuation spacing")
        
        # Remove excessive newlines
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        corrections.append("Fixed excessive newlines")
        
        return text, corrections
    
    def _fix_capitalization(self, text: str) -> str:
        """Fix capitalization issues in text."""
        # Fix sentence capitalization
        sentences = text.split('. ')
        corrected_sentences = []
        
        for i, sentence in enumerate(sentences):
            if sentence:
                if i == 0 or sentence[0].islower():
                    # Capitalize first letter
                    sentence = sentence[0].upper() + sentence[1:]
                corrected_sentences.append(sentence)
        
        return '. '.join(corrected_sentences)
    
    def _assess_text_quality(self, text: str) -> TextQualityScore:
        """Assess overall text quality using multiple metrics."""
        if not text:
            return TextQualityScore(
                overall_score=0.0,
                readability_score=0.0,
                spelling_score=0.0,
                grammar_score=0.0,
                coherence_score=0.0,
                word_quality_score=0.0,
                issues=["Empty text"],
                corrections_applied=[],
                confidence=0.0
            )
        
        issues = []
        
        # 1. Readability score
        readability_score = self._calculate_readability_score(text)
        
        # 2. Spelling score (pattern-based)
        spelling_score = self._calculate_spelling_score(text)
        
        # 3. Grammar score
        grammar_score = self._calculate_grammar_score(text)
        
        # 4. Coherence score
        coherence_score = self._calculate_coherence_score(text)
        
        # 5. Word quality score
        word_quality_score = self._calculate_word_quality_score(text)
        
        # Calculate overall score
        overall_score = (
            readability_score * 0.2 +
            spelling_score * 0.3 +
            grammar_score * 0.2 +
            coherence_score * 0.15 +
            word_quality_score * 0.15
        )
        
        # Identify issues
        if readability_score < 0.5:
            issues.append("Low readability")
        if spelling_score < 0.7:
            issues.append("Spelling issues")
        if grammar_score < 0.6:
            issues.append("Grammar issues")
        if coherence_score < 0.5:
            issues.append("Poor coherence")
        if word_quality_score < 0.6:
            issues.append("Word quality issues")
        
        # Calculate confidence based on consistency
        confidence = min(0.95, overall_score + 0.1)
        
        return TextQualityScore(
            overall_score=overall_score,
            readability_score=readability_score,
            spelling_score=spelling_score,
            grammar_score=grammar_score,
            coherence_score=coherence_score,
            word_quality_score=word_quality_score,
            issues=issues,
            corrections_applied=[],
            confidence=confidence
        )
    
    def _calculate_readability_score(self, text: str) -> float:
        """Calculate readability score."""
        words = text.split()
        sentences = text.split('. ')
        
        if not words or not sentences:
            return 0.0
        
        # Average word length
        avg_word_length = sum(len(word) for word in words) / len(words)
        
        # Average sentence length
        avg_sentence_length = len(words) / len(sentences)
        
        # Score based on reasonable ranges
        word_length_score = max(0, 1 - abs(avg_word_length - 5) / 5)
        sentence_length_score = max(0, 1 - abs(avg_sentence_length - 15) / 15)
        
        return (word_length_score + sentence_length_score) / 2
    
    def _calculate_spelling_score(self, text: str) -> float:
        """Calculate spelling score using pattern matching."""
        words = text.split()
        if not words:
            return 0.0
        
        # Count words with common OCR errors
        error_patterns = [
            r'\b[A-Za-z]*I[A-Za-z]*\b',  # Words with I instead of l
            r'\b[A-Za-z]*0[A-Za-z]*\b',  # Words with 0 instead of O
            r'\b[A-Za-z]*1[A-Za-z]*\b',  # Words with 1 instead of l
            r'\b[A-Za-z]*5[A-Za-z]*\b',  # Words with 5 instead of S
            r'\b[A-Za-z]*8[A-Za-z]*\b',  # Words with 8 instead of B
        ]
        
        error_count = 0
        for pattern in error_patterns:
            matches = re.findall(pattern, text)
            error_count += len(matches)
        
        # Count words that are in common vocabulary
        common_word_count = sum(1 for word in words if word.lower() in self.common_words)
        
        # Calculate scores
        error_score = max(0, 1 - (error_count / len(words)))
        vocabulary_score = common_word_count / len(words)
        
        return (error_score + vocabulary_score) / 2
    
    def _calculate_grammar_score(self, text: str) -> float:
        """Calculate grammar score using pattern analysis."""
        if not text:
            return 0.0
        
        words = text.split()
        if not words:
            return 0.0
        
        score = 1.0
        issues = 0
        
        try:
            # Check for common grammar issues
            # 1. Check sentence structure
            sentences = text.split('. ')
            
            for sentence in sentences:
                if sentence.strip():
                    # Check for proper capitalization
                    if sentence[0].islower():
                        issues += 1
                    
                    # Check for proper ending punctuation
                    if not sentence.rstrip().endswith(('.', '!', '?')):
                        issues += 1
            
            # 2. Check for double spaces
            double_spaces = text.count('  ')
            issues += double_spaces
            
            # 3. Check for punctuation spacing
            bad_punctuation = len(re.findall(r'[.,!?;:][A-Za-z]', text))
            issues += bad_punctuation
            
            # Calculate score
            total_checks = len(sentences) * 2 + len(words) * 0.1  # Weighted checks
            if total_checks > 0:
                score = max(0, 1 - (issues / total_checks))
            
        except Exception as e:
            logger.warning(f"Grammar score calculation failed: {e}")
            score = 0.7  # Default score
        
        return score
    
    def _calculate_coherence_score(self, text: str) -> float:
        """Calculate text coherence score."""
        sentences = text.split('. ')
        if len(sentences) < 2:
            return 0.8
        
        # Check for sentence length consistency
        lengths = [len(s.split()) for s in sentences if s.strip()]
        if not lengths:
            return 0.0
        
        # Calculate variance in sentence length
        avg_length = sum(lengths) / len(lengths)
        variance = sum((l - avg_length) ** 2 for l in lengths) / len(lengths)
        
        # Score based on consistency
        consistency_score = max(0, 1 - variance / 100)
        
        return consistency_score
    
    def _calculate_word_quality_score(self, text: str) -> float:
        """Calculate word quality score."""
        words = text.split()
        if not words:
            return 0.0
        
        # Count words that are in common vocabulary
        common_words = sum(1 for word in words if word.lower() in self.common_words)
        
        # Count words with reasonable length
        reasonable_length = sum(1 for word in words if 2 <= len(word) <= 15)
        
        # Calculate scores
        vocabulary_score = common_words / len(words)
        length_score = reasonable_length / len(words)
        
        return (vocabulary_score + length_score) / 2
    
    def should_use_text(self, quality_score: TextQualityScore) -> bool:
        """Determine if text quality is acceptable for use."""
        return quality_score.overall_score >= self.min_quality_score
    
    def get_best_text_version(self, text_versions: List[Tuple[str, TextQualityScore]]) -> Tuple[str, TextQualityScore]:
        """Select the best text version based on quality scores."""
        if not text_versions:
            return "", TextQualityScore(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, [], [], 0.0)
        
        # Sort by overall score
        sorted_versions = sorted(text_versions, key=lambda x: x[1].overall_score, reverse=True)
        
        return sorted_versions[0]
