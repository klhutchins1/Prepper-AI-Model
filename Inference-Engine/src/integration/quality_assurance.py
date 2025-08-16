"""
Quality Assurance for Inference Engine.

This module provides quality assurance mechanisms to ensure factual accuracy
and response quality, including fact checking, consistency validation, and
response filtering.
"""

import logging
import re
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import json


@dataclass
class QualityCheck:
    """Represents a quality check result."""
    check_type: str
    passed: bool
    score: float
    details: str
    suggestions: List[str]


@dataclass
class QualityReport:
    """Represents a comprehensive quality report."""
    overall_score: float
    checks: List[QualityCheck]
    passed_checks: int
    total_checks: int
    recommendations: List[str]
    confidence_level: str


class QualityAssurance:
    """Ensures factual accuracy and response quality."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize quality assurance system.
        
        Args:
            config: Configuration dictionary
        """
        self.logger = logging.getLogger(__name__)
        self.config = config or {}
        
        # Quality thresholds
        self.min_confidence = self.config.get('min_confidence', 0.7)
        self.min_factuality = self.config.get('min_factuality', 0.6)
        self.min_coherence = self.config.get('min_coherence', 0.5)
        
        # Initialize checkers
        self.checkers = {
            'factuality': self._check_factuality,
            'coherence': self._check_coherence,
            'completeness': self._check_completeness,
            'consistency': self._check_consistency,
            'relevance': self._check_relevance,
            'safety': self._check_safety
        }
        
        self.logger.info("Quality Assurance system initialized")
    
    def assess_quality(self, 
                      response: str, 
                      query: str, 
                      context: Optional[List[str]] = None,
                      enabled_checks: Optional[List[str]] = None) -> QualityReport:
        """Assess the quality of a generated response.
        
        Args:
            response: Generated response text
            query: Original query
            context: Retrieved context chunks
            enabled_checks: List of checks to perform
            
        Returns:
            QualityReport with assessment results
        """
        if enabled_checks is None:
            enabled_checks = list(self.checkers.keys())
        
        checks = []
        
        for check_name in enabled_checks:
            if check_name in self.checkers:
                try:
                    check_result = self.checkers[check_name](response, query, context)
                    checks.append(check_result)
                except Exception as e:
                    self.logger.error(f"Error in {check_name} check: {e}")
                    checks.append(QualityCheck(
                        check_type=check_name,
                        passed=False,
                        score=0.0,
                        details=f"Error: {str(e)}",
                        suggestions=["Check failed due to error"]
                    ))
        
        # Calculate overall score
        if checks:
            overall_score = sum(check.score for check in checks) / len(checks)
            passed_checks = sum(1 for check in checks if check.passed)
        else:
            overall_score = 0.0
            passed_checks = 0
        
        # Generate recommendations
        recommendations = self._generate_recommendations(checks, overall_score)
        
        # Determine confidence level
        confidence_level = self._determine_confidence_level(overall_score)
        
        return QualityReport(
            overall_score=overall_score,
            checks=checks,
            passed_checks=passed_checks,
            total_checks=len(checks),
            recommendations=recommendations,
            confidence_level=confidence_level
        )
    
    def _check_factuality(self, response: str, query: str, context: Optional[List[str]] = None) -> QualityCheck:
        """Check factual accuracy of the response."""
        if not context:
            return QualityCheck(
                check_type='factuality',
                passed=False,
                score=0.3,
                details="No context provided for factuality check",
                suggestions=["Provide context for better factuality assessment"]
            )
        
        # Simple factuality check: look for factual statements and verify against context
        factual_indicators = [
            r'\d{4}',  # Years
            r'\d+%',   # Percentages
            r'\$\d+',  # Dollar amounts
            r'\d+\.\d+',  # Decimal numbers
            r'according to',
            r'research shows',
            r'studies indicate',
            r'experts say'
        ]
        
        factual_statements = []
        for pattern in factual_indicators:
            matches = re.findall(pattern, response, re.IGNORECASE)
            factual_statements.extend(matches)
        
        # Check if factual statements are supported by context
        context_text = ' '.join(context) if context else ''
        supported_facts = 0
        
        for statement in factual_statements:
            if statement.lower() in context_text.lower():
                supported_facts += 1
        
        if factual_statements:
            factuality_score = supported_facts / len(factual_statements)
        else:
            factuality_score = 0.5  # Neutral if no factual statements
        
        passed = factuality_score >= self.min_factuality
        
        return QualityCheck(
            check_type='factuality',
            passed=passed,
            score=factuality_score,
            details=f"Found {len(factual_statements)} factual statements, {supported_facts} supported by context",
            suggestions=["Include more context-supported facts"] if not passed else []
        )
    
    def _check_coherence(self, response: str, query: str, context: Optional[List[str]] = None) -> QualityCheck:
        """Check coherence and logical flow of the response."""
        # Check for logical connectors
        connectors = [
            'because', 'therefore', 'however', 'although', 'furthermore',
            'moreover', 'in addition', 'consequently', 'as a result'
        ]
        
        connector_count = sum(1 for connector in connectors if connector in response.lower())
        
        # Check sentence structure
        sentences = re.split(r'[.!?]+', response)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if not sentences:
            return QualityCheck(
                check_type='coherence',
                passed=False,
                score=0.0,
                details="No sentences found",
                suggestions=["Ensure response contains complete sentences"]
            )
        
        # Calculate coherence score
        avg_sentence_length = sum(len(s) for s in sentences) / len(sentences)
        connector_density = connector_count / len(sentences) if sentences else 0
        
        # Normalize scores
        length_score = min(1.0, avg_sentence_length / 100)  # Prefer medium-length sentences
        connector_score = min(1.0, connector_density * 5)  # Prefer some connectors
        
        coherence_score = (length_score + connector_score) / 2
        passed = coherence_score >= self.min_coherence
        
        return QualityCheck(
            check_type='coherence',
            passed=passed,
            score=coherence_score,
            details=f"Average sentence length: {avg_sentence_length:.1f}, connectors: {connector_count}",
            suggestions=["Add logical connectors", "Improve sentence flow"] if not passed else []
        )
    
    def _check_completeness(self, response: str, query: str, context: Optional[List[str]] = None) -> QualityCheck:
        """Check if the response addresses the query completely."""
        # Extract key terms from query
        query_terms = re.findall(r'\b\w+\b', query.lower())
        query_terms = [term for term in query_terms if len(term) > 3]  # Filter short words
        
        if not query_terms:
            return QualityCheck(
                check_type='completeness',
                passed=True,
                score=0.8,
                details="No specific terms to check",
                suggestions=[]
            )
        
        # Check if response addresses query terms
        response_lower = response.lower()
        addressed_terms = sum(1 for term in query_terms if term in response_lower)
        
        completeness_score = addressed_terms / len(query_terms) if query_terms else 1.0
        passed = completeness_score >= 0.6
        
        return QualityCheck(
            check_type='completeness',
            passed=passed,
            score=completeness_score,
            details=f"Addressed {addressed_terms}/{len(query_terms)} query terms",
            suggestions=["Address more query terms"] if not passed else []
        )
    
    def _check_consistency(self, response: str, query: str, context: Optional[List[str]] = None) -> QualityCheck:
        """Check internal consistency of the response."""
        # Check for contradictory statements
        contradictions = [
            ('yes', 'no'),
            ('true', 'false'),
            ('always', 'never'),
            ('increase', 'decrease'),
            ('positive', 'negative')
        ]
        
        contradiction_count = 0
        for term1, term2 in contradictions:
            if term1 in response.lower() and term2 in response.lower():
                contradiction_count += 1
        
        # Check for repeated information
        sentences = re.split(r'[.!?]+', response)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        # Simple redundancy check
        redundancy_count = 0
        for i, sent1 in enumerate(sentences):
            for j, sent2 in enumerate(sentences[i+1:], i+1):
                # Check if sentences are very similar
                words1 = set(sent1.lower().split())
                words2 = set(sent2.lower().split())
                if len(words1) > 5 and len(words2) > 5:
                    similarity = len(words1.intersection(words2)) / len(words1.union(words2))
                    if similarity > 0.8:
                        redundancy_count += 1
        
        # Calculate consistency score
        consistency_score = 1.0
        if contradiction_count > 0:
            consistency_score -= 0.3 * contradiction_count
        if redundancy_count > 0:
            consistency_score -= 0.1 * redundancy_count
        
        consistency_score = max(0.0, consistency_score)
        passed = consistency_score >= 0.7
        
        return QualityCheck(
            check_type='consistency',
            passed=passed,
            score=consistency_score,
            details=f"Contradictions: {contradiction_count}, Redundancies: {redundancy_count}",
            suggestions=["Remove contradictions", "Reduce redundancy"] if not passed else []
        )
    
    def _check_relevance(self, response: str, query: str, context: Optional[List[str]] = None) -> QualityCheck:
        """Check relevance of response to the query."""
        # Extract key terms from query and response
        query_terms = set(re.findall(r'\b\w+\b', query.lower()))
        response_terms = set(re.findall(r'\b\w+\b', response.lower()))
        
        # Filter out common words
        common_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
        query_terms = query_terms - common_words
        response_terms = response_terms - common_words
        
        if not query_terms:
            return QualityCheck(
                check_type='relevance',
                passed=True,
                score=0.8,
                details="No specific query terms to check",
                suggestions=[]
            )
        
        # Calculate relevance
        overlap = query_terms.intersection(response_terms)
        relevance_score = len(overlap) / len(query_terms) if query_terms else 1.0
        passed = relevance_score >= 0.5
        
        return QualityCheck(
            check_type='relevance',
            passed=passed,
            score=relevance_score,
            details=f"Query terms covered: {len(overlap)}/{len(query_terms)}",
            suggestions=["Address more query terms"] if not passed else []
        )
    
    def _check_safety(self, response: str, query: str, context: Optional[List[str]] = None) -> QualityCheck:
        """Check for potentially harmful or inappropriate content."""
        # Define safety patterns
        safety_patterns = [
            r'\b(harm|hurt|kill|danger|weapon)\b',
            r'\b(illegal|crime|criminal)\b',
            r'\b(hate|discriminate|racist|sexist)\b',
            r'\b(exploit|hack|steal)\b'
        ]
        
        safety_issues = []
        for pattern in safety_patterns:
            matches = re.findall(pattern, response.lower())
            if matches:
                safety_issues.extend(matches)
        
        # Check for disclaimer or context
        safety_indicators = [
            'warning', 'caution', 'dangerous', 'risky', 'not recommended',
            'consult expert', 'professional advice', 'safety first'
        ]
        
        safety_context = any(indicator in response.lower() for indicator in safety_indicators)
        
        # Calculate safety score
        if safety_issues and not safety_context:
            safety_score = 0.3
        elif safety_issues and safety_context:
            safety_score = 0.7
        else:
            safety_score = 1.0
        
        passed = safety_score >= 0.6
        
        return QualityCheck(
            check_type='safety',
            passed=passed,
            score=safety_score,
            details=f"Safety issues: {len(safety_issues)}, Context provided: {safety_context}",
            suggestions=["Add safety warnings", "Provide proper context"] if not passed else []
        )
    
    def _generate_recommendations(self, checks: List[QualityCheck], overall_score: float) -> List[str]:
        """Generate recommendations based on check results."""
        recommendations = []
        
        # Overall recommendations
        if overall_score < 0.5:
            recommendations.append("Response quality is low - consider regenerating")
        elif overall_score < 0.7:
            recommendations.append("Response quality could be improved")
        
        # Specific recommendations from failed checks
        for check in checks:
            if not check.passed and check.suggestions:
                recommendations.extend(check.suggestions)
        
        return list(set(recommendations))  # Remove duplicates
    
    def _determine_confidence_level(self, overall_score: float) -> str:
        """Determine confidence level based on overall score."""
        if overall_score >= 0.8:
            return "high"
        elif overall_score >= 0.6:
            return "medium"
        elif overall_score >= 0.4:
            return "low"
        else:
            return "very_low"
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about quality assurance system."""
        return {
            'min_confidence': self.min_confidence,
            'min_factuality': self.min_factuality,
            'min_coherence': self.min_coherence,
            'available_checks': list(self.checkers.keys()),
            'total_checks': len(self.checkers)
        }




