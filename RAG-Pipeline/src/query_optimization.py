#!/usr/bin/env python3
"""
Query Optimization Module for RAG Pipeline

This module implements advanced query optimization techniques including:
- Query expansion with synonyms and related terms
- Query reformulation for better semantic understanding
- Domain-specific query enhancement
- Query preprocessing and normalization
- Multi-query generation for comprehensive retrieval
"""

import re
import json
import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path
import nltk
from nltk.corpus import wordnet
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.tag import pos_tag

# Download required NLTK data
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger')

logger = logging.getLogger(__name__)

@dataclass
class QueryVariant:
    """Represents a query variant with metadata."""
    query: str
    variant_type: str  # 'original', 'expanded', 'reformulated', 'enhanced'
    confidence: float  # 0.0 to 1.0
    description: str
    metadata: Dict[str, Any]

@dataclass
class QueryOptimizationResult:
    """Result of query optimization process."""
    original_query: str
    variants: List[QueryVariant]
    primary_query: str  # Best variant for primary search
    fallback_queries: List[str]  # Additional queries for broader search
    optimization_metadata: Dict[str, Any]

class QueryPreprocessor:
    """Handles query preprocessing and normalization."""
    
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those',
            # spelled-out numerals
            'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'
        }
    
    def preprocess_query(self, query: str) -> str:
        """
        Preprocess and normalize a query.
        
        Args:
            query: Raw query string
            
        Returns:
            Preprocessed query string
        """
        # Convert to lowercase
        query = query.lower()
        
        # Remove extra whitespace
        query = re.sub(r'\s+', ' ', query).strip()
        
        # Remove punctuation except for important ones
        query = re.sub(r'[^\w\s\-\.\?]', ' ', query)
        
        # Normalize whitespace again
        query = re.sub(r'\s+', ' ', query).strip()
        
        return query
    
    def extract_key_terms(self, query: str) -> List[str]:
        """
        Extract key terms from a query.
        
        Args:
            query: Preprocessed query string
            
        Returns:
            List of key terms
        """
        tokens = word_tokenize(query)
        
        # Filter out stop words and short terms
        key_terms = []
        for token in tokens:
            if (len(token) > 2 and 
                token.lower() not in self.stop_words and
                not token.isdigit()):
                key_terms.append(token.lower())
        
        return key_terms
    
    def lemmatize_terms(self, terms: List[str]) -> List[str]:
        """
        Lemmatize terms to their base form.
        
        Args:
            terms: List of terms
            
        Returns:
            List of lemmatized terms
        """
        lemmatized = []
        for term in terms:
            # Get the base form using WordNet
            lemma = self.lemmatizer.lemmatize(term)
            lemmatized.append(lemma)
        
        return lemmatized

class QueryExpander:
    """Handles query expansion using synonyms and related terms."""
    
    def __init__(self):
        self.domain_synonyms = self._load_domain_synonyms()
    
    def _load_domain_synonyms(self) -> Dict[str, List[str]]:
        """Load domain-specific synonyms."""
        return {
            # Medical terms
            'wound': ['injury', 'cut', 'laceration', 'abrasion', 'lesion'],
            'healing': ['recovery', 'regeneration', 'repair', 'mending'],
            'inflammatory': ['inflammation', 'swelling', 'redness', 'irritation'],
            'proliferative': ['growth', 'multiplication', 'expansion', 'development'],
            'remodeling': ['restructuring', 'reorganization', 'transformation'],
            
            # Agricultural terms
            'beekeeping': ['apiculture', 'honey farming', 'bee farming'],
            'hive': ['beehive', 'colony', 'nest', 'apiary'],
            'equipment': ['tools', 'gear', 'supplies', 'materials', 'apparatus'],
            
            # Food storage terms
            'storage': ['preservation', 'conservation', 'keeping', 'maintenance'],
            'food': ['provisions', 'supplies', 'sustenance', 'nutrition'],
            'mistakes': ['errors', 'blunders', 'faults', 'problems', 'issues'],
            
            # Environmental terms
            'carbon': ['co2', 'greenhouse gas', 'emissions', 'pollution'],
            'renewable': ['sustainable', 'green', 'clean', 'eco-friendly'],
            'energy': ['power', 'electricity', 'fuel', 'resources'],
            'emissions': ['pollution', 'discharge', 'release', 'output']
        }
    
    def expand_with_synonyms(self, terms: List[str]) -> List[str]:
        """
        Expand terms with synonyms.
        
        Args:
            terms: List of terms to expand
            
        Returns:
            List of expanded terms
        """
        expanded_terms = terms.copy()
        
        for term in terms:
            # Check domain synonyms first
            if term in self.domain_synonyms:
                expanded_terms.extend(self.domain_synonyms[term])
            
            # Use WordNet synonyms
            synsets = wordnet.synsets(term)
            for synset in synsets[:3]:  # Limit to top 3 synsets
                for lemma in synset.lemmas():
                    if lemma.name() != term and len(lemma.name()) > 2:
                        expanded_terms.append(lemma.name())
        
        # Remove duplicates while preserving order
        seen = set()
        unique_terms = []
        for term in expanded_terms:
            if term not in seen:
                seen.add(term)
                unique_terms.append(term)
        
        return unique_terms
    
    def expand_with_related_terms(self, query: str) -> List[str]:
        """
        Expand query with related terms using WordNet.
        
        Args:
            query: Original query
            
        Returns:
            List of related terms
        """
        related_terms = []
        tokens = word_tokenize(query)
        
        for token in tokens:
            if len(token) < 3:
                continue
                
            synsets = wordnet.synsets(token)
            for synset in synsets[:2]:  # Limit to top 2 synsets
                # Get hypernyms (more general terms)
                for hypernym in synset.hypernyms()[:2]:
                    for lemma in hypernym.lemmas():
                        if lemma.name() != token:
                            related_terms.append(lemma.name())
                
                # Get hyponyms (more specific terms)
                for hyponym in synset.hyponyms()[:2]:
                    for lemma in hyponym.lemmas():
                        if lemma.name() != token:
                            related_terms.append(lemma.name())
        
        return list(set(related_terms))

class QueryReformulator:
    """Handles query reformulation for better semantic understanding."""
    
    def __init__(self):
        self.question_patterns = self._load_question_patterns()
        self.reformulation_templates = self._load_reformulation_templates()
    
    def _load_question_patterns(self) -> Dict[str, List[str]]:
        """Load patterns for different question types."""
        return {
            'what': ['what is', 'what are', 'what does', 'what do', 'what causes', 'what makes'],
            'how': ['how to', 'how do', 'how does', 'how can', 'how should'],
            'why': ['why do', 'why does', 'why is', 'why are'],
            'when': ['when do', 'when does', 'when is', 'when are'],
            'where': ['where do', 'where does', 'where is', 'where are'],
            'which': ['which is', 'which are', 'which do', 'which does']
        }
    
    def _load_reformulation_templates(self) -> Dict[str, List[str]]:
        """Load reformulation templates."""
        return {
            'definition': [
                '{term} definition',
                '{term} meaning',
                '{term} explanation',
                'what is {term}',
                'define {term}'
            ],
            'process': [
                '{term} process',
                '{term} steps',
                '{term} procedure',
                'how to {term}',
                '{term} method'
            ],
            'phases': [
                '{term} phases',
                '{term} stages',
                '{term} steps',
                '{term} process phases',
                '{term} development stages'
            ],
            'equipment': [
                '{term} equipment',
                '{term} tools',
                '{term} supplies',
                '{term} materials',
                '{term} gear'
            ],
            'mistakes': [
                '{term} mistakes',
                '{term} errors',
                '{term} problems',
                '{term} issues',
                'common {term} mistakes'
            ]
        }
    
    def detect_question_type(self, query: str) -> str:
        """
        Detect the type of question being asked.
        
        Args:
            query: Query string
            
        Returns:
            Question type
        """
        query_lower = query.lower()
        
        for question_type, patterns in self.question_patterns.items():
            for pattern in patterns:
                if pattern in query_lower:
                    return question_type
        
        # Default to 'what' if no specific pattern found
        return 'what'
    
    def reformulate_query(self, query: str, key_terms: List[str]) -> List[str]:
        """
        Reformulate query using templates.
        
        Args:
            query: Original query
            key_terms: Key terms extracted from query
            
        Returns:
            List of reformulated queries
        """
        reformulations = []
        question_type = self.detect_question_type(query)
        # Filter out numeric-only or low-signal terms
        filtered_terms = [t for t in key_terms if t not in {'one','two','three','four','five','six','seven','eight','nine','ten'}]
        if not filtered_terms:
            filtered_terms = key_terms
        
        # Create reformulations based on question type and key terms
        for term in filtered_terms[:3]:  # Use top 3 sensible terms
            if question_type == 'what':
                # Definition-style reformulations
                for template in self.reformulation_templates['definition']:
                    reformulations.append(template.format(term=term))
            
            elif question_type == 'how':
                # Process-style reformulations
                for template in self.reformulation_templates['process']:
                    reformulations.append(template.format(term=term))
            
            # Add phase-specific reformulations for medical queries
            if 'phase' in query.lower() or 'phases' in query.lower():
                for template in self.reformulation_templates['phases']:
                    reformulations.append(template.format(term=term))
            
            # Add equipment-specific reformulations
            if 'equipment' in query.lower() or 'need' in query.lower():
                for template in self.reformulation_templates['equipment']:
                    reformulations.append(template.format(term=term))
            
            # Add mistake-specific reformulations
            if 'mistake' in query.lower() or 'common' in query.lower():
                for template in self.reformulation_templates['mistakes']:
                    reformulations.append(template.format(term=term))
        
        # Remove degenerate very short queries
        dedup = []
        seen = set()
        for r in reformulations:
            r_norm = r.strip().lower()
            if len(r_norm) < 12:
                continue
            if r_norm not in seen:
                seen.add(r_norm)
                dedup.append(r)
        return dedup

class DomainEnhancer:
    """Enhances queries with domain-specific knowledge."""
    
    def __init__(self):
        self.domain_knowledge = self._load_domain_knowledge()
    
    def _load_domain_knowledge(self) -> Dict[str, Dict[str, Any]]:
        """Load domain-specific knowledge."""
        return {
            'medical': {
                'wound_healing_phases': ['inflammatory', 'proliferative', 'remodeling'],
                'wound_types': ['abrasion', 'laceration', 'puncture', 'avulsion'],
                'healing_factors': ['blood supply', 'infection', 'age', 'nutrition'],
                'treatment_methods': ['cleaning', 'dressing', 'suturing', 'antibiotics']
            },
            'agricultural': {
                'beekeeping_equipment': ['hive', 'smoker', 'veil', 'gloves', 'extractor'],
                'bee_types': ['worker', 'drone', 'queen'],
                'honey_types': ['clover', 'wildflower', 'manuka', 'acacia'],
                'seasonal_tasks': ['spring inspection', 'summer harvest', 'winter preparation']
            },
            'food_storage': {
                'storage_methods': ['canning', 'freezing', 'drying', 'fermenting'],
                'common_mistakes': ['improper sealing', 'wrong temperature', 'contamination'],
                'preservation_techniques': ['vacuum sealing', 'pickling', 'smoking'],
                'food_categories': ['grains', 'vegetables', 'fruits', 'proteins']
            },
            'environmental': {
                'renewable_sources': ['solar', 'wind', 'hydroelectric', 'geothermal'],
                'carbon_reduction': ['energy efficiency', 'renewable energy', 'carbon capture'],
                'climate_actions': ['mitigation', 'adaptation', 'resilience'],
                'sustainability': ['circular economy', 'green technology', 'conservation']
            }
        }
    
    def enhance_query(self, query: str, key_terms: List[str]) -> List[str]:
        """
        Enhance query with domain-specific terms.
        
        Args:
            query: Original query
            key_terms: Key terms from query
            
        Returns:
            List of enhanced queries
        """
        enhanced_queries = []
        query_lower = query.lower()
        
        # Medical domain enhancement
        if any(term in query_lower for term in ['wound', 'healing', 'medical', 'health']):
            for phase in self.domain_knowledge['medical']['wound_healing_phases']:
                enhanced_queries.append(f"{query} {phase} phase")
                enhanced_queries.append(f"{phase} phase {query}")
        
        # Agricultural domain enhancement
        if any(term in query_lower for term in ['bee', 'hive', 'honey', 'agricultural']):
            for equipment in self.domain_knowledge['agricultural']['beekeeping_equipment']:
                enhanced_queries.append(f"{query} {equipment}")
                enhanced_queries.append(f"{equipment} {query}")
        
        # Food storage domain enhancement
        if any(term in query_lower for term in ['food', 'storage', 'preservation']):
            for method in self.domain_knowledge['food_storage']['storage_methods']:
                enhanced_queries.append(f"{query} {method}")
                enhanced_queries.append(f"{method} {query}")
        
        # Environmental domain enhancement
        if any(term in query_lower for term in ['carbon', 'energy', 'environmental', 'climate']):
            for source in self.domain_knowledge['environmental']['renewable_sources']:
                enhanced_queries.append(f"{query} {source}")
                enhanced_queries.append(f"{source} {query}")
        
        return list(set(enhanced_queries))

class QueryOptimizer:
    """Main query optimization orchestrator."""
    
    def __init__(self):
        self.preprocessor = QueryPreprocessor()
        self.expander = QueryExpander()
        self.reformulator = QueryReformulator()
        self.enhancer = DomainEnhancer()
    
    def optimize_query(self, query: str) -> QueryOptimizationResult:
        """
        Optimize a query using all available techniques.
        
        Args:
            query: Original query string
            
        Returns:
            QueryOptimizationResult with all variants
        """
        # Preprocess the query
        preprocessed_query = self.preprocessor.preprocess_query(query)
        
        # Extract key terms
        key_terms = self.preprocessor.extract_key_terms(preprocessed_query)
        lemmatized_terms = self.preprocessor.lemmatize_terms(key_terms)
        
        # Create query variants
        variants = []
        
        # Original query variant
        variants.append(QueryVariant(
            query=preprocessed_query,
            variant_type='original',
            confidence=1.0,
            description='Preprocessed original query',
            metadata={'terms': key_terms, 'lemmatized': lemmatized_terms}
        ))
        
        # Expanded query variants
        expanded_terms = self.expander.expand_with_synonyms(lemmatized_terms)
        if expanded_terms:
            expanded_query = ' '.join(expanded_terms[:5])  # Limit to 5 terms
            variants.append(QueryVariant(
                query=expanded_query,
                variant_type='expanded',
                confidence=0.8,
                description='Query expanded with synonyms',
                metadata={'original_terms': lemmatized_terms, 'expanded_terms': expanded_terms}
            ))
        
        # Reformulated query variants
        reformulations = self.reformulator.reformulate_query(preprocessed_query, key_terms)
        for i, reformulation in enumerate(reformulations[:3]):  # Limit to 3 reformulations
            variants.append(QueryVariant(
                query=reformulation,
                variant_type='reformulated',
                confidence=0.7 - (i * 0.1),  # Decreasing confidence
                description=f'Reformulated query variant {i+1}',
                metadata={'original_query': preprocessed_query, 'reformulation_type': 'template'}
            ))
        
        # Enhanced query variants
        enhancements = self.enhancer.enhance_query(preprocessed_query, key_terms)
        for i, enhancement in enumerate(enhancements[:2]):  # Limit to 2 enhancements
            variants.append(QueryVariant(
                query=enhancement,
                variant_type='enhanced',
                confidence=0.6 - (i * 0.1),  # Decreasing confidence
                description=f'Domain-enhanced query variant {i+1}',
                metadata={'original_query': preprocessed_query, 'enhancement_type': 'domain_knowledge'}
            ))
        
        # Select primary query (highest confidence)
        primary_variant = max(variants, key=lambda v: v.confidence)
        
        # Create fallback queries (all variants except primary)
        fallback_queries = [v.query for v in variants if v != primary_variant]
        
        # Create optimization metadata
        optimization_metadata = {
            'original_query': query,
            'preprocessed_query': preprocessed_query,
            'key_terms': key_terms,
            'lemmatized_terms': lemmatized_terms,
            'total_variants': len(variants),
            'expansion_terms': expanded_terms,
            'reformulations': reformulations,
            'enhancements': enhancements
        }
        
        return QueryOptimizationResult(
            original_query=query,
            variants=variants,
            primary_query=primary_variant.query,
            fallback_queries=fallback_queries,
            optimization_metadata=optimization_metadata
        )
    
    def create_multi_query_search(self, query: str) -> List[str]:
        """
        Create multiple queries for comprehensive search.
        
        Args:
            query: Original query
            
        Returns:
            List of queries to use for search
        """
        result = self.optimize_query(query)
        
        # Combine primary and fallback queries
        all_queries = [result.primary_query] + result.fallback_queries
        
        # Enhanced filtering for better quality queries
        filtered_queries = []
        for q in all_queries:
            words = q.split()
            # Filter out very short, generic, or low-quality queries
            if (len(words) > 2 and 
                not q.isdigit() and 
                not any(generic in q.lower() for generic in ['what is', 'define', 'meaning', 'explanation']) and
                len(q.strip()) >= 12):
                filtered_queries.append(q)
        
        # Remove duplicates while preserving order
        seen = set()
        unique_queries = []
        for q in filtered_queries:
            if q not in seen:
                seen.add(q)
                unique_queries.append(q)
        
        return unique_queries[:5]  # Limit to 5 queries
    
    def create_domain_enhanced_queries(self, query: str, domain: str = None) -> List[str]:
        """Create domain-specific enhanced queries."""
        enhanced_queries = []
        
        # Medical domain enhancements
        if domain == 'medical' or any(term in query.lower() for term in ['healing', 'wound', 'medical', 'health', 'treatment']):
            enhanced_queries.extend([
                f"{query} medical process",
                f"{query} treatment phases",
                f"{query} clinical stages",
                f"{query} biological process"
            ])
        
        # Agricultural domain enhancements
        elif domain == 'agricultural' or any(term in query.lower() for term in ['farming', 'agriculture', 'crop', 'plant', 'soil']):
            enhanced_queries.extend([
                f"{query} farming techniques",
                f"{query} agricultural methods",
                f"{query} crop management",
                f"{query} soil preparation"
            ])
        
        # Survival/Prepper domain enhancements
        elif domain == 'survival' or any(term in query.lower() for term in ['survival', 'emergency', 'prep', 'disaster']):
            enhanced_queries.extend([
                f"{query} emergency procedures",
                f"{query} survival techniques",
                f"{query} disaster preparation",
                f"{query} crisis management"
            ])
        
        # Food storage domain enhancements
        elif domain == 'food_storage' or any(term in query.lower() for term in ['food', 'storage', 'preserve', 'canning']):
            enhanced_queries.extend([
                f"{query} food preservation",
                f"{query} storage methods",
                f"{query} shelf life",
                f"{query} preservation techniques"
            ])
        
        return enhanced_queries
    
    def create_contextual_queries(self, query: str, context: Dict[str, Any] = None) -> List[str]:
        """Create context-aware queries based on additional information."""
        contextual_queries = []
        
        if context:
            # Add context-specific terms
            if context.get('document_type'):
                contextual_queries.append(f"{query} {context['document_type']}")
            
            if context.get('topic'):
                contextual_queries.append(f"{query} {context['topic']}")
            
            if context.get('time_period'):
                contextual_queries.append(f"{query} {context['time_period']}")
        
        return contextual_queries
    
    def create_ensemble_queries(self, query: str) -> Dict[str, List[str]]:
        """Create queries for ensemble search strategies."""
        ensemble_queries = {
            'exact_match': [query],
            'expanded': self.create_multi_query_search(query),
            'domain_enhanced': self.create_domain_enhanced_queries(query),
            'contextual': self.create_contextual_queries(query, {'document_type': 'manual', 'topic': 'survival'})
        }
        
        return ensemble_queries

def main():
    """Test the query optimization module."""
    optimizer = QueryOptimizer()
    
    test_queries = [
        "What are the three phases of wound healing?",
        "What equipment do I need to start beekeeping?",
        "What are the most common mistakes people make in food storage?",
        "carbon emissions reduction strategies",
        "renewable energy sources"
    ]
    
    print("🔍 Testing Query Optimization Module")
    print("=" * 60)
    
    for query in test_queries:
        print(f"\n📝 Original Query: '{query}'")
        
        result = optimizer.optimize_query(query)
        
        print(f"🎯 Primary Query: '{result.primary_query}'")
        print(f"📊 Total Variants: {len(result.variants)}")
        
        print("🔄 Query Variants:")
        for i, variant in enumerate(result.variants, 1):
            print(f"   {i}. [{variant.variant_type.upper()}] {variant.query}")
            print(f"      Confidence: {variant.confidence:.2f} - {variant.description}")
        
        print("🔄 Fallback Queries:")
        for i, fallback in enumerate(result.fallback_queries, 1):
            print(f"   {i}. {fallback}")
        
        print("-" * 60)

if __name__ == "__main__":
    main()
