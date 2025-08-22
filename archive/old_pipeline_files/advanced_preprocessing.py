#!/usr/bin/env python3
"""
Advanced Preprocessing Pipeline for RAG Optimization

This module provides advanced preprocessing capabilities that go beyond basic chunking:
- Content filtering and quality assessment
- Semantic enrichment and topic modeling
- Query-aware chunking strategies
- Advanced metadata extraction
- Content deduplication and consolidation
"""

import sys
import os
import re
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Set
from dataclasses import dataclass, asdict
from collections import defaultdict, Counter
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import hashlib

# Add paths for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'Process-Books', 'src'))

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')


@dataclass
class AdvancedChunkMetadata:
    """Advanced metadata for text chunks with semantic information."""
    chunk_id: str
    document_id: str
    chunk_type: str
    start_position: int
    end_position: int
    word_count: int
    sentence_count: int
    content_score: float = 0.0
    relevance_keywords: List[str] = None
    semantic_topics: List[str] = None
    content_hash: str = ""
    duplicate_count: int = 0
    semantic_entities: List[str] = None
    readability_score: float = 0.0
    information_density: float = 0.0
    query_relevance_score: float = 0.0


@dataclass
class AdvancedChunk:
    """Advanced text chunk with comprehensive metadata and semantic information."""
    text: str
    metadata: AdvancedChunkMetadata
    context_before: str = ""
    context_after: str = ""
    related_chunks: List[str] = None
    semantic_similarity: Dict[str, float] = None


class ContentFilter:
    """Advanced content filtering and quality assessment."""
    
    def __init__(self, config: Dict = None):
        """Initialize content filter."""
        self.config = config or {}
        
        # Quality thresholds
        self.min_content_score = config.get('min_content_score', 0.3)
        self.min_word_count = config.get('min_word_count', 20)
        self.max_word_count = config.get('max_word_count', 1000)
        self.min_sentence_count = config.get('min_sentence_count', 1)
        
        # Content patterns to filter out
        self.noise_patterns = [
            r'^\s*[A-Z\s]{10,}\s*$',  # All caps text
            r'^\s*\d+\s*$',  # Just numbers
            r'^\s*[^\w\s]{3,}\s*$',  # Just symbols
            r'^\s*(page|p\.?)\s*\d+\s*$',  # Page numbers
            r'^\s*©\s*\d{4}\s*.*$',  # Copyright notices
            r'^\s*confidential\s*$',  # Confidential notices
            r'^\s*draft\s*$',  # Draft notices
            r'^\s*table\s+of\s+contents\s*$',  # TOC headers
            r'^\s*index\s*$',  # Index headers
            r'^\s*appendix\s*$',  # Appendix headers
        ]
        
        # Compile patterns
        self.compiled_patterns = [re.compile(pattern, re.IGNORECASE) for pattern in self.noise_patterns]
        
        # Initialize NLTK components
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
    def filter_content(self, text: str) -> Tuple[bool, str]:
        """
        Filter content based on quality criteria.
        
        Returns:
            Tuple of (should_keep, reason)
        """
        if not text or not text.strip():
            return False, "Empty content"
        
        # Check word count
        words = word_tokenize(text)
        if len(words) < self.min_word_count:
            return False, f"Too few words ({len(words)} < {self.min_word_count})"
        
        if len(words) > self.max_word_count:
            return False, f"Too many words ({len(words)} > {self.max_word_count})"
        
        # Check sentence count
        sentences = sent_tokenize(text)
        if len(sentences) < self.min_sentence_count:
            return False, f"Too few sentences ({len(sentences)} < {self.min_sentence_count})"
        
        # Check for noise patterns
        for pattern in self.compiled_patterns:
            if pattern.match(text.strip()):
                return False, f"Matches noise pattern: {pattern.pattern}"
        
        # Check for repetitive content
        if self._is_repetitive(text):
            return False, "Repetitive content"
        
        # Check for low information density
        info_density = self._calculate_information_density(text)
        if info_density < 0.1:
            return False, f"Low information density ({info_density:.3f})"
        
        return True, "Passed all filters"
    
    def _is_repetitive(self, text: str) -> bool:
        """Check if text is repetitive."""
        words = word_tokenize(text.lower())
        if len(words) < 10:
            return False
        
        # Check for repeated phrases
        word_pairs = [' '.join(words[i:i+2]) for i in range(len(words)-1)]
        pair_counts = Counter(word_pairs)
        
        # If any pair appears more than 3 times in a short text, it's repetitive
        max_repetitions = max(pair_counts.values()) if pair_counts else 0
        return max_repetitions > 3
    
    def _calculate_information_density(self, text: str) -> float:
        """Calculate information density of the text."""
        words = word_tokenize(text.lower())
        if not words:
            return 0.0
        
        # Count unique meaningful words
        meaningful_words = [word for word in words 
                          if word not in self.stop_words 
                          and len(word) > 3 
                          and word.isalpha()]
        
        unique_meaningful = len(set(meaningful_words))
        total_words = len(words)
        
        return unique_meaningful / total_words if total_words > 0 else 0.0


class SemanticEnricher:
    """Semantic enrichment and topic modeling."""
    
    def __init__(self, config: Dict = None):
        """Initialize semantic enricher."""
        self.config = config or {}
        
        # Topic categories
        self.topic_keywords = {
            'medical': [
                'wound', 'healing', 'infection', 'treatment', 'surgery', 'patient',
                'clinical', 'diagnosis', 'symptoms', 'medication', 'therapy',
                'injury', 'recovery', 'health', 'medical', 'doctor', 'nurse'
            ],
            'technical': [
                'procedure', 'technique', 'method', 'process', 'system',
                'equipment', 'tool', 'device', 'material', 'technology',
                'engineering', 'mechanical', 'electrical', 'software'
            ],
            'agricultural': [
                'beekeeping', 'honey', 'bees', 'hive', 'colony', 'apiary',
                'pollination', 'agriculture', 'farming', 'crops', 'soil',
                'gardening', 'plants', 'seeds', 'harvest'
            ],
            'survival': [
                'survival', 'emergency', 'preparedness', 'disaster', 'crisis',
                'safety', 'security', 'protection', 'defense', 'resilience',
                'backup', 'contingency', 'planning', 'risk'
            ],
            'environmental': [
                'environment', 'climate', 'carbon', 'emissions', 'sustainability',
                'renewable', 'energy', 'green', 'eco-friendly', 'conservation',
                'pollution', 'recycling', 'biodiversity', 'ecosystem'
            ],
            'food_storage': [
                'food', 'storage', 'preservation', 'canning', 'freezing',
                'drying', 'fermentation', 'nutrition', 'ingredients', 'cooking',
                'recipes', 'pantry', 'supplies', 'longevity'
            ]
        }
        
        # Entity patterns
        self.entity_patterns = {
            'measurements': r'\b\d+(?:\.\d+)?\s*(?:cm|mm|in|ft|m|kg|lb|g|oz|ml|l|gal|pt|qt)\b',
            'dates': r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b',
            'percentages': r'\b\d+(?:\.\d+)?%\b',
            'temperatures': r'\b\d+(?:\.\d+)?\s*(?:°C|°F|Celsius|Fahrenheit)\b',
            'chemicals': r'\b[A-Z][a-z]?\d*\b',  # Basic chemical formulas
            'urls': r'\bhttps?://[^\s]+\b',
            'emails': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        }
        
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
    
    def enrich_chunk(self, text: str, chunk_metadata: AdvancedChunkMetadata) -> AdvancedChunkMetadata:
        """Enrich chunk with semantic information."""
        
        # Extract semantic topics
        topics = self._extract_topics(text)
        chunk_metadata.semantic_topics = topics
        
        # Extract entities
        entities = self._extract_entities(text)
        chunk_metadata.semantic_entities = entities
        
        # Calculate readability score
        readability = self._calculate_readability(text)
        chunk_metadata.readability_score = readability
        
        # Calculate information density
        info_density = self._calculate_information_density(text)
        chunk_metadata.information_density = info_density
        
        # Calculate query relevance score
        query_relevance = self._calculate_query_relevance(text)
        chunk_metadata.query_relevance_score = query_relevance
        
        return chunk_metadata
    
    def _extract_topics(self, text: str) -> List[str]:
        """Extract semantic topics from text."""
        text_lower = text.lower()
        topics = []
        
        for topic, keywords in self.topic_keywords.items():
            keyword_matches = sum(1 for keyword in keywords if keyword in text_lower)
            if keyword_matches >= 2:  # At least 2 keywords to consider it a topic
                topics.append(topic)
        
        return topics
    
    def _extract_entities(self, text: str) -> List[str]:
        """Extract named entities and special patterns from text."""
        entities = []
        
        for entity_type, pattern in self.entity_patterns.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            entities.extend(matches)
        
        return entities
    
    def _calculate_readability(self, text: str) -> float:
        """Calculate Flesch Reading Ease score."""
        sentences = sent_tokenize(text)
        words = word_tokenize(text)
        syllables = self._count_syllables(text)
        
        if not sentences or not words:
            return 0.0
        
        # Flesch Reading Ease formula
        avg_sentence_length = len(words) / len(sentences)
        avg_syllables_per_word = syllables / len(words)
        
        score = 206.835 - (1.015 * avg_sentence_length) - (84.6 * avg_syllables_per_word)
        return max(0.0, min(100.0, score)) / 100.0  # Normalize to 0-1
    
    def _count_syllables(self, text: str) -> int:
        """Estimate syllable count in text."""
        words = word_tokenize(text.lower())
        total_syllables = 0
        
        for word in words:
            if word.isalpha():
                # Simple syllable estimation
                word = re.sub(r'[^a-z]', '', word)
                if not word:
                    continue
                
                # Count vowel groups
                vowels = re.findall(r'[aeiouy]+', word)
                if not vowels:
                    total_syllables += 1
                else:
                    total_syllables += len(vowels)
        
        return total_syllables
    
    def _calculate_information_density(self, text: str) -> float:
        """Calculate information density based on unique meaningful words."""
        words = word_tokenize(text.lower())
        if not words:
            return 0.0
        
        # Count unique meaningful words
        meaningful_words = [word for word in words 
                          if word not in self.stop_words 
                          and len(word) > 3 
                          and word.isalpha()]
        
        unique_meaningful = len(set(meaningful_words))
        total_words = len(words)
        
        return unique_meaningful / total_words if total_words > 0 else 0.0
    
    def _calculate_query_relevance(self, text: str) -> float:
        """Calculate potential query relevance score."""
        text_lower = text.lower()
        score = 0.0
        
        # Check for question-answer patterns
        if any(word in text_lower for word in ['what', 'how', 'why', 'when', 'where', 'which']):
            score += 0.3
        
        # Check for definition patterns
        if any(pattern in text_lower for pattern in ['is a', 'are', 'means', 'refers to', 'defined as']):
            score += 0.2
        
        # Check for list patterns
        if any(pattern in text_lower for pattern in ['•', '-', '1.', '2.', 'first', 'second', 'third']):
            score += 0.2
        
        # Check for technical terms
        technical_terms = sum(1 for topic_keywords in self.topic_keywords.values() 
                            for keyword in topic_keywords 
                            if keyword in text_lower)
        score += min(0.3, technical_terms * 0.05)
        
        return min(1.0, score)


class AdvancedChunker:
    """Advanced chunking with semantic awareness and content filtering."""
    
    def __init__(self, config: Dict = None):
        """Initialize advanced chunker."""
        self.config = config or {}
        
        # Chunking parameters
        self.min_chunk_size = config.get('min_chunk_size', 100)
        self.max_chunk_size = config.get('max_chunk_size', 800)
        self.target_chunk_size = config.get('target_chunk_size', 400)
        self.overlap_size = config.get('overlap_size', 50)
        
        # Advanced parameters
        self.enable_filtering = config.get('enable_filtering', True)
        self.enable_enrichment = config.get('enable_enrichment', True)
        self.enable_deduplication = config.get('enable_deduplication', True)
        
        # Initialize components
        self.content_filter = ContentFilter(config.get('filtering', {}))
        self.semantic_enricher = SemanticEnricher(config.get('enrichment', {}))
        
        # Deduplication tracking
        self.content_hashes: Set[str] = set()
        
    def create_advanced_chunks(self, text: str, document_id: str) -> List[AdvancedChunk]:
        """Create advanced chunks with filtering and enrichment."""
        chunks = []
        
        # Split into initial chunks
        initial_chunks = self._split_into_chunks(text)
        
        chunk_id = 0
        for i, chunk_text in enumerate(initial_chunks):
            # Filter content
            if self.enable_filtering:
                should_keep, reason = self.content_filter.filter_content(chunk_text)
                if not should_keep:
                    logger.debug(f"Filtered out chunk {i}: {reason}")
                    continue
            
            # Check for duplicates
            if self.enable_deduplication:
                content_hash = self._calculate_content_hash(chunk_text)
                if content_hash in self.content_hashes:
                    logger.debug(f"Skipping duplicate chunk {i}")
                    continue
                self.content_hashes.add(content_hash)
            
            # Create metadata
            metadata = AdvancedChunkMetadata(
                chunk_id=f"{document_id}_chunk_{chunk_id:04d}",
                document_id=document_id,
                chunk_type=self._determine_chunk_type(chunk_text),
                start_position=text.find(chunk_text),
                end_position=text.find(chunk_text) + len(chunk_text),
                word_count=len(word_tokenize(chunk_text)),
                sentence_count=len(sent_tokenize(chunk_text)),
                content_hash=content_hash if self.enable_deduplication else ""
            )
            
            # Enrich metadata
            if self.enable_enrichment:
                metadata = self.semantic_enricher.enrich_chunk(chunk_text, metadata)
            
            # Create advanced chunk
            chunk = AdvancedChunk(
                text=chunk_text,
                metadata=metadata
            )
            
            chunks.append(chunk)
            chunk_id += 1
        
        # Add context to chunks
        chunks = self._add_context_to_chunks(chunks)
        
        return chunks
    
    def _split_into_chunks(self, text: str) -> List[str]:
        """Split text into chunks using semantic boundaries."""
        chunks = []
        
        # Split by paragraphs first
        paragraphs = re.split(r'\n\s*\n', text)
        
        current_chunk = ""
        
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            
            # If adding this paragraph would exceed max size, create a chunk
            if len(current_chunk) + len(paragraph) > self.max_chunk_size and current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = paragraph
            else:
                if current_chunk:
                    current_chunk += "\n\n" + paragraph
                else:
                    current_chunk = paragraph
        
        # Add remaining content
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        # Further split large chunks
        final_chunks = []
        for chunk in chunks:
            if len(chunk) > self.max_chunk_size:
                # Split by sentences
                sentences = sent_tokenize(chunk)
                current_sentence_chunk = ""
                
                for sentence in sentences:
                    if len(current_sentence_chunk) + len(sentence) > self.max_chunk_size and current_sentence_chunk:
                        final_chunks.append(current_sentence_chunk.strip())
                        current_sentence_chunk = sentence
                    else:
                        if current_sentence_chunk:
                            current_sentence_chunk += " " + sentence
                        else:
                            current_sentence_chunk = sentence
                
                if current_sentence_chunk:
                    final_chunks.append(current_sentence_chunk.strip())
            else:
                final_chunks.append(chunk)
        
        return final_chunks
    
    def _determine_chunk_type(self, text: str) -> str:
        """Determine the type of content in the chunk."""
        text_lower = text.lower()
        
        # Check for different content types
        if re.search(r'^\s*CHAPTER\s+\d+', text, re.IGNORECASE):
            return 'chapter_header'
        elif re.search(r'^\s*\d+\.\s+', text):
            return 'numbered_list'
        elif re.search(r'^\s*[-•*]\s+', text):
            return 'bullet_list'
        elif re.search(r'^\s*\|.*\|.*\|', text):
            return 'table'
        elif any(word in text_lower for word in ['what', 'how', 'why', 'when', 'where']):
            return 'question_answer'
        elif any(word in text_lower for word in ['definition', 'means', 'refers to']):
            return 'definition'
        else:
            return 'paragraph'
    
    def _calculate_content_hash(self, text: str) -> str:
        """Calculate content hash for deduplication."""
        # Normalize text for hashing
        normalized = re.sub(r'\s+', ' ', text.lower().strip())
        return hashlib.md5(normalized.encode()).hexdigest()
    
    def _add_context_to_chunks(self, chunks: List[AdvancedChunk]) -> List[AdvancedChunk]:
        """Add context information to chunks."""
        for i, chunk in enumerate(chunks):
            # Add context from previous chunk
            if i > 0:
                prev_chunk = chunks[i-1]
                chunk.context_before = prev_chunk.text[-100:] if len(prev_chunk.text) > 100 else prev_chunk.text
            
            # Add context from next chunk
            if i < len(chunks) - 1:
                next_chunk = chunks[i+1]
                chunk.context_after = next_chunk.text[:100] if len(next_chunk.text) > 100 else next_chunk.text
        
        return chunks


class AdvancedPreprocessor:
    """Advanced preprocessing pipeline with filtering and enrichment."""
    
    def __init__(self, config: Dict = None):
        """Initialize advanced preprocessor."""
        self.config = config or {}
        self.chunker = AdvancedChunker(self.config.get('chunking', {}))
        
    def process_document(self, text: str, document_id: str) -> Dict[str, Any]:
        """Process a document with advanced preprocessing."""
        
        logger.info(f"Processing document: {document_id}")
        
        # Create advanced chunks
        chunks = self.chunker.create_advanced_chunks(text, document_id)
        
        # Calculate document statistics
        stats = self._calculate_document_stats(chunks)
        
        # Create enhanced output
        enhanced_chunks = []
        for chunk in chunks:
            enhanced_chunk = {
                'text': chunk.text,
                'metadata': asdict(chunk.metadata),
                'context_before': chunk.context_before,
                'context_after': chunk.context_after
            }
            enhanced_chunks.append(enhanced_chunk)
        
        return {
            'document_id': document_id,
            'chunks': enhanced_chunks,
            'statistics': stats,
            'processing_config': self.config
        }
    
    def _calculate_document_stats(self, chunks: List[AdvancedChunk]) -> Dict[str, Any]:
        """Calculate comprehensive statistics for the document."""
        if not chunks:
            return {
                'total_chunks': 0,
                'total_words': 0,
                'total_sentences': 0,
                'average_content_score': 0.0,
                'average_readability': 0.0,
                'average_information_density': 0.0,
                'topic_distribution': {},
                'chunk_type_distribution': {},
                'filtered_chunks': 0
            }
        
        total_words = sum(chunk.metadata.word_count for chunk in chunks)
        total_sentences = sum(chunk.metadata.sentence_count for chunk in chunks)
        avg_readability = sum(chunk.metadata.readability_score for chunk in chunks) / len(chunks)
        avg_info_density = sum(chunk.metadata.information_density for chunk in chunks) / len(chunks)
        
        # Topic distribution
        topic_counts = Counter()
        for chunk in chunks:
            for topic in chunk.metadata.semantic_topics or []:
                topic_counts[topic] += 1
        
        # Chunk type distribution
        type_counts = Counter()
        for chunk in chunks:
            type_counts[chunk.metadata.chunk_type] += 1
        
        return {
            'total_chunks': len(chunks),
            'total_words': total_words,
            'total_sentences': total_sentences,
            'average_readability': avg_readability,
            'average_information_density': avg_info_density,
            'topic_distribution': dict(topic_counts),
            'chunk_type_distribution': dict(type_counts),
            'average_chunk_size': total_words / len(chunks) if chunks else 0
        }
    
    def save_enhanced_document(self, processed_data: Dict[str, Any], 
                             output_path: Path) -> None:
        """Save advanced document with all metadata."""
        
        # Save main processed file
        processed_file = output_path / f"{processed_data['document_id']}_advanced.json"
        with open(processed_file, 'w', encoding='utf-8') as f:
            json.dump(processed_data, f, indent=2, ensure_ascii=False)
        
        # Save individual chunks for RAG
        chunks_dir = output_path / f"{processed_data['document_id']}_chunks"
        chunks_dir.mkdir(exist_ok=True)
        
        for chunk in processed_data['chunks']:
            chunk_file = chunks_dir / f"{chunk['metadata']['chunk_id']}.json"
            with open(chunk_file, 'w', encoding='utf-8') as f:
                json.dump(chunk, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved advanced document to {processed_file}")
        logger.info(f"Saved {len(processed_data['chunks'])} chunks to {chunks_dir}")


def main():
    """Main function for testing advanced preprocessing."""
    
    # Test configuration
    config = {
        'chunking': {
            'min_chunk_size': 100,
            'max_chunk_size': 800,
            'target_chunk_size': 400,
            'overlap_size': 50,
            'enable_filtering': True,
            'enable_enrichment': True,
            'enable_deduplication': True
        },
        'filtering': {
            'min_content_score': 0.3,
            'min_word_count': 20,
            'max_word_count': 1000,
            'min_sentence_count': 1
        },
        'enrichment': {
            'enable_topic_extraction': True,
            'enable_entity_extraction': True,
            'enable_readability_scoring': True
        }
    }
    
    # Initialize preprocessor
    preprocessor = AdvancedPreprocessor(config)
    
    # Test with a sample document
    test_text = """
    CHAPTER 1: WOUND HEALING
    
    Wound healing is a complex biological process that involves several distinct phases.
    
    The inflammatory phase begins immediately after injury and lasts for several days.
    During this phase, the body responds to tissue damage by:
    • Activating the immune system
    • Removing debris and bacteria
    • Preparing the wound for repair
    
    The proliferative phase follows and involves:
    • Formation of new blood vessels
    • Production of collagen
    • Wound contraction
    
    Finally, the remodeling phase occurs over months to years and involves:
    • Collagen reorganization
    • Scar maturation
    • Tissue strengthening
    """
    
    # Process the document
    result = preprocessor.process_document(test_text, "test_document")
    
    # Print results
    print("Advanced Preprocessing Results:")
    print("=" * 60)
    print(f"Document ID: {result['document_id']}")
    print(f"Total chunks: {result['statistics']['total_chunks']}")
    print(f"Average readability: {result['statistics']['average_readability']:.3f}")
    print(f"Average information density: {result['statistics']['average_information_density']:.3f}")
    print(f"Topic distribution: {result['statistics']['topic_distribution']}")
    print(f"Chunk types: {result['statistics']['chunk_type_distribution']}")
    
    print("\nChunks:")
    for i, chunk in enumerate(result['chunks']):
        print(f"\nChunk {i+1}:")
        print(f"  Type: {chunk['metadata']['chunk_type']}")
        print(f"  Readability: {chunk['metadata']['readability_score']:.3f}")
        print(f"  Info density: {chunk['metadata']['information_density']:.3f}")
        print(f"  Topics: {chunk['metadata']['semantic_topics']}")
        print(f"  Text: {chunk['text'][:100]}...")


if __name__ == "__main__":
    main()
