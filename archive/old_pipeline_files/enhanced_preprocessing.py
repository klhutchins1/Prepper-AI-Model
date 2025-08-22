#!/usr/bin/env python3
"""
Enhanced Preprocessing Pipeline for RAG Optimization

This module provides enhanced preprocessing capabilities specifically designed
to improve RAG retrieval quality by:
- Implementing semantic chunking with proper boundaries
- Preserving document structure and context
- Adding content categorization and metadata
- Optimizing chunk sizes for better retrieval
- Adding content quality scoring
"""

import sys
import os
import re
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from collections import defaultdict
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords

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


@dataclass
class ChunkMetadata:
    """Metadata for a text chunk."""
    chunk_id: str
    document_id: str
    chunk_type: str  # 'paragraph', 'section', 'chapter', 'list', 'table'
    start_position: int
    end_position: int
    word_count: int
    sentence_count: int
    heading_level: Optional[int] = None
    parent_section: Optional[str] = None
    content_score: float = 0.0
    relevance_keywords: List[str] = None
    semantic_topics: List[str] = None


@dataclass
class EnhancedChunk:
    """Enhanced text chunk with metadata and context."""
    text: str
    metadata: ChunkMetadata
    context_before: str = ""
    context_after: str = ""
    related_chunks: List[str] = None


class SemanticChunker:
    """Advanced semantic chunking with context preservation."""
    
    def __init__(self, config: Dict = None):
        """Initialize semantic chunker."""
        self.config = config or {}
        
        # Chunking parameters
        self.min_chunk_size = config.get('min_chunk_size', 100)
        self.max_chunk_size = config.get('max_chunk_size', 1000)
        self.target_chunk_size = config.get('target_chunk_size', 500)
        self.overlap_size = config.get('overlap_size', 50)
        
        # Semantic parameters
        self.preserve_sentences = config.get('preserve_sentences', True)
        self.preserve_paragraphs = config.get('preserve_paragraphs', True)
        self.detect_sections = config.get('detect_sections', True)
        self.detect_lists = config.get('detect_lists', True)
        
        # Initialize patterns
        self._initialize_patterns()
        
    def _initialize_patterns(self):
        """Initialize regex patterns for content detection."""
        
        # Section/heading patterns
        self.section_patterns = [
            r'^CHAPTER\s+\d+[:\s]*(.+)$',
            r'^Section\s+\d+[:\s]*(.+)$',
            r'^(\d+\.\d+)\s+(.+)$',
            r'^(\d+\.)\s+(.+)$',
            r'^([A-Z][A-Z\s]+)$',
            r'^([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)$'
        ]
        
        # List patterns
        self.list_patterns = [
            r'^[\s]*[-•*]\s+(.+)$',
            r'^[\s]*\d+\.\s+(.+)$',
            r'^[\s]*[a-z]\)\s+(.+)$'
        ]
        
        # Table patterns
        self.table_patterns = [
            r'^\s*\|.*\|.*\|.*\|$',
            r'^\s*[-=]{3,}$',
            r'^\s*Table\s+\d+[:\s]*(.+)$'
        ]
        
        # Stop words for relevance scoring
        self.stop_words = set(stopwords.words('english'))
        
    def detect_content_structure(self, text: str) -> List[Dict]:
        """Detect the structure of the document content."""
        lines = text.split('\n')
        structure = []
        
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
                
            # Detect sections/headings
            for pattern in self.section_patterns:
                match = re.match(pattern, line, re.IGNORECASE)
                if match:
                    structure.append({
                        'type': 'section',
                        'level': self._get_heading_level(line),
                        'text': line,
                        'line_number': i,
                        'content': match.group(1) if len(match.groups()) > 0 else line
                    })
                    break
            
            # Detect lists
            for pattern in self.list_patterns:
                if re.match(pattern, line):
                    structure.append({
                        'type': 'list_item',
                        'text': line,
                        'line_number': i
                    })
                    break
            
            # Detect tables
            for pattern in self.table_patterns:
                if re.match(pattern, line):
                    structure.append({
                        'type': 'table',
                        'text': line,
                        'line_number': i
                    })
                    break
        
        return structure
    
    def _get_heading_level(self, heading: str) -> int:
        """Determine the heading level based on formatting."""
        if re.match(r'^CHAPTER\s+\d+', heading, re.IGNORECASE):
            return 1
        elif re.match(r'^Section\s+\d+', heading, re.IGNORECASE):
            return 2
        elif re.match(r'^\d+\.\d+', heading):
            return 3
        elif re.match(r'^\d+\.', heading):
            return 2
        elif heading.isupper():
            return 2
        else:
            return 3
    
    def create_semantic_chunks(self, text: str, document_id: str) -> List[EnhancedChunk]:
        """Create semantic chunks with proper boundaries and context."""
        chunks = []
        
        # Detect document structure
        structure = self.detect_content_structure(text)
        
        # Split into paragraphs first
        paragraphs = self._split_paragraphs(text)
        
        current_position = 0
        chunk_id = 0
        
        for i, paragraph in enumerate(paragraphs):
            if not paragraph.strip():
                current_position += len(paragraph) + 1
                continue
            
            # Check if paragraph is too large and needs splitting
            if len(paragraph) > self.max_chunk_size:
                # Split large paragraphs into sentences
                sentences = sent_tokenize(paragraph)
                current_chunk = ""
                
                for sentence in sentences:
                    if len(current_chunk) + len(sentence) > self.max_chunk_size:
                        if current_chunk:
                            # Create chunk from current content
                            chunk = self._create_chunk(
                                current_chunk.strip(),
                                document_id,
                                chunk_id,
                                current_position,
                                current_position + len(current_chunk),
                                structure,
                                i
                            )
                            chunks.append(chunk)
                            chunk_id += 1
                            
                        current_chunk = sentence
                        current_position += len(current_chunk)
                    else:
                        current_chunk += " " + sentence if current_chunk else sentence
                
                # Add remaining content
                if current_chunk:
                    chunk = self._create_chunk(
                        current_chunk.strip(),
                        document_id,
                        chunk_id,
                        current_position,
                        current_position + len(current_chunk),
                        structure,
                        i
                    )
                    chunks.append(chunk)
                    chunk_id += 1
                    current_position += len(current_chunk)
            else:
                # Create chunk from entire paragraph
                chunk = self._create_chunk(
                    paragraph,
                    document_id,
                    chunk_id,
                    current_position,
                    current_position + len(paragraph),
                    structure,
                    i
                )
                chunks.append(chunk)
                chunk_id += 1
                current_position += len(paragraph)
            
            current_position += 1  # Account for newline
        
        # Add context to chunks
        chunks = self._add_context_to_chunks(chunks, paragraphs)
        
        return chunks
    
    def _split_paragraphs(self, text: str) -> List[str]:
        """Split text into paragraphs while preserving structure."""
        # Split on double newlines first
        paragraphs = re.split(r'\n\s*\n', text)
        
        # Clean up paragraphs
        cleaned_paragraphs = []
        for para in paragraphs:
            para = para.strip()
            if para:
                # Normalize whitespace within paragraph
                para = re.sub(r'\s+', ' ', para)
                cleaned_paragraphs.append(para)
        
        return cleaned_paragraphs
    
    def _create_chunk(self, text: str, document_id: str, chunk_id: int, 
                     start_pos: int, end_pos: int, structure: List[Dict], 
                     paragraph_index: int) -> EnhancedChunk:
        """Create an enhanced chunk with metadata."""
        
        # Determine chunk type
        chunk_type = self._determine_chunk_type(text, structure, paragraph_index)
        
        # Calculate content metrics
        word_count = len(word_tokenize(text))
        sentence_count = len(sent_tokenize(text))
        
        # Calculate content score
        content_score = self._calculate_content_score(text)
        
        # Extract relevance keywords
        relevance_keywords = self._extract_relevance_keywords(text)
        
        # Create metadata
        metadata = ChunkMetadata(
            chunk_id=f"{document_id}_chunk_{chunk_id:04d}",
            document_id=document_id,
            chunk_type=chunk_type,
            start_position=start_pos,
            end_position=end_pos,
            word_count=word_count,
            sentence_count=sentence_count,
            content_score=content_score,
            relevance_keywords=relevance_keywords,
            semantic_topics=self._extract_semantic_topics(text)
        )
        
        return EnhancedChunk(
            text=text,
            metadata=metadata
        )
    
    def _determine_chunk_type(self, text: str, structure: List[Dict], 
                            paragraph_index: int) -> str:
        """Determine the type of content in the chunk."""
        
        # Check if it's a heading/section
        for item in structure:
            if item['text'] in text:
                return item['type']
        
        # Check for list patterns
        lines = text.split('\n')
        list_count = 0
        for line in lines:
            for pattern in self.list_patterns:
                if re.match(pattern, line):
                    list_count += 1
                    break
        
        if list_count > 0 and list_count >= len(lines) * 0.5:
            return 'list'
        
        # Check for table patterns
        for line in lines:
            for pattern in self.table_patterns:
                if re.match(pattern, line):
                    return 'table'
        
        return 'paragraph'
    
    def _calculate_content_score(self, text: str) -> float:
        """Calculate a quality score for the content."""
        if not text.strip():
            return 0.0
        
        score = 0.0
        
        # Length score (prefer medium-length chunks)
        length = len(text)
        if self.min_chunk_size <= length <= self.max_chunk_size:
            score += 0.3
        elif length < self.min_chunk_size:
            score += 0.1
        else:
            score += 0.2
        
        # Sentence completeness score
        sentences = sent_tokenize(text)
        complete_sentences = sum(1 for s in sentences if s.strip().endswith(('.', '!', '?')))
        if sentences:
            score += 0.3 * (complete_sentences / len(sentences))
        
        # Content richness score (unique words)
        words = word_tokenize(text.lower())
        unique_words = set(words) - self.stop_words
        if words:
            score += 0.2 * (len(unique_words) / len(words))
        
        # Structure score (presence of headings, lists, etc.)
        if any(pattern in text for pattern in ['CHAPTER', 'Section', '•', '-', '|']):
            score += 0.2
        
        return min(score, 1.0)
    
    def _extract_relevance_keywords(self, text: str) -> List[str]:
        """Extract relevant keywords from the text."""
        words = word_tokenize(text.lower())
        
        # Remove stop words and short words
        keywords = [word for word in words 
                   if word not in self.stop_words 
                   and len(word) > 3 
                   and word.isalpha()]
        
        # Count frequency and return top keywords
        word_freq = defaultdict(int)
        for word in keywords:
            word_freq[word] += 1
        
        # Return top 10 keywords
        sorted_keywords = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        return [word for word, freq in sorted_keywords[:10]]
    
    def _extract_semantic_topics(self, text: str) -> List[str]:
        """Extract semantic topics from the text."""
        # Simple topic extraction based on common medical/technical terms
        topics = []
        
        # Medical terms
        medical_terms = ['wound', 'healing', 'infection', 'treatment', 'surgery', 
                        'patient', 'clinical', 'diagnosis', 'symptoms']
        
        # Technical terms
        technical_terms = ['procedure', 'technique', 'method', 'process', 'system',
                          'equipment', 'tool', 'device', 'material']
        
        text_lower = text.lower()
        
        for term in medical_terms:
            if term in text_lower:
                topics.append('medical')
                break
        
        for term in technical_terms:
            if term in text_lower:
                topics.append('technical')
                break
        
        return topics
    
    def _add_context_to_chunks(self, chunks: List[EnhancedChunk], 
                              paragraphs: List[str]) -> List[EnhancedChunk]:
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


class EnhancedPreprocessor:
    """Enhanced preprocessing pipeline for RAG optimization."""
    
    def __init__(self, config: Dict = None):
        """Initialize enhanced preprocessor."""
        self.config = config or {}
        self.chunker = SemanticChunker(self.config.get('chunking', {}))
        
    def process_document(self, text: str, document_id: str) -> Dict[str, Any]:
        """Process a document with enhanced preprocessing."""
        
        logger.info(f"Processing document: {document_id}")
        
        # Create semantic chunks
        chunks = self.chunker.create_semantic_chunks(text, document_id)
        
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
    
    def _calculate_document_stats(self, chunks: List[EnhancedChunk]) -> Dict[str, Any]:
        """Calculate statistics for the document."""
        total_words = sum(chunk.metadata.word_count for chunk in chunks)
        total_sentences = sum(chunk.metadata.sentence_count for chunk in chunks)
        avg_content_score = sum(chunk.metadata.content_score for chunk in chunks) / len(chunks) if chunks else 0
        
        chunk_types = defaultdict(int)
        for chunk in chunks:
            chunk_types[chunk.metadata.chunk_type] += 1
        
        return {
            'total_chunks': len(chunks),
            'total_words': total_words,
            'total_sentences': total_sentences,
            'average_content_score': avg_content_score,
            'chunk_type_distribution': dict(chunk_types),
            'average_chunk_size': total_words / len(chunks) if chunks else 0
        }
    
    def save_enhanced_document(self, processed_data: Dict[str, Any], 
                             output_path: Path) -> None:
        """Save enhanced document with all metadata."""
        
        # Save main processed file
        processed_file = output_path / f"{processed_data['document_id']}_enhanced.json"
        with open(processed_file, 'w', encoding='utf-8') as f:
            json.dump(processed_data, f, indent=2, ensure_ascii=False)
        
        # Save individual chunks for RAG
        chunks_dir = output_path / f"{processed_data['document_id']}_chunks"
        chunks_dir.mkdir(exist_ok=True)
        
        for chunk in processed_data['chunks']:
            chunk_file = chunks_dir / f"{chunk['metadata']['chunk_id']}.json"
            with open(chunk_file, 'w', encoding='utf-8') as f:
                json.dump(chunk, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved enhanced document to {processed_file}")
        logger.info(f"Saved {len(processed_data['chunks'])} chunks to {chunks_dir}")


def main():
    """Main function for testing enhanced preprocessing."""
    
    # Test configuration
    config = {
        'chunking': {
            'min_chunk_size': 100,
            'max_chunk_size': 800,
            'target_chunk_size': 400,
            'overlap_size': 50,
            'preserve_sentences': True,
            'preserve_paragraphs': True,
            'detect_sections': True,
            'detect_lists': True
        }
    }
    
    # Initialize preprocessor
    preprocessor = EnhancedPreprocessor(config)
    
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
    print("Enhanced Preprocessing Results:")
    print("=" * 50)
    print(f"Document ID: {result['document_id']}")
    print(f"Total chunks: {result['statistics']['total_chunks']}")
    print(f"Average content score: {result['statistics']['average_content_score']:.3f}")
    print(f"Chunk types: {result['statistics']['chunk_type_distribution']}")
    
    print("\nChunks:")
    for i, chunk in enumerate(result['chunks']):
        print(f"\nChunk {i+1}:")
        print(f"  Type: {chunk['metadata']['chunk_type']}")
        print(f"  Score: {chunk['metadata']['content_score']:.3f}")
        print(f"  Text: {chunk['text'][:100]}...")
        print(f"  Keywords: {chunk['metadata']['relevance_keywords'][:5]}")


if __name__ == "__main__":
    main()

