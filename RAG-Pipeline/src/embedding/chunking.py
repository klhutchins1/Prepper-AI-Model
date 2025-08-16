"""
Text chunking module for RAG Pipeline.

This module provides functionality to split documents into semantic chunks
for optimal embedding and retrieval performance.
"""

import re
from typing import List, Dict, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class TextChunk:
    """Represents a chunk of text with metadata."""
    text: str
    start_index: int
    end_index: int
    chunk_id: str
    metadata: Dict


class TextChunker:
    """Handles text chunking with semantic awareness."""
    
    def __init__(self, config: Dict):
        """
        Initialize the text chunker.
        
        Args:
            config: Configuration dictionary with chunking parameters
        """
        self.chunk_size = config.get('chunk_size', 1000)
        self.chunk_overlap = config.get('chunk_overlap', 200)
        self.min_chunk_size = config.get('min_chunk_size', 100)
        self.max_chunk_size = config.get('max_chunk_size', 2000)
        self.separators = config.get('separators', ["\n\n", "\n", ". ", "! ", "? "])
        self.semantic_chunking = config.get('semantic_chunking', True)
        
        logger.info(f"Initialized TextChunker with chunk_size={self.chunk_size}, "
                   f"overlap={self.chunk_overlap}")
    
    def chunk_text(self, text: str, document_id: str, metadata: Optional[Dict] = None) -> List[TextChunk]:
        """
        Split text into semantic chunks.
        
        Args:
            text: Input text to chunk
            document_id: Unique identifier for the document
            metadata: Additional metadata for the chunks
            
        Returns:
            List of TextChunk objects
        """
        if not text.strip():
            return []
        
        metadata = metadata or {}
        chunks = []
        
        if self.semantic_chunking:
            chunks = self._semantic_chunking(text, document_id, metadata)
        else:
            chunks = self._simple_chunking(text, document_id, metadata)
        
        # Filter out chunks that are too small
        chunks = [chunk for chunk in chunks if len(chunk.text.strip()) >= self.min_chunk_size]
        
        logger.info(f"Created {len(chunks)} chunks for document {document_id}")
        return chunks
    
    def _semantic_chunking(self, text: str, document_id: str, metadata: Dict) -> List[TextChunk]:
        """Perform semantic chunking using natural break points."""
        chunks = []
        current_pos = 0
        chunk_id = 0
        
        # First, try to split on paragraph breaks
        paragraphs = text.split('\n\n')
        
        current_chunk = ""
        current_start = 0
        active_heading: Optional[str] = None
        
        def is_heading(paragraph: str) -> bool:
            p = paragraph.strip()
            if len(p) == 0:
                return False
            # Short lines with high uppercase ratio or known heading keywords
            upper_ratio = sum(c.isupper() for c in p if c.isalpha()) / max(1, sum(c.isalpha() for c in p))
            if len(p) <= 80 and (upper_ratio > 0.6 or re.search(r"\b(chapter|section|appendix|phase|stages?)\b", p, re.IGNORECASE)):
                return True
            # Enumerated headings like 1., I., A)
            if re.match(r"^(\d+\.|[IVXLC]+\.|[A-Z]\))\s+\S+", p):
                return True
            return False
        
        def annotate_chunk(chunk_text: str, meta: Dict) -> (str, Dict):
            meta = meta.copy()
            # Detect enumeration/list presence
            has_enum = bool(re.search(r"(^|\n)\s*(\d+\.|[ivxlc]+\.|[a-z]\)|\-)\s+", chunk_text, re.IGNORECASE))
            meta['has_enumeration'] = has_enum
            if active_heading:
                meta['heading'] = active_heading
                # Prepend heading to text to improve retrieval
                if not chunk_text.lower().startswith(active_heading.lower()):
                    chunk_text = f"{active_heading}\n\n" + chunk_text
            return chunk_text, meta
        
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            # Update active heading if this paragraph looks like a heading
            if is_heading(paragraph):
                active_heading = paragraph
                # Do not add pure heading as standalone chunk content
                current_pos += len(paragraph) + 2
                continue
            
            # If adding this paragraph would exceed chunk size, save current chunk
            if len(current_chunk) + len(paragraph) > self.chunk_size and current_chunk:
                final_text, final_meta = annotate_chunk(current_chunk.strip(), metadata)
                chunks.append(TextChunk(
                    text=final_text,
                    start_index=current_start,
                    end_index=current_pos,
                    chunk_id=f"{document_id}_chunk_{chunk_id}",
                    metadata=final_meta
                ))
                chunk_id += 1
                
                # Start new chunk with overlap
                overlap_start = max(0, len(current_chunk) - self.chunk_overlap)
                current_chunk = current_chunk[overlap_start:] + "\n\n" + paragraph
                current_start = current_pos - self.chunk_overlap
            else:
                if current_chunk:
                    current_chunk += "\n\n" + paragraph
                else:
                    current_chunk = paragraph
                    current_start = current_pos
            
            current_pos += len(paragraph) + 2  # +2 for "\n\n"
        
        # Add the last chunk
        if current_chunk.strip():
            final_text, final_meta = annotate_chunk(current_chunk.strip(), metadata)
            chunks.append(TextChunk(
                text=final_text,
                start_index=current_start,
                end_index=len(text),
                chunk_id=f"{document_id}_chunk_{chunk_id}",
                metadata=final_meta
            ))
        
        return chunks
    
    def _simple_chunking(self, text: str, document_id: str, metadata: Dict) -> List[TextChunk]:
        """Perform simple character-based chunking."""
        chunks = []
        chunk_id = 0
        
        for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
            chunk_text = text[i:i + self.chunk_size]
            
            # Try to break at a natural point
            if i + self.chunk_size < len(text):
                # Find the last occurrence of a separator in the chunk
                break_point = -1
                for separator in self.separators:
                    pos = chunk_text.rfind(separator)
                    if pos > break_point:
                        break_point = pos
                
                if break_point > 0:
                    chunk_text = chunk_text[:break_point + 1]
            
            if chunk_text.strip():
                chunks.append(TextChunk(
                    text=chunk_text.strip(),
                    start_index=i,
                    end_index=i + len(chunk_text),
                    chunk_id=f"{document_id}_chunk_{chunk_id}",
                    metadata=metadata.copy()
                ))
                chunk_id += 1
        
        return chunks
    
    def merge_small_chunks(self, chunks: List[TextChunk]) -> List[TextChunk]:
        """Merge chunks that are too small with adjacent chunks."""
        if not chunks:
            return chunks
        
        merged_chunks = []
        current_chunk = chunks[0]
        
        for next_chunk in chunks[1:]:
            combined_size = len(current_chunk.text) + len(next_chunk.text)
            
            if combined_size <= self.max_chunk_size:
                # Merge chunks
                current_chunk.text += "\n\n" + next_chunk.text
                current_chunk.end_index = next_chunk.end_index
            else:
                # Save current chunk and start new one
                merged_chunks.append(current_chunk)
                current_chunk = next_chunk
        
        merged_chunks.append(current_chunk)
        return merged_chunks
