#!/usr/bin/env python3
"""
RAG Data Cleaner and Optimizer

This module cleans and optimizes the enhanced chunks to create truly RAG-ready documents.
It addresses the issues with poor text quality, formatting artifacts, and creates optimized
chunks for better RAG performance.
"""

import json
import re
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import hashlib

logger = logging.getLogger(__name__)


@dataclass
class CleanedChunk:
    """Represents a cleaned and optimized text chunk."""
    chunk_id: str
    text: str
    metadata: Dict[str, Any]
    quality_score: float
    content_hash: str


class RAGDataCleaner:
    """Cleans and optimizes text data for RAG systems."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize the RAG data cleaner."""
        self.config = config or {}
        
        # Text cleaning patterns
        self.cleaning_patterns = [
            # Remove excessive newlines and whitespace
            (r'\n\s*\n\s*\n+', '\n\n'),
            (r' +', ' '),
            (r'\t+', ' '),
            
            # Clean up common OCR artifacts
            (r'[^\w\s\.\,\;\:\!\?\-\(\)\[\]\{\}\"\'\`\@\#\$\%\&\*\+\=\|\~]', ''),
            
            # Fix common formatting issues
            (r'\.{2,}', '.'),
            (r'\!{2,}', '!'),
            (r'\?{2,}', '?'),
            
            # Clean up bullet points and lists
            (r'^\s*[\-\*\+]\s*', '• '),
            
            # Fix spacing around punctuation
            (r'\s+([\.\,\;\:\!\?])', r'\1'),
            (r'([\.\,\;\:\!\?])\s*([A-Z])', r'\1 \2'),
            
            # Clean up parentheses and brackets
            (r'\(\s+', '('),
            (r'\s+\)', ')'),
            (r'\[\s+', '['),
            (r'\s+\]', ']'),
        ]
        
        # Quality filters
        self.min_chunk_length = self.config.get('min_chunk_length', 50)
        self.max_chunk_length = self.config.get('max_chunk_length', 2000)
        self.min_word_count = self.config.get('min_word_count', 10)
        self.min_quality_score = self.config.get('min_quality_score', 0.3)
        
        # Content filtering
        self.exclude_patterns = [
            r'^\s*$',  # Empty lines
            r'^\s*[0-9]+\s*$',  # Just numbers
            r'^\s*[A-Z\s]+\s*$',  # ALL CAPS headers
            r'^\s*[a-z\s]+\s*$',  # all lowercase
            r'^\s*[^\w\s]+\s*$',  # Just symbols
        ]
        
        logger.info("RAG Data Cleaner initialized")
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text content."""
        if not text or not isinstance(text, str):
            return ""
        
        # Apply cleaning patterns
        cleaned = text
        for pattern, replacement in self.cleaning_patterns:
            cleaned = re.sub(pattern, replacement, cleaned, flags=re.MULTILINE)
        
        # Remove lines that match exclude patterns
        lines = cleaned.split('\n')
        filtered_lines = []
        
        for line in lines:
            line = line.strip()
            if line and not any(re.match(pattern, line) for pattern in self.exclude_patterns):
                filtered_lines.append(line)
        
        # Rejoin and final cleanup
        cleaned = '\n'.join(filtered_lines)
        cleaned = cleaned.strip()
        
        return cleaned
    
    def calculate_quality_score(self, text: str, metadata: Dict[str, Any]) -> float:
        """Calculate a quality score for the chunk."""
        if not text:
            return 0.0
        
        score = 0.0
        
        # Length score (prefer medium-length chunks)
        length = len(text)
        if self.min_chunk_length <= length <= self.max_chunk_length:
            score += 0.3
        elif length > self.max_chunk_length:
            score += 0.1  # Too long, but still usable
        
        # Word count score
        word_count = len(text.split())
        if word_count >= self.min_word_count:
            score += 0.2
        
        # Content diversity score
        unique_words = len(set(text.lower().split()))
        if word_count > 0:
            diversity = unique_words / word_count
            score += min(diversity * 0.3, 0.3)
        
        # Metadata quality score
        if metadata:
            # Check for semantic topics
            if metadata.get('semantic_topics'):
                score += 0.1
            
            # Check for entities
            if metadata.get('semantic_entities'):
                entities = metadata['semantic_entities']
                if len(entities) > 2:  # More than just common words
                    score += 0.1
            
            # Check information density
            info_density = metadata.get('information_density', 0)
            score += min(info_density * 0.2, 0.2)
        
        return min(score, 1.0)
    
    def should_include_chunk(self, text: str, metadata: Dict[str, Any]) -> bool:
        """Determine if a chunk should be included in the final dataset."""
        if not text or len(text.strip()) < self.min_chunk_length:
            return False
        
        # Check quality score
        quality_score = self.calculate_quality_score(text, metadata)
        if quality_score < self.min_quality_score:
            return False
        
        # Check for obvious low-quality content
        text_lower = text.lower()
        if any(pattern in text_lower for pattern in [
            'copyright', 'all rights reserved', 'page', 'chapter',
            'table of contents', 'index', 'bibliography'
        ]):
            return False
        
        return True
    
    def process_enhanced_chunk(self, chunk_data: Dict[str, Any]) -> Optional[CleanedChunk]:
        """Process a single enhanced chunk and return a cleaned version."""
        try:
            # Extract text and metadata
            text = chunk_data.get('text', '')
            metadata = chunk_data.get('metadata', {})
            
            # Clean the text
            cleaned_text = self.clean_text(text)
            
            if not cleaned_text:
                return None
            
            # Check if we should include this chunk
            if not self.should_include_chunk(cleaned_text, metadata):
                return None
            
            # Calculate quality score
            quality_score = self.calculate_quality_score(cleaned_text, metadata)
            
            # Create content hash
            content_hash = hashlib.md5(cleaned_text.encode()).hexdigest()
            
            # Create cleaned chunk
            chunk_id = metadata.get('chunk_id', f"cleaned_{content_hash[:8]}")
            
            return CleanedChunk(
                chunk_id=chunk_id,
                text=cleaned_text,
                metadata=metadata,
                quality_score=quality_score,
                content_hash=content_hash
            )
            
        except Exception as e:
            logger.error(f"Error processing chunk: {e}")
            return None
    
    def process_enhanced_document(self, enhanced_file_path: Path) -> List[CleanedChunk]:
        """Process all chunks in an enhanced document."""
        try:
            logger.info(f"Processing enhanced document: {enhanced_file_path.name}")
            
            # Load enhanced document
            with open(enhanced_file_path, 'r', encoding='utf-8') as f:
                enhanced_data = json.load(f)
            
            chunks = enhanced_data.get('chunks', [])
            logger.info(f"Found {len(chunks)} chunks in {enhanced_file_path.name}")
            
            # Process each chunk
            cleaned_chunks = []
            for chunk in chunks:
                cleaned_chunk = self.process_enhanced_chunk(chunk)
                if cleaned_chunk:
                    cleaned_chunks.append(cleaned_chunk)
            
            logger.info(f"Cleaned {len(cleaned_chunks)} chunks from {enhanced_file_path.name}")
            return cleaned_chunks
            
        except Exception as e:
            logger.error(f"Error processing enhanced document {enhanced_file_path}: {e}")
            return []
    
    def create_rag_ready_document(self, cleaned_chunks: List[CleanedChunk], 
                                 document_name: str) -> Dict[str, Any]:
        """Create a RAG-ready document from cleaned chunks."""
        # Sort chunks by quality score
        sorted_chunks = sorted(cleaned_chunks, key=lambda x: x.quality_score, reverse=True)
        
        # Combine text
        combined_text = "\n\n".join([chunk.text for chunk in sorted_chunks])
        
        # Create metadata
        metadata = {
            'document_name': document_name,
            'total_chunks': len(sorted_chunks),
            'avg_quality_score': sum(c.quality_score for c in sorted_chunks) / len(sorted_chunks) if sorted_chunks else 0,
            'total_length': len(combined_text),
            'chunks_metadata': [chunk.metadata for chunk in sorted_chunks]
        }
        
        return {
            'text': combined_text,
            'metadata': metadata,
            'chunks': [
                {
                    'chunk_id': chunk.chunk_id,
                    'text': chunk.text,
                    'metadata': chunk.metadata,
                    'quality_score': chunk.quality_score,
                    'content_hash': chunk.content_hash
                }
                for chunk in sorted_chunks
            ]
        }
    
    def process_all_enhanced_documents(self, enhanced_dir: Path, 
                                     output_dir: Path) -> Dict[str, Any]:
        """Process all enhanced documents and create RAG-ready versions."""
        logger.info(f"Processing all enhanced documents from: {enhanced_dir}")
        
        # Find all enhanced JSON files
        enhanced_files = list(enhanced_dir.glob("*_advanced.json"))
        logger.info(f"Found {len(enhanced_files)} enhanced documents")
        
        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Process each document
        all_results = {}
        total_chunks = 0
        total_cleaned_chunks = 0
        
        for enhanced_file in enhanced_files:
            try:
                # Extract document name
                doc_name = enhanced_file.stem.replace('_advanced', '')
                
                # Process document
                cleaned_chunks = self.process_enhanced_document(enhanced_file)
                
                if cleaned_chunks:
                    # Create RAG-ready document
                    rag_ready_doc = self.create_rag_ready_document(cleaned_chunks, doc_name)
                    
                    # Save RAG-ready document
                    output_file = output_dir / f"{doc_name}_RAG_READY.json"
                    with open(output_file, 'w', encoding='utf-8') as f:
                        json.dump(rag_ready_doc, f, indent=2, ensure_ascii=False)
                    
                    # Save individual chunks
                    chunks_dir = output_dir / f"{doc_name}_chunks"
                    chunks_dir.mkdir(exist_ok=True)
                    
                    for chunk in cleaned_chunks:
                        chunk_file = chunks_dir / f"{chunk.chunk_id}.json"
                        with open(chunk_file, 'w', encoding='utf-8') as f:
                            json.dump({
                                'chunk_id': chunk.chunk_id,
                                'text': chunk.text,
                                'metadata': chunk.metadata,
                                'quality_score': chunk.quality_score,
                                'content_hash': chunk.content_hash
                            }, f, indent=2, ensure_ascii=False)
                    
                    # Update statistics
                    all_results[doc_name] = {
                        'original_chunks': len(cleaned_chunks),
                        'cleaned_chunks': len(cleaned_chunks),
                        'avg_quality_score': rag_ready_doc['metadata']['avg_quality_score'],
                        'output_file': str(output_file),
                        'chunks_dir': str(chunks_dir)
                    }
                    
                    total_chunks += len(cleaned_chunks)
                    total_cleaned_chunks += len(cleaned_chunks)
                    
                    logger.info(f"✅ Processed {doc_name}: {len(cleaned_chunks)} chunks")
                else:
                    logger.warning(f"⚠️ No valid chunks found for {doc_name}")
                    
            except Exception as e:
                logger.error(f"❌ Error processing {enhanced_file.name}: {e}")
                continue
        
        # Create summary
        summary = {
            'total_documents_processed': len(all_results),
            'total_chunks_processed': total_chunks,
            'total_cleaned_chunks': total_cleaned_chunks,
            'cleaning_efficiency': total_cleaned_chunks / total_chunks if total_chunks > 0 else 0,
            'documents': all_results
        }
        
        # Save summary
        summary_file = output_dir / "processing_summary.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        logger.info(f"🎉 Processing complete!")
        logger.info(f"   Documents processed: {len(all_results)}")
        logger.info(f"   Total chunks: {total_chunks}")
        logger.info(f"   Cleaned chunks: {total_cleaned_chunks}")
        logger.info(f"   Efficiency: {summary['cleaning_efficiency']:.2%}")
        
        return summary





