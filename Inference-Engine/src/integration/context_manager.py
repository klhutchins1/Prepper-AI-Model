"""
Context Manager for Inference Engine.

This module provides context window optimization for limited context scenarios,
including smart truncation, prioritization, and context compression.
"""

import logging
import re
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import json


@dataclass
class ContextChunk:
    """Represents a chunk of context with metadata."""
    content: str
    importance_score: float
    source: str
    position: int
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class ContextWindow:
    """Represents an optimized context window."""
    chunks: List[ContextChunk]
    total_tokens: int
    max_tokens: int
    compression_ratio: float
    strategy_used: str


class ContextManager:
    """Manages context window optimization for limited context scenarios."""
    
    def __init__(self, max_context_length: int = 2048):
        """Initialize context manager.
        
        Args:
            max_context_length: Maximum context length in tokens
        """
        self.logger = logging.getLogger(__name__)
        self.max_context_length = max_context_length
        
        # Context optimization strategies
        self.strategies = {
            'priority': self._priority_based_optimization,
            'sliding': self._sliding_window_optimization,
            'compression': self._compression_optimization,
            'hybrid': self._hybrid_optimization
        }
        
        self.logger.info(f"Context Manager initialized with max length: {max_context_length}")
    
    def optimize_context(self, 
                        chunks: List[ContextChunk], 
                        strategy: str = 'hybrid',
                        preserve_ratio: float = 0.8) -> ContextWindow:
        """Optimize context window using specified strategy.
        
        Args:
            chunks: List of context chunks
            strategy: Optimization strategy ('priority', 'sliding', 'compression', 'hybrid')
            preserve_ratio: Ratio of original content to preserve
            
        Returns:
            Optimized ContextWindow
        """
        if not chunks:
            return ContextWindow([], 0, self.max_context_length, 1.0, 'empty')
        
        # Estimate token count
        total_tokens = self._estimate_tokens(chunks)
        
        if total_tokens <= self.max_context_length:
            return ContextWindow(
                chunks=chunks,
                total_tokens=total_tokens,
                max_tokens=self.max_context_length,
                compression_ratio=1.0,
                strategy_used='none'
            )
        
        # Apply optimization strategy
        if strategy in self.strategies:
            optimized_chunks = self.strategies[strategy](chunks, preserve_ratio)
        else:
            self.logger.warning(f"Unknown strategy: {strategy}, using hybrid")
            optimized_chunks = self.strategies['hybrid'](chunks, preserve_ratio)
        
        # Calculate final metrics
        final_tokens = self._estimate_tokens(optimized_chunks)
        compression_ratio = final_tokens / total_tokens if total_tokens > 0 else 1.0
        
        return ContextWindow(
            chunks=optimized_chunks,
            total_tokens=final_tokens,
            max_tokens=self.max_context_length,
            compression_ratio=compression_ratio,
            strategy_used=strategy
        )
    
    def _priority_based_optimization(self, 
                                   chunks: List[ContextChunk], 
                                   preserve_ratio: float) -> List[ContextChunk]:
        """Priority-based optimization: keep most important chunks."""
        # Sort by importance score
        sorted_chunks = sorted(chunks, key=lambda x: x.importance_score, reverse=True)
        
        # Calculate target tokens
        total_tokens = self._estimate_tokens(chunks)
        target_tokens = min(self.max_context_length, int(total_tokens * preserve_ratio))
        
        # Select chunks until target is reached
        selected_chunks = []
        current_tokens = 0
        
        for chunk in sorted_chunks:
            chunk_tokens = self._estimate_tokens([chunk])
            if current_tokens + chunk_tokens <= target_tokens:
                selected_chunks.append(chunk)
                current_tokens += chunk_tokens
            else:
                break
        
        # Sort back by original position
        selected_chunks.sort(key=lambda x: x.position)
        
        return selected_chunks
    
    def _sliding_window_optimization(self, 
                                   chunks: List[ContextChunk], 
                                   preserve_ratio: float) -> List[ContextChunk]:
        """Sliding window optimization: keep chunks around query position."""
        if not chunks:
            return []
        
        # Find chunks with highest importance (likely near query)
        max_importance = max(chunk.importance_score for chunk in chunks)
        center_chunks = [chunk for chunk in chunks if chunk.importance_score >= max_importance * 0.8]
        
        if not center_chunks:
            center_chunks = chunks[:len(chunks)//2]
        
        # Expand window around center
        center_indices = [chunks.index(chunk) for chunk in center_chunks]
        min_idx = min(center_indices)
        max_idx = max(center_indices)
        
        # Calculate window size
        window_size = int(len(chunks) * preserve_ratio)
        half_window = window_size // 2
        
        start_idx = max(0, min_idx - half_window)
        end_idx = min(len(chunks), max_idx + half_window + 1)
        
        return chunks[start_idx:end_idx]
    
    def _compression_optimization(self, 
                                chunks: List[ContextChunk], 
                                preserve_ratio: float) -> List[ContextChunk]:
        """Compression optimization: compress content while preserving meaning."""
        compressed_chunks = []
        
        for chunk in chunks:
            # Simple compression: remove redundant words, shorten sentences
            compressed_content = self._compress_text(chunk.content, preserve_ratio)
            
            compressed_chunk = ContextChunk(
                content=compressed_content,
                importance_score=chunk.importance_score,
                source=chunk.source,
                position=chunk.position,
                metadata=chunk.metadata
            )
            
            compressed_chunks.append(compressed_chunk)
        
        return compressed_chunks
    
    def _hybrid_optimization(self, 
                           chunks: List[ContextChunk], 
                           preserve_ratio: float) -> List[ContextChunk]:
        """Hybrid optimization: combine multiple strategies."""
        # First, apply priority-based selection
        priority_chunks = self._priority_based_optimization(chunks, preserve_ratio * 1.2)
        
        # Then apply compression if still too long
        total_tokens = self._estimate_tokens(priority_chunks)
        
        if total_tokens > self.max_context_length:
            # Apply compression to fit within limits
            compression_ratio = self.max_context_length / total_tokens
            return self._compression_optimization(priority_chunks, compression_ratio)
        
        return priority_chunks
    
    def _compress_text(self, text: str, ratio: float) -> str:
        """Compress text while preserving meaning."""
        if ratio >= 1.0:
            return text
        
        # Simple compression strategies
        sentences = re.split(r'[.!?]+', text)
        target_sentences = max(1, int(len(sentences) * ratio))
        
        # Keep most important sentences (longer ones tend to be more informative)
        sentence_scores = [(i, len(sent)) for i, sent in enumerate(sentences) if sent.strip()]
        sentence_scores.sort(key=lambda x: x[1], reverse=True)
        
        selected_indices = [idx for idx, _ in sentence_scores[:target_sentences]]
        selected_indices.sort()  # Maintain order
        
        compressed_sentences = [sentences[i] for i in selected_indices if sentences[i].strip()]
        
        return '. '.join(compressed_sentences) + '.'
    
    def _estimate_tokens(self, chunks: List[ContextChunk]) -> int:
        """Estimate token count for chunks."""
        total_chars = sum(len(chunk.content) for chunk in chunks)
        # Rough estimation: 1 token ≈ 4 characters
        return total_chars // 4
    
    def create_context_chunk(self, 
                           content: str, 
                           importance_score: float = 0.5,
                           source: str = "unknown",
                           position: int = 0,
                           metadata: Optional[Dict[str, Any]] = None) -> ContextChunk:
        """Create a context chunk with given parameters."""
        return ContextChunk(
            content=content,
            importance_score=importance_score,
            source=source,
            position=position,
            metadata=metadata or {}
        )
    
    def calculate_importance_score(self, 
                                 content: str, 
                                 query_keywords: Optional[List[str]] = None) -> float:
        """Calculate importance score for content based on query relevance."""
        if not query_keywords:
            return 0.5
        
        # Simple keyword matching
        content_lower = content.lower()
        matches = sum(1 for keyword in query_keywords if keyword.lower() in content_lower)
        
        # Normalize by content length and keyword count
        if not query_keywords:
            return 0.5
        
        score = matches / len(query_keywords)
        
        # Boost for longer content (more informative)
        length_boost = min(1.0, len(content) / 1000)
        
        return min(1.0, score + length_boost * 0.3)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about context management."""
        return {
            'max_context_length': self.max_context_length,
            'available_strategies': list(self.strategies.keys()),
            'estimated_tokens_per_char': 0.25
        }




