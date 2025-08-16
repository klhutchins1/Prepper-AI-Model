"""
Embedding module for RAG Pipeline.

This module provides text embedding functionality using sentence-transformers
for converting text chunks into vector representations.
"""

from .embedding_manager import EmbeddingManager
from .chunking import TextChunker

__all__ = ['EmbeddingManager', 'TextChunker']




