"""
Vector store module for RAG Pipeline.

This module provides vector storage functionality using FAISS for efficient
similarity search and retrieval.
"""

from .faiss_store import FAISSVectorStore
from .base_store import BaseVectorStore, SearchResult

__all__ = ['FAISSVectorStore', 'BaseVectorStore', 'SearchResult']
