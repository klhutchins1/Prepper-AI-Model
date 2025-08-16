"""
Re-ranking module for RAG Pipeline.

This module provides cross-encoder re-ranking functionality to refine search results
by computing more accurate relevance scores between queries and documents.
"""

from .cross_encoder_reranker import CrossEncoderReranker, RerankResult

__all__ = ['CrossEncoderReranker', 'RerankResult']
