"""
Hybrid Retrieval Implementation.

This module provides hybrid retrieval that combines dense retrieval (FAISS)
and sparse retrieval (BM25) for improved search results.
"""

import logging
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass
import numpy as np
from collections import defaultdict

from .bm25_retriever import BM25Retriever, BM25SearchResult
from vectorstore.base_store import SearchResult

logger = logging.getLogger(__name__)


@dataclass
class HybridSearchResult:
    """Result from hybrid search combining dense and sparse retrieval."""
    chunk_id: str
    text: str
    dense_score: float
    sparse_score: float
    combined_score: float
    metadata: Dict[str, Any]
    rank: int
    retrieval_method: str  # 'dense', 'sparse', or 'hybrid'


class HybridRetriever:
    """
    Hybrid retrieval system that combines dense and sparse retrieval.
    
    This retriever combines the semantic understanding of dense retrieval
    with the keyword matching capabilities of sparse retrieval (BM25)
    for improved search results.
    """
    
    def __init__(self, config: Dict, dense_retriever, sparse_retriever: BM25Retriever):
        """
        Initialize hybrid retriever.
        
        Args:
            config: Configuration dictionary
            dense_retriever: Dense retriever (FAISS-based)
            sparse_retriever: Sparse retriever (BM25-based)
        """
        self.config = config
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        
        # Hybrid search configuration
        self.hybrid_config = config.get('hybrid', {})
        self.dense_weight = self.hybrid_config.get('dense_weight', 0.7)
        self.sparse_weight = self.hybrid_config.get('sparse_weight', 0.3)
        self.fusion_method = self.hybrid_config.get('fusion_method', 'weighted_sum')  # 'weighted_sum', 'reciprocal_rank', 'rrf'
        self.rrf_k = self.hybrid_config.get('rrf_k', 60)  # Reciprocal rank fusion parameter
        
        # Ensure weights sum to 1
        total_weight = self.dense_weight + self.sparse_weight
        if total_weight != 1.0:
            self.dense_weight /= total_weight
            self.sparse_weight /= total_weight
        
        logger.info(f"Initialized hybrid retriever with dense_weight={self.dense_weight}, "
                   f"sparse_weight={self.sparse_weight}, fusion_method={self.fusion_method}")
    
    def search(self, query: str, top_k: int = 5, score_threshold: Optional[float] = None) -> List[HybridSearchResult]:
        """
        Perform hybrid search combining dense and sparse retrieval.
        
        Args:
            query: Search query string
            top_k: Number of top results to return
            score_threshold: Minimum combined score threshold (optional)
            
        Returns:
            List of HybridSearchResult objects
        """
        # Get results from both retrievers
        dense_results = self._get_dense_results(query, top_k * 2)  # Get more for better fusion
        sparse_results = self._get_sparse_results(query, top_k * 2)
        
        if not dense_results and not sparse_results:
            logger.warning("No results from either dense or sparse retrieval")
            return []
        
        # Combine results based on fusion method
        if self.fusion_method == 'weighted_sum':
            combined_results = self._weighted_sum_fusion(dense_results, sparse_results, top_k)
        elif self.fusion_method == 'reciprocal_rank':
            combined_results = self._reciprocal_rank_fusion(dense_results, sparse_results, top_k)
        elif self.fusion_method == 'rrf':
            combined_results = self._rrf_fusion(dense_results, sparse_results, top_k)
        else:
            logger.error(f"Unknown fusion method: {self.fusion_method}")
            return []
        
        # Apply score threshold if specified
        if score_threshold is not None:
            combined_results = [r for r in combined_results if r.combined_score >= score_threshold]
        
        # Sort by combined score and limit to top_k
        combined_results.sort(key=lambda x: x.combined_score, reverse=True)
        combined_results = combined_results[:top_k]
        
        # Update ranks
        for i, result in enumerate(combined_results):
            result.rank = i + 1
        
        logger.info(f"Hybrid search returned {len(combined_results)} results for query: '{query}'")
        return combined_results
    
    def _get_dense_results(self, query: str, top_k: int) -> List[SearchResult]:
        """Get results from dense retriever."""
        try:
            # Generate query embedding
            query_embedding = self.dense_retriever.embedding_manager.generate_embeddings([query])[0]
            
            # Search vector store
            results = self.dense_retriever.vector_store.search(
                query_embedding, 
                top_k=top_k,
                score_threshold=None  # Don't apply threshold here, let hybrid handle it
            )
            return results
        except Exception as e:
            logger.error(f"Error in dense retrieval: {e}")
            return []
    
    def _get_sparse_results(self, query: str, top_k: int) -> List[BM25SearchResult]:
        """Get results from sparse retriever."""
        try:
            results = self.sparse_retriever.search(
                query, 
                top_k=top_k,
                score_threshold=None  # Don't apply threshold here, let hybrid handle it
            )
            return results
        except Exception as e:
            logger.error(f"Error in sparse retrieval: {e}")
            return []
    
    def _weighted_sum_fusion(self, dense_results: List[SearchResult], 
                           sparse_results: List[BM25SearchResult], 
                           top_k: int) -> List[HybridSearchResult]:
        """
        Combine results using weighted sum fusion.
        
        This method normalizes scores from both retrievers and combines them
        using weighted averaging.
        """
        # Create mapping of chunk_id to results
        dense_map = {r.chunk_id: r for r in dense_results}
        sparse_map = {r.chunk_id: r for r in sparse_results}
        
        # Get all unique chunk IDs
        all_chunk_ids = set(dense_map.keys()) | set(sparse_map.keys())
        
        # Normalize scores for both retrievers
        dense_scores = [r.score for r in dense_results] if dense_results else [0]
        sparse_scores = [r.score for r in sparse_results] if sparse_results else [0]
        
        dense_min, dense_max = min(dense_scores), max(dense_scores)
        sparse_min, sparse_max = min(sparse_scores), max(sparse_scores)
        
        # Avoid division by zero
        dense_range = dense_max - dense_min if dense_max != dense_min else 1
        sparse_range = sparse_max - sparse_min if sparse_max != sparse_min else 1
        
        combined_results = []
        
        for chunk_id in all_chunk_ids:
            # Get normalized scores
            dense_score = 0
            sparse_score = 0
            
            if chunk_id in dense_map:
                dense_result = dense_map[chunk_id]
                dense_score = (dense_result.score - dense_min) / dense_range
                text = dense_result.text
                metadata = dense_result.metadata
            else:
                text = sparse_map[chunk_id].text
                metadata = sparse_map[chunk_id].metadata
            
            if chunk_id in sparse_map:
                sparse_result = sparse_map[chunk_id]
                sparse_score = (sparse_result.score - sparse_min) / sparse_range
            
            # Calculate combined score
            combined_score = (self.dense_weight * dense_score + 
                            self.sparse_weight * sparse_score)
            
            # Determine retrieval method
            if chunk_id in dense_map and chunk_id in sparse_map:
                retrieval_method = 'hybrid'
            elif chunk_id in dense_map:
                retrieval_method = 'dense'
            else:
                retrieval_method = 'sparse'
            
            result = HybridSearchResult(
                chunk_id=chunk_id,
                text=text,
                dense_score=dense_score,
                sparse_score=sparse_score,
                combined_score=combined_score,
                metadata=metadata,
                rank=0,  # Will be set later
                retrieval_method=retrieval_method
            )
            combined_results.append(result)
        
        return combined_results
    
    def _reciprocal_rank_fusion(self, dense_results: List[SearchResult], 
                              sparse_results: List[BM25SearchResult], 
                              top_k: int) -> List[HybridSearchResult]:
        """
        Combine results using reciprocal rank fusion.
        
        This method combines results based on their ranks in each retriever,
        giving higher weight to documents that appear in both retrievers.
        """
        # Create rank mappings
        dense_ranks = {r.chunk_id: i + 1 for i, r in enumerate(dense_results)}
        sparse_ranks = {r.chunk_id: i + 1 for i, r in enumerate(sparse_results)}
        
        # Get all unique chunk IDs
        all_chunk_ids = set(dense_ranks.keys()) | set(sparse_ranks.keys())
        
        # Create mapping for text and metadata
        dense_map = {r.chunk_id: r for r in dense_results}
        sparse_map = {r.chunk_id: r for r in sparse_results}
        
        combined_results = []
        
        for chunk_id in all_chunk_ids:
            # Calculate reciprocal rank fusion score
            dense_rank = dense_ranks.get(chunk_id, float('inf'))
            sparse_rank = sparse_ranks.get(chunk_id, float('inf'))
            
            # Reciprocal rank fusion formula: 1/(k + rank)
            dense_rrf = 1 / (self.rrf_k + dense_rank)
            sparse_rrf = 1 / (self.rrf_k + sparse_rank)
            
            combined_score = dense_rrf + sparse_rrf
            
            # Get text and metadata
            if chunk_id in dense_map:
                text = dense_map[chunk_id].text
                metadata = dense_map[chunk_id].metadata
                dense_score = dense_map[chunk_id].score
            else:
                text = sparse_map[chunk_id].text
                metadata = sparse_map[chunk_id].metadata
                dense_score = 0
            
            if chunk_id in sparse_map:
                sparse_score = sparse_map[chunk_id].score
            else:
                sparse_score = 0
            
            # Determine retrieval method
            if chunk_id in dense_ranks and chunk_id in sparse_ranks:
                retrieval_method = 'hybrid'
            elif chunk_id in dense_ranks:
                retrieval_method = 'dense'
            else:
                retrieval_method = 'sparse'
            
            result = HybridSearchResult(
                chunk_id=chunk_id,
                text=text,
                dense_score=dense_score,
                sparse_score=sparse_score,
                combined_score=combined_score,
                metadata=metadata,
                rank=0,  # Will be set later
                retrieval_method=retrieval_method
            )
            combined_results.append(result)
        
        return combined_results
    
    def _rrf_fusion(self, dense_results: List[SearchResult], 
                   sparse_results: List[BM25SearchResult], 
                   top_k: int) -> List[HybridSearchResult]:
        """
        Combine results using Reciprocal Rank Fusion (RRF).
        
        This is the same as reciprocal_rank_fusion but with a different name
        for clarity. RRF is a popular method for combining multiple ranked lists.
        """
        return self._reciprocal_rank_fusion(dense_results, sparse_results, top_k)
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the hybrid retriever.
        
        Returns:
            Dictionary containing hybrid retriever statistics
        """
        # Get sparse stats directly
        sparse_stats = self.sparse_retriever.get_stats()
        
        # Get basic dense stats without calling the full pipeline
        dense_stats = {
            'num_documents': self.dense_retriever.vector_store.get_stats().get('num_documents', 0),
            'embedding_dimension': self.dense_retriever.embedding_manager.get_embedding_dimension()
        }
        
        return {
            'hybrid_config': {
                'dense_weight': self.dense_weight,
                'sparse_weight': self.sparse_weight,
                'fusion_method': self.fusion_method,
                'rrf_k': self.rrf_k
            },
            'dense_stats': dense_stats,
            'sparse_stats': sparse_stats
        }
    
    def update_weights(self, dense_weight: float, sparse_weight: float) -> None:
        """
        Update the weights for hybrid fusion.
        
        Args:
            dense_weight: New weight for dense retrieval (0-1)
            sparse_weight: New weight for sparse retrieval (0-1)
        """
        total_weight = dense_weight + sparse_weight
        if total_weight != 1.0:
            dense_weight /= total_weight
            sparse_weight /= total_weight
        
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        
        logger.info(f"Updated hybrid weights: dense={self.dense_weight}, sparse={self.sparse_weight}")
    
    def set_fusion_method(self, method: str) -> None:
        """
        Set the fusion method for combining results.
        
        Args:
            method: Fusion method ('weighted_sum', 'reciprocal_rank', 'rrf')
        """
        valid_methods = ['weighted_sum', 'reciprocal_rank', 'rrf']
        if method not in valid_methods:
            logger.error(f"Invalid fusion method: {method}. Valid methods: {valid_methods}")
            return
        
        self.fusion_method = method
        logger.info(f"Set fusion method to: {method}")
