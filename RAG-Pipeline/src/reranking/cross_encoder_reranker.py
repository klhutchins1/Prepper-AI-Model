"""
Cross-Encoder Re-ranker for RAG Pipeline.

This module provides cross-encoder re-ranking functionality to refine search results
by computing more accurate relevance scores between queries and documents.
"""

import json
import logging
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass
from sentence_transformers import CrossEncoder
from tqdm import tqdm

logger = logging.getLogger(__name__)


@dataclass
class RerankResult:
    """Result from cross-encoder re-ranking."""
    document_id: str
    content: str
    original_score: float
    rerank_score: float
    rank: int
    metadata: Optional[Dict[str, Any]] = None


class CrossEncoderReranker:
    """
    Cross-encoder re-ranker for refining search results.
    
    Cross-encoders compute relevance scores between query-document pairs
    more accurately than bi-encoders by jointly encoding the query and document.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the cross-encoder re-ranker.
        
        Args:
            config: Configuration dictionary containing reranking parameters
        """
        self.config = config.get('reranking', {})
        self.enabled = self.config.get('enabled', True)
        # Set defaults so get_stats doesn't crash when disabled
        self.model_name = None
        self.model_path = Path(self.config.get('model_path', 'models/reranking/'))
        self.batch_size = self.config.get('batch_size', 16)
        self.max_length = self.config.get('max_length', 512)
        self.device = self.config.get('device', 'auto')
        self.top_k_before_rerank = self.config.get('top_k_before_rerank', 20)
        self.top_k_after_rerank = self.config.get('top_k_after_rerank', 5)
        self.score_threshold = self.config.get('score_threshold', 0.1)
        self.normalize_scores = self.config.get('normalize_scores', True)
        self.cache_rerank_results = self.config.get('cache_rerank_results', True)
        
        if not self.enabled:
            logger.info("Cross-encoder re-ranking is disabled")
            return
        
        # Load cross-encoder model
        self.model_name = self.config.get('model_name', 'cross-encoder/ms-marco-MiniLM-L-6-v2')
        
        # Initialize model
        self._load_model()
        
        logger.info(f"Cross-encoder re-ranker initialized with model: {self.model_name}")
    
    def _load_model(self):
        """Load the cross-encoder model."""
        try:
            # Create model directory if it doesn't exist
            self.model_path.mkdir(parents=True, exist_ok=True)
            
            # Load model (will download if not cached)
            self.model = CrossEncoder(
                self.model_name,
                max_length=self.max_length,
                device=self.device
            )
            
            logger.info(f"Cross-encoder model loaded successfully: {self.model_name}")
            
        except Exception as e:
            logger.error(f"Failed to load cross-encoder model: {e}")
            raise
    
    def rerank(self, query: str, search_results: List[Any], 
               top_k: Optional[int] = None) -> List[RerankResult]:
        """
        Re-rank search results using cross-encoder.
        
        Args:
            query: Search query
            search_results: List of search results to re-rank
            top_k: Number of top results to return after re-ranking
            
        Returns:
            List of re-ranked results
        """
        if not self.enabled:
            logger.warning("Cross-encoder re-ranking is disabled")
            return self._convert_to_rerank_results(search_results)
        
        if not search_results:
            logger.warning("No search results to re-rank")
            return []
        
        # Determine number of results to process
        if top_k is None:
            top_k = self.top_k_after_rerank
        
        # Limit results before re-ranking for efficiency
        results_to_rerank = search_results[:self.top_k_before_rerank]
        
        logger.info(f"Re-ranking {len(results_to_rerank)} results for query: '{query}'")
        
        try:
            # Prepare query-document pairs
            pairs = self._prepare_pairs(query, results_to_rerank)
            logger.info(f"Prepared {len(pairs)} query-document pairs")
            
            # Get re-ranking scores
            scores = self._compute_scores(pairs)
            logger.info(f"Computed {len(scores)} scores")
            
            # Verify lengths match
            if len(results_to_rerank) != len(scores):
                logger.warning(f"Length mismatch: {len(results_to_rerank)} results vs {len(scores)} scores")
                # Use the shorter length
                min_length = min(len(results_to_rerank), len(scores))
                results_to_rerank = results_to_rerank[:min_length]
                scores = scores[:min_length]
            
            # Create re-ranked results
            reranked_results = self._create_reranked_results(
                query, results_to_rerank, scores, top_k
            )
            
            if reranked_results:
                logger.info(f"Re-ranking completed. Top score: {reranked_results[0].rerank_score:.4f}")
            else:
                logger.warning("Re-ranking completed but no results returned")
            return reranked_results
            
        except Exception as e:
            logger.error(f"Error during re-ranking: {e}")
            # Fallback to original results
            return self._convert_to_rerank_results(search_results[:top_k])
    
    def _prepare_pairs(self, query: str, results: List[Any]) -> List[Tuple[str, str]]:
        """
        Prepare query-document pairs for cross-encoder.
        
        Args:
            query: Search query
            results: Search results
            
        Returns:
            List of (query, document) pairs
        """
        pairs = []
        for result in results:
            # Extract document content
            if hasattr(result, 'content'):
                content = result.content
            elif hasattr(result, 'text'):
                content = result.text
            elif isinstance(result, dict):
                content = result.get('content', result.get('text', ''))
            else:
                content = str(result)
            
            # Truncate content if too long
            if len(content) > self.max_length * 2:
                content = content[:self.max_length * 2] + "..."
            
            pairs.append((query, content))
        
        return pairs
    
    def _compute_scores(self, pairs: List[Tuple[str, str]]) -> List[float]:
        """
        Compute cross-encoder scores for query-document pairs.
        
        Args:
            pairs: List of (query, document) pairs
            
        Returns:
            List of relevance scores
        """
        scores = []
        
        # Process in batches
        for i in range(0, len(pairs), self.batch_size):
            batch_pairs = pairs[i:i + self.batch_size]
            
            try:
                batch_scores = self.model.predict(batch_pairs, show_progress_bar=False)
                scores.extend(batch_scores.tolist())
                
            except Exception as e:
                logger.error(f"Error computing scores for batch {i//self.batch_size}: {e}")
                # Use default scores for failed batch
                scores.extend([0.0] * len(batch_pairs))
        
        return scores
    
    def _create_reranked_results(self, query: str, results: List[Any], 
                                scores: List[float], top_k: int) -> List[RerankResult]:
        """
        Create re-ranked results from original results and scores.
        
        Args:
            query: Search query
            results: Original search results
            scores: Cross-encoder scores
            
        Returns:
            List of re-ranked results
        """
        # Combine results with scores
        scored_results = []
        logger.debug(f"Processing {len(results)} results with {len(scores)} scores")
        for i, (result, score) in enumerate(zip(results, scores)):
            logger.debug(f"Processing result {i}: type={type(result)}, attributes={dir(result)}")
            # Extract document information
            if hasattr(result, 'document_id'):
                doc_id = result.document_id
            elif hasattr(result, 'chunk_id'):
                doc_id = result.chunk_id
            elif hasattr(result, 'id'):
                doc_id = result.id
            elif isinstance(result, dict):
                doc_id = result.get('document_id', result.get('chunk_id', result.get('id', f'doc_{i}')))
            else:
                doc_id = f'doc_{i}'
            
            # Extract content
            if hasattr(result, 'content'):
                content = result.content
            elif hasattr(result, 'text'):
                content = result.text
            elif isinstance(result, dict):
                content = result.get('content', result.get('text', ''))
            else:
                content = str(result)
            
            # Extract original score
            if hasattr(result, 'score'):
                original_score = result.score
            elif hasattr(result, 'combined_score'):
                original_score = result.combined_score
            elif hasattr(result, 'similarity'):
                original_score = result.similarity
            elif isinstance(result, dict):
                original_score = result.get('score', result.get('combined_score', result.get('similarity', 0.0)))
            else:
                original_score = 0.0
            
            # Extract metadata
            if hasattr(result, 'metadata'):
                metadata = result.metadata
            elif isinstance(result, dict):
                metadata = result.get('metadata', {})
            else:
                metadata = {}
            
            scored_results.append({
                'doc_id': doc_id,
                'content': content,
                'original_score': original_score,
                'rerank_score': score,
                'metadata': metadata
            })
        
        logger.debug(f"Created {len(scored_results)} scored results")
        
        # Sort by re-rank score
        scored_results.sort(key=lambda x: x['rerank_score'], reverse=True)
        
        # Apply score threshold
        if self.score_threshold is not None:
            before_filter = len(scored_results)
            scored_results = [r for r in scored_results if r['rerank_score'] >= self.score_threshold]
            logger.debug(f"Score threshold filtering: {before_filter} -> {len(scored_results)} results")
        
        # Normalize scores if requested
        if self.normalize_scores and scored_results:
            max_score = max(r['rerank_score'] for r in scored_results)
            if max_score > 0:
                for result in scored_results:
                    result['rerank_score'] /= max_score
            logger.debug(f"Normalized scores with max_score={max_score}")
        
        # Create RerankResult objects
        reranked_results = []
        logger.debug(f"Creating {len(scored_results[:top_k])} RerankResult objects")
        for i, result in enumerate(scored_results[:top_k]):
            try:
                reranked_results.append(RerankResult(
                    document_id=result['doc_id'],
                    content=result['content'],
                    original_score=result['original_score'],
                    rerank_score=result['rerank_score'],
                    rank=i + 1,
                    metadata=result['metadata']
                ))
            except Exception as e:
                logger.error(f"Error creating RerankResult {i}: {e}")
                logger.error(f"Result data: {result}")
        
        logger.debug(f"Created {len(reranked_results)} RerankResult objects")
        return reranked_results
    
    def _convert_to_rerank_results(self, results: List[Any]) -> List[RerankResult]:
        """
        Convert search results to RerankResult format when re-ranking is disabled.
        
        Args:
            results: Search results
            
        Returns:
            List of RerankResult objects
        """
        rerank_results = []
        for i, result in enumerate(results):
            # Extract document information
            if hasattr(result, 'document_id'):
                doc_id = result.document_id
            elif hasattr(result, 'chunk_id'):
                doc_id = result.chunk_id
            elif hasattr(result, 'id'):
                doc_id = result.id
            elif isinstance(result, dict):
                doc_id = result.get('document_id', result.get('chunk_id', result.get('id', f'doc_{i}')))
            else:
                doc_id = f'doc_{i}'
            
            # Extract content
            if hasattr(result, 'content'):
                content = result.content
            elif hasattr(result, 'text'):
                content = result.text
            elif isinstance(result, dict):
                content = result.get('content', result.get('text', ''))
            else:
                content = str(result)
            
            # Extract score
            if hasattr(result, 'score'):
                score = result.score
            elif hasattr(result, 'combined_score'):
                score = result.combined_score
            elif hasattr(result, 'similarity'):
                score = result.similarity
            elif isinstance(result, dict):
                score = result.get('score', result.get('combined_score', result.get('similarity', 0.0)))
            else:
                score = 0.0
            
            # Extract metadata
            if hasattr(result, 'metadata'):
                metadata = result.metadata
            elif isinstance(result, dict):
                metadata = result.get('metadata', {})
            else:
                metadata = {}
            
            rerank_results.append(RerankResult(
                document_id=doc_id,
                content=content,
                original_score=score,
                rerank_score=score,  # Same as original when re-ranking is disabled
                rank=i + 1,
                metadata=metadata
            ))
        
        return rerank_results
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the re-ranker.
        
        Returns:
            Dictionary containing re-ranker statistics
        """
        stats = {
            'enabled': self.enabled,
            'model_name': self.model_name if self.enabled else None,
            'batch_size': self.batch_size if self.enabled else None,
            'max_length': self.max_length if self.enabled else None,
            'top_k_before_rerank': self.top_k_before_rerank,
            'top_k_after_rerank': self.top_k_after_rerank,
            'score_threshold': self.score_threshold,
            'normalize_scores': self.normalize_scores,
            'cache_rerank_results': self.cache_rerank_results
        }
        
        return stats
