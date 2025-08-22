#!/usr/bin/env python3
"""
Enhanced RAG Pipeline with Query Optimization

This module integrates query optimization techniques with the existing RAG pipeline
to significantly improve retrieval quality through query expansion and reformulation.
"""

import sys
import os
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

# Add RAG pipeline to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'RAG-Pipeline', 'src'))

from query_optimization import QueryOptimizer, QueryOptimizationResult
from rag_pipeline import RAGPipeline, SearchResult

logger = logging.getLogger(__name__)

class EnhancedRAGPipeline:
    """
    Enhanced RAG Pipeline with query optimization capabilities.
    
    Features:
    - Query expansion and reformulation
    - Multi-query search strategies
    - Intelligent result fusion
    - Confidence-weighted ranking
    """
    
    def __init__(self, config_path: Optional[Path] = None):
        """
        Initialize the enhanced RAG pipeline.
        
        Args:
            config_path: Path to configuration file
        """
        # Initialize base RAG pipeline
        self.base_pipeline = RAGPipeline(config_path)
        
        # Disable caching to avoid errors
        if hasattr(self.base_pipeline, 'cache_manager'):
            self.base_pipeline.cache_manager.enabled = False
        if hasattr(self.base_pipeline, 'query_cache'):
            self.base_pipeline.query_cache.enabled = False
        
        # Initialize query optimizer
        self.query_optimizer = QueryOptimizer()
        
        # Load vector store and indexes
        self.base_pipeline.load_vector_store()
        self.base_pipeline.load_bm25_index()
        
        logger.info("Enhanced RAG Pipeline initialized successfully")
    
    def search_with_optimization(self, query: str, top_k: int = 5, 
                               strategy: str = 'multi_query') -> List[SearchResult]:
        """
        Search with query optimization.
        
        Args:
            query: Original query string
            top_k: Number of results to return
            strategy: Search strategy ('single', 'multi_query', 'ensemble')
            
        Returns:
            List of optimized search results
        """
        if strategy == 'single':
            return self._single_query_search(query, top_k)
        elif strategy == 'multi_query':
            return self._multi_query_search(query, top_k)
        elif strategy == 'ensemble':
            return self._ensemble_search(query, top_k)
        else:
            raise ValueError(f"Unknown search strategy: {strategy}")
    
    def _single_query_search(self, query: str, top_k: int) -> List[SearchResult]:
        """
        Single optimized query search.
        
        Args:
            query: Original query
            top_k: Number of results
            
        Returns:
            List of search results
        """
        # Optimize the query
        optimization_result = self.query_optimizer.optimize_query(query)
        
        # Use the primary optimized query
        optimized_query = optimization_result.primary_query
        
        logger.info(f"Original query: '{query}'")
        logger.info(f"Optimized query: '{optimized_query}'")
        
        # Perform search with optimized query
        results = self.base_pipeline.search(optimized_query, top_k=top_k)
        
        # Add optimization metadata to results
        for result in results:
            if not hasattr(result, 'metadata'):
                result.metadata = {}
            result.metadata['query_optimization'] = {
                'original_query': query,
                'optimized_query': optimized_query,
                'optimization_type': 'single_query'
            }
        
        return results
    
    def _multi_query_search(self, query: str, top_k: int) -> List[SearchResult]:
        """
        Multi-query search with result fusion.
        
        Args:
            query: Original query
            top_k: Number of results
            
        Returns:
            List of fused search results
        """
        # Generate multiple optimized queries
        multi_queries = self.query_optimizer.create_multi_query_search(query)
        
        logger.info(f"Original query: '{query}'")
        logger.info(f"Generated {len(multi_queries)} optimized queries")
        
        # Search with each query
        all_results = []
        for i, optimized_query in enumerate(multi_queries):
            logger.info(f"Searching with query {i+1}: '{optimized_query}'")
            
            # Get results for this query
            query_results = self.base_pipeline.search(optimized_query, top_k=top_k*2)
            
            # Add query metadata to results
            for result in query_results:
                if not hasattr(result, 'metadata'):
                    result.metadata = {}
                result.metadata['query_optimization'] = {
                    'original_query': query,
                    'optimized_query': optimized_query,
                    'query_index': i,
                    'optimization_type': 'multi_query'
                }
            
            all_results.extend(query_results)
        
        # Fuse and rank results
        fused_results = self._fuse_results(all_results, top_k)
        
        return fused_results
    
    def _ensemble_search(self, query: str, top_k: int) -> List[SearchResult]:
        """
        Ensemble search using multiple retrieval methods.
        
        Args:
            query: Original query
            top_k: Number of results
            
        Returns:
            List of ensemble search results
        """
        # Optimize the query
        optimization_result = self.query_optimizer.optimize_query(query)
        optimized_query = optimization_result.primary_query
        
        logger.info(f"Ensemble search for: '{query}' -> '{optimized_query}'")
        
        # Perform searches with different methods
        dense_results = self.base_pipeline.search(optimized_query, top_k=top_k*2)
        bm25_results = self.base_pipeline.search_bm25(optimized_query, top_k=top_k*2)
        hybrid_results = self.base_pipeline.search_hybrid(optimized_query, top_k=top_k*2)
        
        # Combine all results
        all_results = []
        
        # Add dense results
        for result in dense_results:
            if not hasattr(result, 'metadata'):
                result.metadata = {}
            result.metadata['query_optimization'] = {
                'original_query': query,
                'optimized_query': optimized_query,
                'method': 'dense',
                'optimization_type': 'ensemble'
            }
            all_results.append(result)
        
        # Add BM25 results
        for result in bm25_results:
            if not hasattr(result, 'metadata'):
                result.metadata = {}
            result.metadata['query_optimization'] = {
                'original_query': query,
                'optimized_query': optimized_query,
                'method': 'bm25',
                'optimization_type': 'ensemble'
            }
            all_results.append(result)
        
        # Add hybrid results
        for result in hybrid_results:
            if not hasattr(result, 'metadata'):
                result.metadata = {}
            result.metadata['query_optimization'] = {
                'original_query': query,
                'optimized_query': optimized_query,
                'method': 'hybrid',
                'optimization_type': 'ensemble'
            }
            all_results.append(result)
        
        # Fuse and rank results
        fused_results = self._fuse_results(all_results, top_k)
        
        return fused_results
    
    def _fuse_results(self, all_results: List[SearchResult], top_k: int) -> List[SearchResult]:
        """
        Fuse multiple search results using intelligent ranking.
        
        Args:
            all_results: List of all search results
            top_k: Number of final results to return
            
        Returns:
            List of fused and ranked results
        """
        # Group results by document ID
        doc_groups = {}
        
        for result in all_results:
            doc_id = result.metadata.get('document_id', 'unknown')
            
            if doc_id not in doc_groups:
                doc_groups[doc_id] = []
            
            doc_groups[doc_id].append(result)
        
        # Calculate fused scores for each document
        fused_results = []
        
        for doc_id, results in doc_groups.items():
            if not results:
                continue
            
            # Calculate weighted score
            total_score = 0.0
            total_weight = 0.0
            
            for result in results:
                # Base score - handle different result types
                if hasattr(result, 'combined_score'):
                    # HybridSearchResult
                    score = result.combined_score
                elif hasattr(result, 'score'):
                    # Regular SearchResult
                    score = result.score
                else:
                    # Fallback
                    score = 0.0
                
                # Weight based on optimization type
                optimization_info = result.metadata.get('query_optimization', {})
                optimization_type = optimization_info.get('optimization_type', 'unknown')
                
                if optimization_type == 'single_query':
                    weight = 1.0
                elif optimization_type == 'multi_query':
                    # Higher weight for earlier queries
                    query_index = optimization_info.get('query_index', 0)
                    weight = 1.0 / (1.0 + query_index * 0.2)
                elif optimization_type == 'ensemble':
                    # Weight based on method
                    method = optimization_info.get('method', 'unknown')
                    if method == 'hybrid':
                        weight = 1.2
                    elif method == 'dense':
                        weight = 1.0
                    elif method == 'bm25':
                        weight = 0.8
                    else:
                        weight = 1.0
                else:
                    weight = 1.0
                
                total_score += score * weight
                total_weight += weight
            
            # Calculate average weighted score
            if total_weight > 0:
                fused_score = total_score / total_weight
            else:
                fused_score = results[0].score
            
            # Create fused result
            def get_score(result):
                if hasattr(result, 'combined_score'):
                    return result.combined_score
                elif hasattr(result, 'score'):
                    return result.score
                else:
                    return 0.0
            
            best_result = max(results, key=get_score)
            fused_result = SearchResult(
                chunk_id=best_result.chunk_id,
                text=best_result.text,
                score=fused_score,
                metadata=best_result.metadata.copy()
            )
            
            # Add fusion metadata
            def get_result_score(result):
                if hasattr(result, 'combined_score'):
                    return result.combined_score
                elif hasattr(result, 'score'):
                    return result.score
                else:
                    return 0.0
            
            fused_result.metadata['fusion'] = {
                'num_sources': len(results),
                'original_scores': [get_result_score(r) for r in results],
                'fused_score': fused_score,
                'optimization_types': list(set(r.metadata.get('query_optimization', {}).get('optimization_type', 'unknown') for r in results))
            }
            
            fused_results.append(fused_result)
        
        # Sort by fused score and return top_k
        fused_results.sort(key=lambda r: r.score, reverse=True)
        
        return fused_results[:top_k]
    
    def get_document_stats(self) -> Dict[str, Any]:
        """Get document statistics."""
        return self.base_pipeline.get_document_stats()
    
    def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """
        Default search method using multi-query strategy.
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            List of search results
        """
        return self.search_with_optimization(query, top_k, strategy='multi_query')

def main():
    """Test the enhanced RAG pipeline."""
    print("🚀 Testing Enhanced RAG Pipeline with Query Optimization")
    print("=" * 70)
    
    try:
        # Initialize enhanced pipeline
        pipeline = EnhancedRAGPipeline()
        
        # Get document stats
        stats = pipeline.get_document_stats()
        print(f"✓ Index: {stats.get('total_documents', 0)} documents")
        
        # Test queries
        test_queries = [
            "What are the three phases of wound healing?",
            "What equipment do I need to start beekeeping?",
            "What are the most common mistakes people make in food storage?",
            "carbon emissions reduction strategies",
            "renewable energy sources"
        ]
        
        print(f"\n🧪 Testing {len(test_queries)} queries with query optimization...")
        print("-" * 70)
        
        for i, query in enumerate(test_queries, 1):
            print(f"\n🔍 Test {i}: '{query}'")
            
            # Test different strategies
            strategies = ['single', 'multi_query', 'ensemble']
            
            for strategy in strategies:
                print(f"\n   📊 Strategy: {strategy.upper()}")
                
                results = pipeline.search_with_optimization(query, top_k=3, strategy=strategy)
                
                if results:
                    print(f"   ✓ Found {len(results)} results:")
                    
                    for j, result in enumerate(results, 1):
                        score = result.score
                        source = result.metadata.get('document_id', 'unknown')
                        text = result.text[:150] + "..." if len(result.text) > 150 else result.text
                        
                        # Show optimization info
                        opt_info = result.metadata.get('query_optimization', {})
                        opt_type = opt_info.get('optimization_type', 'unknown')
                        
                        print(f"     {j}. Score: {score:.3f} [{opt_type.upper()}]")
                        print(f"        Source: {source}")
                        print(f"        Content: {text}")
                        
                        # Show fusion info if available
                        fusion_info = result.metadata.get('fusion', {})
                        if fusion_info:
                            num_sources = fusion_info.get('num_sources', 1)
                            fused_score = fusion_info.get('fused_score', score)
                            print(f"        Fusion: {num_sources} sources, fused score: {fused_score:.3f}")
                else:
                    print("   ❌ No results found")
        
        print(f"\n✅ Enhanced RAG pipeline testing complete!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
