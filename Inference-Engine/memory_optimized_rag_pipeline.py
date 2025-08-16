#!/usr/bin/env python3
"""
Memory-Optimized Enhanced RAG Pipeline.

This module provides a memory-efficient implementation of the enhanced RAG pipeline
with optimized batch processing, streaming capabilities, and intelligent memory management.
"""

import sys
import os
import time
import gc
import psutil
import logging
from typing import List, Dict, Any, Optional, Generator
from pathlib import Path
import json

# Add RAG pipeline to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'RAG-Pipeline', 'src'))

from enhanced_rag_pipeline import EnhancedRAGPipeline
from query_optimization import QueryOptimizer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MemoryMonitor:
    """Monitor and manage memory usage."""
    
    def __init__(self, threshold_mb: int = 15000):
        self.threshold_mb = threshold_mb
        self.process = psutil.Process()
    
    def get_memory_usage(self) -> Dict[str, float]:
        """Get current memory usage statistics."""
        memory_info = self.process.memory_info()
        return {
            'rss_mb': memory_info.rss / 1024 / 1024,
            'vms_mb': memory_info.vms / 1024 / 1024,
            'percent': self.process.memory_percent()
        }
    
    def check_memory_threshold(self) -> bool:
        """Check if memory usage exceeds threshold."""
        usage = self.get_memory_usage()
        return usage['rss_mb'] > self.threshold_mb
    
    def force_garbage_collection(self):
        """Force garbage collection to free memory."""
        logger.info("🧹 Forcing garbage collection...")
        collected = gc.collect()
        logger.info(f"🧹 Collected {collected} objects")
    
    def log_memory_usage(self, context: str = ""):
        """Log current memory usage."""
        usage = self.get_memory_usage()
        logger.info(f"💾 Memory usage {context}: {usage['rss_mb']:.1f}MB RSS, {usage['percent']:.1f}%")

class MemoryOptimizedRAGPipeline:
    """Memory-optimized version of the Enhanced RAG Pipeline."""
    
    def __init__(self, config: Dict[str, Any] = None):
        """Initialize the memory-optimized pipeline."""
        self.config = config or {}
        self.memory_monitor = MemoryMonitor()
        self.pipeline = None
        self.query_optimizer = None
        
        # Memory optimization settings
        self.batch_size = self.config.get('batch_size', 4)  # Reduced from default
        self.max_concurrent_queries = self.config.get('max_concurrent_queries', 2)
        self.enable_streaming = self.config.get('enable_streaming', True)
        self.memory_check_interval = self.config.get('memory_check_interval', 10)
        
        logger.info("🚀 Memory-optimized RAG pipeline initialized")
        self.memory_monitor.log_memory_usage("at initialization")
    
    def _initialize_pipeline(self):
        """Initialize the underlying pipeline with memory optimizations."""
        if self.pipeline is None:
            logger.info("🔧 Initializing enhanced RAG pipeline...")
            
            # Override config for memory optimization
            memory_config = {
                'embedding': {
                    'batch_size': self.batch_size,
                    'device': 'cpu',  # Force CPU to reduce GPU memory
                    'normalize_embeddings': True
                },
                'caching': {
                    'enabled': False,  # Disable caching to save memory
                    'max_cache_size': 100
                },
                'reranking': {
                    'batch_size': min(self.batch_size, 8),
                    'device': 'cpu'
                }
            }
            
            self.pipeline = EnhancedRAGPipeline(memory_config)
            self.query_optimizer = QueryOptimizer()
            
            self.memory_monitor.log_memory_usage("after pipeline initialization")
    
    def search_with_memory_optimization(
        self, 
        query: str, 
        top_k: int = 5, 
        strategy: str = 'single',
        enable_memory_monitoring: bool = True
    ) -> List[Any]:
        """Search with memory optimization and monitoring."""
        
        if enable_memory_monitoring:
            self.memory_monitor.log_memory_usage("before search")
        
        try:
            self._initialize_pipeline()
            
            # Check memory before processing
            if enable_memory_monitoring and self.memory_monitor.check_memory_threshold():
                logger.warning("⚠️ High memory usage detected, forcing garbage collection")
                self.memory_monitor.force_garbage_collection()
            
            # Optimize query with memory constraints
            optimized_query = self._optimize_query_memory_efficient(query, strategy)
            
            # Perform search with memory monitoring
            results = self._search_with_monitoring(optimized_query, top_k, strategy)
            
            if enable_memory_monitoring:
                self.memory_monitor.log_memory_usage("after search")
            
            return results
            
        except Exception as e:
            logger.error(f"❌ Error in memory-optimized search: {e}")
            # Force cleanup on error
            self.memory_monitor.force_garbage_collection()
            raise
    
    def _optimize_query_memory_efficient(self, query: str, strategy: str) -> str:
        """Optimize query with memory-efficient processing."""
        try:
            if strategy == 'single':
                return self.query_optimizer.optimize_query(query).primary_query
            elif strategy == 'multi_query':
                # Limit multi-query generation to save memory
                queries = self.query_optimizer.create_multi_query_search(query)
                return queries[0] if queries else query
            else:
                return query
        except Exception as e:
            logger.warning(f"⚠️ Query optimization failed, using original query: {e}")
            return query
    
    def _search_with_monitoring(self, query: str, top_k: int, strategy: str) -> List[Any]:
        """Perform search with memory monitoring."""
        try:
            if strategy == 'single':
                return self.pipeline.search_with_optimization(query, top_k=top_k, strategy='single')
            elif strategy == 'multi_query':
                return self.pipeline.search_with_optimization(query, top_k=top_k, strategy='multi_query')
            elif strategy == 'ensemble':
                return self.pipeline.search_with_optimization(query, top_k=top_k, strategy='ensemble')
            else:
                return self.pipeline.search_with_optimization(query, top_k=top_k, strategy='single')
        except Exception as e:
            logger.error(f"❌ Search failed: {e}")
            return []
    
    def stream_search_results(
        self, 
        query: str, 
        top_k: int = 5, 
        strategy: str = 'single',
        batch_size: int = 2
    ) -> Generator[Dict[str, Any], None, None]:
        """Stream search results to reduce memory usage."""
        
        logger.info(f"🌊 Streaming search results for: {query}")
        self.memory_monitor.log_memory_usage("before streaming search")
        
        try:
            self._initialize_pipeline()
            
            # Get all results first
            all_results = self.search_with_memory_optimization(
                query, top_k=top_k, strategy=strategy, enable_memory_monitoring=False
            )
            
            # Stream results in batches
            for i in range(0, len(all_results), batch_size):
                batch = all_results[i:i + batch_size]
                
                # Process batch
                for j, result in enumerate(batch):
                    yield {
                        'rank': i + j + 1,
                        'score': getattr(result, 'score', getattr(result, 'combined_score', 0.0)),
                        'source': result.metadata.get('document_id', 'unknown'),
                        'content': result.text[:200] + '...' if len(result.text) > 200 else result.text,
                        'full_content': result.text,
                        'metadata': result.metadata
                    }
                
                # Memory check between batches
                if i % (batch_size * 2) == 0:
                    self.memory_monitor.log_memory_usage(f"batch {i//batch_size + 1}")
                    if self.memory_monitor.check_memory_threshold():
                        self.memory_monitor.force_garbage_collection()
            
            self.memory_monitor.log_memory_usage("after streaming search")
            
        except Exception as e:
            logger.error(f"❌ Streaming search failed: {e}")
            yield {'error': str(e)}
    
    def batch_process_queries(
        self, 
        queries: List[str], 
        top_k: int = 5, 
        strategy: str = 'single'
    ) -> List[Dict[str, Any]]:
        """Process multiple queries with memory optimization."""
        
        logger.info(f"📦 Batch processing {len(queries)} queries")
        self.memory_monitor.log_memory_usage("before batch processing")
        
        results = []
        
        try:
            self._initialize_pipeline()
            
            for i, query in enumerate(queries):
                logger.info(f"🔍 Processing query {i+1}/{len(queries)}: {query[:50]}...")
                
                # Process single query
                query_results = self.search_with_memory_optimization(
                    query, top_k=top_k, strategy=strategy, enable_memory_monitoring=False
                )
                
                results.append({
                    'query': query,
                    'results': query_results,
                    'count': len(query_results)
                })
                
                # Memory check every few queries
                if (i + 1) % self.memory_check_interval == 0:
                    self.memory_monitor.log_memory_usage(f"after query {i+1}")
                    if self.memory_monitor.check_memory_threshold():
                        logger.warning(f"⚠️ High memory usage after query {i+1}, forcing cleanup")
                        self.memory_monitor.force_garbage_collection()
            
            self.memory_monitor.log_memory_usage("after batch processing")
            return results
            
        except Exception as e:
            logger.error(f"❌ Batch processing failed: {e}")
            return results
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """Get comprehensive memory statistics."""
        memory_usage = self.memory_monitor.get_memory_usage()
        
        return {
            'memory_usage': memory_usage,
            'threshold_exceeded': self.memory_monitor.check_memory_threshold(),
            'optimization_settings': {
                'batch_size': self.batch_size,
                'max_concurrent_queries': self.max_concurrent_queries,
                'enable_streaming': self.enable_streaming
            },
            'system_memory': {
                'total_mb': psutil.virtual_memory().total / 1024 / 1024,
                'available_mb': psutil.virtual_memory().available / 1024 / 1024,
                'percent_used': psutil.virtual_memory().percent
            }
        }
    
    def cleanup(self):
        """Clean up resources and free memory."""
        logger.info("🧹 Cleaning up memory-optimized pipeline...")
        
        # Clear pipeline references
        self.pipeline = None
        self.query_optimizer = None
        
        # Force garbage collection
        self.memory_monitor.force_garbage_collection()
        
        # Log final memory usage
        self.memory_monitor.log_memory_usage("after cleanup")
        
        logger.info("✅ Cleanup completed")

def main():
    """Main function for testing the memory-optimized pipeline."""
    
    # Test configuration
    config = {
        'batch_size': 4,
        'max_concurrent_queries': 2,
        'enable_streaming': True,
        'memory_check_interval': 5
    }
    
    # Initialize pipeline
    pipeline = MemoryOptimizedRAGPipeline(config)
    
    # Test queries
    test_queries = [
        "What are the three phases of wound healing?",
        "How to store food properly?",
        "What equipment is needed for beekeeping?"
    ]
    
    try:
        # Test single query
        print("🔍 Testing single query...")
        results = pipeline.search_with_memory_optimization(
            test_queries[0], top_k=3, strategy='single'
        )
        print(f"✅ Found {len(results)} results")
        
        # Test streaming
        print("\n🌊 Testing streaming search...")
        for result in pipeline.stream_search_results(test_queries[1], top_k=2):
            print(f"  Rank {result['rank']}: {result['score']:.3f} - {result['source']}")
        
        # Test batch processing
        print("\n📦 Testing batch processing...")
        batch_results = pipeline.batch_process_queries(test_queries, top_k=2)
        for i, result in enumerate(batch_results):
            print(f"  Query {i+1}: {result['count']} results")
        
        # Get memory stats
        print("\n💾 Memory statistics:")
        stats = pipeline.get_memory_stats()
        print(f"  RSS: {stats['memory_usage']['rss_mb']:.1f}MB")
        print(f"  System used: {stats['system_memory']['percent_used']:.1f}%")
        
    except Exception as e:
        print(f"❌ Error: {e}")
    
    finally:
        # Cleanup
        pipeline.cleanup()

if __name__ == "__main__":
    main()
