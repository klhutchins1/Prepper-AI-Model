"""
Query Cache utilities for RAG Pipeline.

Provides decorators and utilities for caching search queries and results.
"""

import functools
import time
from typing import Any, Callable, Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


class QueryCache:
    """
    Query cache wrapper for search operations.
    
    Provides decorators and utilities for caching search queries
    and their results to improve performance.
    """
    
    def __init__(self, cache_manager):
        """
        Initialize query cache.
        
        Args:
            cache_manager: CacheManager instance
        """
        self.cache_manager = cache_manager
    
    def cache_query(self, method: str):
        """
        Decorator to cache search query results.
        
        Args:
            method: Search method ('dense', 'bm25', 'hybrid')
            
        Returns:
            Decorated function
        """
        def decorator(func: Callable) -> Callable:
            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                # Extract query from arguments
                query = None
                if args and isinstance(args[0], str):
                    query = args[0]
                elif 'query' in kwargs:
                    query = kwargs['query']
                
                if not query:
                    return func(*args, **kwargs)
                
                # Check cache first
                cached_result = self.cache_manager.get_cached_search_result(query, method)
                if cached_result is not None:
                    logger.debug(f"Cache HIT for {method} query: {query[:50]}...")
                    return cached_result
                
                # Execute function and cache result
                logger.debug(f"Cache MISS for {method} query: {query[:50]}...")
                result = func(*args, **kwargs)
                
                # Cache the result
                self.cache_manager.cache_search_result(query, method, result)
                
                return result
            
            return wrapper
        return decorator
    
    def cache_embedding(self, func: Callable) -> Callable:
        """
        Decorator to cache embedding generation.
        
        Args:
            func: Function that generates embeddings
            
        Returns:
            Decorated function
        """
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # Extract text from arguments
            texts = None
            if args and isinstance(args[0], (str, list)):
                texts = args[0]
            elif 'texts' in kwargs:
                texts = kwargs['texts']
            elif 'text' in kwargs:
                texts = kwargs['text']
            
            if not texts:
                return func(*args, **kwargs)
            
            # Handle single text vs list of texts
            if isinstance(texts, str):
                texts = [texts]
                single_text = True
            else:
                single_text = False
            
            # Check cache for each text
            cached_embeddings = []
            uncached_texts = []
            uncached_indices = []
            
            for i, text in enumerate(texts):
                cached_embedding = self.cache_manager.get_cached_embedding(text)
                if cached_embedding is not None:
                    cached_embeddings.append(cached_embedding)
                else:
                    uncached_texts.append(text)
                    uncached_indices.append(i)
            
            # Generate embeddings for uncached texts
            if uncached_texts:
                new_embeddings = func(uncached_texts, **kwargs)
                
                # Cache new embeddings
                for text, embedding in zip(uncached_texts, new_embeddings):
                    self.cache_manager.cache_embedding(text, embedding)
            else:
                new_embeddings = []
            
            # Combine cached and new embeddings in correct order
            result_embeddings = []
            cached_idx = 0
            new_idx = 0
            
            for i in range(len(texts)):
                if i in uncached_indices:
                    result_embeddings.append(new_embeddings[new_idx])
                    new_idx += 1
                else:
                    result_embeddings.append(cached_embeddings[cached_idx])
                    cached_idx += 1
            
            # Return single embedding if input was single text
            if single_text:
                return result_embeddings[0]
            
            return result_embeddings
        
        return wrapper
    
    def clear_query_cache(self, method: Optional[str] = None):
        """
        Clear query cache.
        
        Args:
            method: Specific method to clear ('dense', 'bm25', 'hybrid') or None for all
        """
        if method:
            # Clear specific method cache by removing entries with that prefix
            keys_to_remove = []
            for key in list(self.cache_manager.search_cache.keys()):
                if key.startswith(f"{method}:"):
                    keys_to_remove.append(key)
            
            for key in keys_to_remove:
                del self.cache_manager.search_cache[key]
            
            logger.info(f"Cleared {method} query cache ({len(keys_to_remove)} entries)")
        else:
            self.cache_manager.clear_cache('search')
    
    def get_query_stats(self) -> Dict[str, Any]:
        """
        Get query cache statistics.
        
        Returns:
            Dictionary with query cache statistics
        """
        return self.cache_manager.get_cache_stats()
    
    def get(self, query: str) -> Optional[Any]:
        """
        Get cached query result.
        
        Args:
            query: Query string
            
        Returns:
            Cached result or None if not found
        """
        return self.cache_manager.get_cached_search_result(query, 'hybrid')
    
    def set(self, query: str, result: Any) -> bool:
        """
        Cache query result.
        
        Args:
            query: Query string
            result: Query result to cache
            
        Returns:
            True if successfully cached
        """
        return self.cache_manager.cache_search_result(query, 'hybrid', result)


def timed_cache_query(cache_manager, method: str, timeout_seconds: int = 300):
    """
    Decorator for timed cache queries with automatic refresh.
    
    Args:
        cache_manager: CacheManager instance
        method: Search method
        timeout_seconds: Cache timeout in seconds
        
    Returns:
        Decorated function
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # Extract query from arguments
            query = None
            if args and isinstance(args[0], str):
                query = args[0]
            elif 'query' in kwargs:
                query = kwargs['query']
            
            if not query:
                return func(*args, **kwargs)
            
            # Check cache with timeout
            cached_result = cache_manager.get_cached_search_result(query, method)
            if cached_result is not None:
                # Check if cache entry is still fresh
                cache_key = f"{method}:{cache_manager._get_cache_key(query)}"
                if cache_key in cache_manager.search_cache:
                    entry = cache_manager.search_cache[cache_key]
                    if time.time() - entry['timestamp'] < timeout_seconds:
                        logger.debug(f"Timed cache HIT for {method} query: {query[:50]}...")
                        return cached_result
            
            # Execute function and cache result
            logger.debug(f"Timed cache MISS for {method} query: {query[:50]}...")
            result = func(*args, **kwargs)
            
            # Cache the result
            cache_manager.cache_search_result(query, method, result)
            
            return result
        
        return wrapper
    return decorator




