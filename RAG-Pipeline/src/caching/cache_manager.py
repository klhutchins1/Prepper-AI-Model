"""
Cache Manager for RAG Pipeline.

Handles caching of embeddings, search results, and other frequently accessed data.
"""

import os
import json
import pickle
import gzip
import hashlib
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Union
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class CacheManager:
    """
    Manages caching for embeddings, search results, and other data.
    
    Features:
    - LRU cache with configurable size limits
    - TTL (Time To Live) for cache entries
    - Compression for large data
    - Persistent storage on disk
    - Cache statistics and monitoring
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the cache manager.
        
        Args:
            config: Configuration dictionary with caching settings
        """
        self.config = config.get('caching', {})
        self.enabled = self.config.get('enabled', True)
        
        if not self.enabled:
            logger.info("Caching is disabled")
            return
            
        # Cache settings
        self.cache_dir = Path(self.config.get('cache_directory', 'data/cache/'))
        self.max_cache_size = self.config.get('max_cache_size', 1000)
        self.cache_ttl_hours = self.config.get('cache_ttl_hours', 24)
        self.compression = self.config.get('compression', True)
        self.cache_stats = self.config.get('cache_stats', True)
        
        # Create cache directory
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize cache storage
        self.embeddings_cache = {}
        self.search_cache = {}
        self.cache_metadata = {}
        
        # Initialize statistics first
        self.stats = {
            'hits': 0,
            'misses': 0,
            'evictions': 0,
            'compressions': 0,
            'last_cleanup': time.time()
        }
        
        # Load existing cache
        self._load_cache()
        
        logger.info(f"Cache manager initialized with max_size={self.max_cache_size}, "
                   f"ttl={self.cache_ttl_hours}h, compression={self.compression}")
    
    def _get_cache_key(self, data: Union[str, bytes, List[Any]]) -> str:
        """
        Generate a cache key from data.
        
        Args:
            data: Data to hash
            
        Returns:
            Cache key string
        """
        if isinstance(data, str):
            data_bytes = data.encode('utf-8')
        elif isinstance(data, bytes):
            data_bytes = data
        else:
            data_bytes = pickle.dumps(data)
        
        return hashlib.sha256(data_bytes).hexdigest()
    
    def _compress_data(self, data: bytes) -> bytes:
        """
        Compress data using gzip.
        
        Args:
            data: Data to compress
            
        Returns:
            Compressed data
        """
        if not self.compression:
            return data
        return gzip.compress(data)
    
    def _decompress_data(self, data: bytes) -> bytes:
        """
        Decompress data using gzip.
        
        Args:
            data: Compressed data
            
        Returns:
            Decompressed data
        """
        if not self.compression:
            return data
        return gzip.decompress(data)
    
    def _is_expired(self, timestamp: float) -> bool:
        """
        Check if a cache entry is expired.
        
        Args:
            timestamp: Entry timestamp
            
        Returns:
            True if expired, False otherwise
        """
        if self.cache_ttl_hours <= 0:
            return False
        return time.time() - timestamp > (self.cache_ttl_hours * 3600)
    
    def _cleanup_expired(self):
        """
        Remove expired cache entries.
        """
        current_time = time.time()
        expired_keys = []
        
        # Check embeddings cache
        for key in list(self.embeddings_cache.keys()):
            if self._is_expired(self.embeddings_cache[key]['timestamp']):
                expired_keys.append(('embeddings', key))
        
        # Check search cache
        for key in list(self.search_cache.keys()):
            if self._is_expired(self.search_cache[key]['timestamp']):
                expired_keys.append(('search', key))
        
        # Remove expired entries
        for cache_type, key in expired_keys:
            if cache_type == 'embeddings':
                del self.embeddings_cache[key]
            else:
                del self.search_cache[key]
        
        if expired_keys:
            logger.debug(f"Cleaned up {len(expired_keys)} expired cache entries")
    
    def _evict_lru(self, cache_type: str):
        """
        Evict least recently used entries when cache is full.
        
        Args:
            cache_type: Type of cache ('embeddings' or 'search')
        """
        cache = self.embeddings_cache if cache_type == 'embeddings' else self.search_cache
        
        if len(cache) <= self.max_cache_size:
            return
        
        # Sort by timestamp (oldest first)
        sorted_items = sorted(cache.items(), key=lambda x: x[1]['timestamp'])
        items_to_remove = len(cache) - self.max_cache_size
        
        for i in range(items_to_remove):
            key = sorted_items[i][0]
            del cache[key]
        
        self.stats['evictions'] += items_to_remove
        logger.debug(f"Evicted {items_to_remove} entries from {cache_type} cache")
    
    def cache_embedding(self, text: str, embedding: List[float]) -> bool:
        """
        Cache an embedding for a given text.
        
        Args:
            text: Input text
            embedding: Generated embedding
            
        Returns:
            True if cached successfully, False otherwise
        """
        if not self.enabled:
            return False
        
        try:
            key = self._get_cache_key(text)
            data = pickle.dumps(embedding)
            
            if self.compression:
                data = self._compress_data(data)
                self.stats['compressions'] += 1
            
            self.embeddings_cache[key] = {
                'data': data,
                'timestamp': time.time(),
                'size': len(data)
            }
            
            self._evict_lru('embeddings')
            return True
            
        except Exception as e:
            logger.error(f"Failed to cache embedding: {e}")
            return False
    
    def get_cached_embedding(self, text: str) -> Optional[List[float]]:
        """
        Retrieve a cached embedding for given text.
        
        Args:
            text: Input text
            
        Returns:
            Cached embedding or None if not found/expired
        """
        if not self.enabled:
            return None
        
        try:
            key = self._get_cache_key(text)
            
            if key not in self.embeddings_cache:
                self.stats['misses'] += 1
                return None
            
            entry = self.embeddings_cache[key]
            
            if self._is_expired(entry['timestamp']):
                del self.embeddings_cache[key]
                self.stats['misses'] += 1
                return None
            
            # Update access time
            entry['timestamp'] = time.time()
            
            data = entry['data']
            if self.compression:
                data = self._decompress_data(data)
            
            embedding = pickle.loads(data)
            self.stats['hits'] += 1
            return embedding
            
        except Exception as e:
            logger.error(f"Failed to retrieve cached embedding: {e}")
            self.stats['misses'] += 1
            return None
    
    def cache_search_result(self, query: str, method: str, results: List[Any]) -> bool:
        """
        Cache search results for a query and method.
        
        Args:
            query: Search query
            method: Search method ('dense', 'bm25', 'hybrid')
            results: Search results
            
        Returns:
            True if cached successfully, False otherwise
        """
        if not self.enabled:
            return False
        
        try:
            cache_key = f"{method}:{self._get_cache_key(query)}"
            data = pickle.dumps(results)
            
            if self.compression:
                data = self._compress_data(data)
                self.stats['compressions'] += 1
            
            self.search_cache[cache_key] = {
                'data': data,
                'timestamp': time.time(),
                'size': len(data)
            }
            
            self._evict_lru('search')
            return True
            
        except Exception as e:
            logger.error(f"Failed to cache search result: {e}")
            return False
    
    def get_cached_search_result(self, query: str, method: str) -> Optional[List[Any]]:
        """
        Retrieve cached search results for a query and method.
        
        Args:
            query: Search query
            method: Search method ('dense', 'bm25', 'hybrid')
            
        Returns:
            Cached results or None if not found/expired
        """
        if not self.enabled:
            return None
        
        try:
            cache_key = f"{method}:{self._get_cache_key(query)}"
            
            if cache_key not in self.search_cache:
                self.stats['misses'] += 1
                return None
            
            entry = self.search_cache[cache_key]
            
            if self._is_expired(entry['timestamp']):
                del self.search_cache[cache_key]
                self.stats['misses'] += 1
                return None
            
            # Update access time
            entry['timestamp'] = time.time()
            
            data = entry['data']
            if self.compression:
                data = self._decompress_data(data)
            
            results = pickle.loads(data)
            self.stats['hits'] += 1
            return results
            
        except Exception as e:
            logger.error(f"Failed to retrieve cached search result: {e}")
            self.stats['misses'] += 1
            return None
    
    def clear_cache(self, cache_type: Optional[str] = None):
        """
        Clear cache entries.
        
        Args:
            cache_type: Type of cache to clear ('embeddings', 'search', or None for all)
        """
        if cache_type == 'embeddings' or cache_type is None:
            self.embeddings_cache.clear()
        if cache_type == 'search' or cache_type is None:
            self.search_cache.clear()
        
        logger.info(f"Cleared {cache_type or 'all'} cache")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics.
        
        Returns:
            Dictionary with cache statistics
        """
        if not self.enabled:
            return {'enabled': False}
        
        # Cleanup expired entries
        self._cleanup_expired()
        
        total_hits = self.stats['hits']
        total_misses = self.stats['misses']
        total_requests = total_hits + total_misses
        
        hit_rate = (total_hits / total_requests * 100) if total_requests > 0 else 0
        
        embeddings_size = sum(entry['size'] for entry in self.embeddings_cache.values())
        search_size = sum(entry['size'] for entry in self.search_cache.values())
        
        return {
            'enabled': True,
            'embeddings_cache': {
                'entries': len(self.embeddings_cache),
                'size_bytes': embeddings_size,
                'max_size': self.max_cache_size
            },
            'search_cache': {
                'entries': len(self.search_cache),
                'size_bytes': search_size,
                'max_size': self.max_cache_size
            },
            'performance': {
                'hits': total_hits,
                'misses': total_misses,
                'hit_rate_percent': round(hit_rate, 2),
                'evictions': self.stats['evictions'],
                'compressions': self.stats['compressions']
            },
            'settings': {
                'ttl_hours': self.cache_ttl_hours,
                'compression': self.compression
            }
        }
    
    def _save_cache(self):
        """
        Save cache to disk.
        """
        if not self.enabled:
            return
        
        try:
            # Save embeddings cache
            embeddings_file = self.cache_dir / 'embeddings_cache.pkl'
            with open(embeddings_file, 'wb') as f:
                pickle.dump(self.embeddings_cache, f)
            
            # Save search cache
            search_file = self.cache_dir / 'search_cache.pkl'
            with open(search_file, 'wb') as f:
                pickle.dump(self.search_cache, f)
            
            # Save metadata
            metadata_file = self.cache_dir / 'cache_metadata.json'
            metadata = {
                'stats': self.stats,
                'last_saved': datetime.now().isoformat(),
                'config': self.config
            }
            with open(metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2)
                
        except Exception as e:
            logger.error(f"Failed to save cache: {e}")
    
    def _load_cache(self):
        """
        Load cache from disk.
        """
        if not self.enabled:
            return
        
        try:
            # Load embeddings cache
            embeddings_file = self.cache_dir / 'embeddings_cache.pkl'
            if embeddings_file.exists():
                with open(embeddings_file, 'rb') as f:
                    self.embeddings_cache = pickle.load(f)
            
            # Load search cache
            search_file = self.cache_dir / 'search_cache.pkl'
            if search_file.exists():
                with open(search_file, 'rb') as f:
                    self.search_cache = pickle.load(f)
            
            # Load metadata
            metadata_file = self.cache_dir / 'cache_metadata.json'
            if metadata_file.exists():
                with open(metadata_file, 'r') as f:
                    metadata = json.load(f)
                    if 'stats' in metadata:
                        self.stats.update(metadata['stats'])
                    
        except Exception as e:
            logger.error(f"Failed to load cache: {e}")
            # Reset caches on load failure
            self.embeddings_cache = {}
            self.search_cache = {}
    
    def close(self):
        """
        Close the cache manager and save cache to disk.
        """
        try:
            if self.enabled:
                self._save_cache()
                logger.info("Cache manager closed and cache saved")
        except Exception as e:
            logger.warning(f"Error during cache manager cleanup: {e}")
    
    def __del__(self):
        """
        Save cache when object is destroyed.
        """
        if self.enabled:
            self._save_cache()
