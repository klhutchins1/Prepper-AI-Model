"""
Response Cache for Inference Engine.

This module provides caching functionality for generated responses to improve
performance and reduce redundant computations.
"""

import os
import json
import time
import logging
import hashlib
from typing import Dict, Any, Optional
from collections import OrderedDict

logger = logging.getLogger(__name__)

class ResponseCache:
    """Cache for generated responses."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize the response cache.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.cache_config = config.get('caching', {})
        
        # Cache storage
        self.cache = OrderedDict()
        self.cache_size = self.cache_config.get('cache_size', 1000)
        self.cache_ttl_hours = self.cache_config.get('cache_ttl_hours', 24)
        
        # Statistics
        self.stats = {
            'hits': 0,
            'misses': 0,
            'evictions': 0,
            'size': 0
        }
        
        logger.info(f"ResponseCache initialized with size {self.cache_size} and TTL {self.cache_ttl_hours}h")
    
    def get(self, key: str) -> Optional[Dict[str, Any]]:
        """Get a cached response.
        
        Args:
            key: Cache key
            
        Returns:
            Cached response data or None if not found/expired
        """
        if key not in self.cache:
            self.stats['misses'] += 1
            return None
        
        # Get cached item
        cached_item = self.cache[key]
        
        # Check if expired
        if self._is_expired(cached_item):
            del self.cache[key]
            self.stats['evictions'] += 1
            self.stats['misses'] += 1
            return None
        
        # Move to end (LRU)
        self.cache.move_to_end(key)
        
        # Update statistics
        self.stats['hits'] += 1
        
        logger.debug(f"Cache hit for key: {key[:20]}...")
        return cached_item['data']
    
    def set(self, key: str, data: Dict[str, Any]) -> bool:
        """Set a cached response.
        
        Args:
            key: Cache key
            data: Response data to cache
            
        Returns:
            True if successfully cached, False otherwise
        """
        try:
            # Check if key already exists
            if key in self.cache:
                # Update existing entry
                self.cache[key]['data'] = data
                self.cache[key]['timestamp'] = time.time()
                self.cache.move_to_end(key)
                logger.debug(f"Updated cache entry for key: {key[:20]}...")
                return True
            
            # Check if cache is full
            if len(self.cache) >= self.cache_size:
                self._evict_oldest()
            
            # Add new entry
            self.cache[key] = {
                'data': data,
                'timestamp': time.time()
            }
            
            # Update statistics
            self.stats['size'] = len(self.cache)
            
            logger.debug(f"Cached response for key: {key[:20]}...")
            return True
            
        except Exception as e:
            logger.error(f"Failed to cache response: {e}")
            return False
    
    def _is_expired(self, cached_item: Dict[str, Any]) -> bool:
        """Check if a cached item is expired.
        
        Args:
            cached_item: Cached item to check
            
        Returns:
            True if expired, False otherwise
        """
        timestamp = cached_item.get('timestamp', 0)
        current_time = time.time()
        max_age = self.cache_ttl_hours * 3600  # Convert hours to seconds
        
        return (current_time - timestamp) > max_age
    
    def _evict_oldest(self):
        """Evict the oldest cache entry."""
        if self.cache:
            oldest_key = next(iter(self.cache))
            del self.cache[oldest_key]
            self.stats['evictions'] += 1
            logger.debug(f"Evicted oldest cache entry: {oldest_key[:20]}...")
    
    def clear(self):
        """Clear all cached responses."""
        self.cache.clear()
        self.stats['size'] = 0
        self.stats['evictions'] += len(self.cache)
        logger.info("Response cache cleared")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics.
        
        Returns:
            Dictionary with cache statistics
        """
        # Calculate hit rate
        total_requests = self.stats['hits'] + self.stats['misses']
        hit_rate = self.stats['hits'] / total_requests if total_requests > 0 else 0
        
        stats = {
            'size': self.stats['size'],
            'max_size': self.cache_size,
            'hits': self.stats['hits'],
            'misses': self.stats['misses'],
            'evictions': self.stats['evictions'],
            'hit_rate': hit_rate,
            'ttl_hours': self.cache_ttl_hours
        }
        
        return stats
    
    def cleanup_expired(self) -> int:
        """Remove expired entries from cache.
        
        Returns:
            Number of entries removed
        """
        expired_keys = []
        
        for key, item in self.cache.items():
            if self._is_expired(item):
                expired_keys.append(key)
        
        for key in expired_keys:
            del self.cache[key]
            self.stats['evictions'] += 1
        
        self.stats['size'] = len(self.cache)
        
        if expired_keys:
            logger.info(f"Cleaned up {len(expired_keys)} expired cache entries")
        
        return len(expired_keys)
    
    def save_to_disk(self, filepath: str) -> bool:
        """Save cache to disk.
        
        Args:
            filepath: Path to save cache file
            
        Returns:
            True if save successful, False otherwise
        """
        try:
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            
            # Prepare data for saving
            cache_data = {
                'cache': dict(self.cache),
                'stats': self.stats,
                'config': {
                    'cache_size': self.cache_size,
                    'cache_ttl_hours': self.cache_ttl_hours
                }
            }
            
            with open(filepath, 'w') as f:
                json.dump(cache_data, f, indent=2)
            
            logger.info(f"Cache saved to disk: {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save cache to disk: {e}")
            return False
    
    def load_from_disk(self, filepath: str) -> bool:
        """Load cache from disk.
        
        Args:
            filepath: Path to load cache file from
            
        Returns:
            True if load successful, False otherwise
        """
        try:
            if not os.path.exists(filepath):
                logger.warning(f"Cache file not found: {filepath}")
                return False
            
            with open(filepath, 'r') as f:
                cache_data = json.load(f)
            
            # Load cache entries
            self.cache = OrderedDict(cache_data.get('cache', {}))
            
            # Load statistics
            self.stats = cache_data.get('stats', self.stats)
            
            # Load configuration
            config = cache_data.get('config', {})
            self.cache_size = config.get('cache_size', self.cache_size)
            self.cache_ttl_hours = config.get('cache_ttl_hours', self.cache_ttl_hours)
            
            # Clean up expired entries
            self.cleanup_expired()
            
            logger.info(f"Cache loaded from disk: {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load cache from disk: {e}")
            return False




