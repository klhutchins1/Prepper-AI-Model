#!/usr/bin/env python3
"""
Processing cache utility for tracking completed steps and enabling resume functionality.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional, Set
import hashlib
import time

logger = logging.getLogger(__name__)


class ProcessingCache:
    """Cache for tracking processing steps and enabling resume functionality."""
    
    def __init__(self, cache_dir: Path):
        """
        Initialize processing cache.
        
        Args:
            cache_dir: Directory to store cache files
        """
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = self.cache_dir / "processing_cache.json"
        self.cache_data = self._load_cache()
    
    def _load_cache(self) -> Dict[str, Any]:
        """Load cache data from file."""
        if self.cache_file.exists():
            try:
                with open(self.cache_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load cache: {e}")
        return {}
    
    def _save_cache(self):
        """Save cache data to file."""
        try:
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                json.dump(self.cache_data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Failed to save cache: {e}")
    
    def _get_file_hash(self, file_path: Path) -> str:
        """Get file hash for change detection."""
        try:
            if file_path.exists():
                # Use file size and modification time for quick hash
                stat = file_path.stat()
                content = f"{stat.st_size}_{stat.st_mtime}"
                return hashlib.md5(content.encode()).hexdigest()
        except Exception as e:
            logger.warning(f"Failed to get file hash for {file_path}: {e}")
        return ""
    
    def is_step_completed(self, file_path: Path, step_name: str) -> bool:
        """
        Check if a processing step is completed for a file.
        
        Args:
            file_path: Path to the file being processed
            step_name: Name of the processing step
            
        Returns:
            True if step is completed, False otherwise
        """
        file_key = str(file_path.absolute())
        file_hash = self._get_file_hash(file_path)
        
        if file_key not in self.cache_data:
            return False
        
        file_cache = self.cache_data[file_key]
        
        # Check if file has changed
        if file_cache.get('file_hash') != file_hash:
            logger.info(f"File {file_path.name} has changed, invalidating cache")
            return False
        
        # Check if step is completed
        completed_steps = file_cache.get('completed_steps', [])
        return step_name in completed_steps
    
    def mark_step_completed(self, file_path: Path, step_name: str, metadata: Optional[Dict[str, Any]] = None):
        """
        Mark a processing step as completed.
        
        Args:
            file_path: Path to the file being processed
            step_name: Name of the processing step
            metadata: Optional metadata about the step
        """
        file_key = str(file_path.absolute())
        file_hash = self._get_file_hash(file_path)
        
        if file_key not in self.cache_data:
            self.cache_data[file_key] = {
                'file_hash': file_hash,
                'completed_steps': [],
                'step_metadata': {},
                'last_updated': time.time()
            }
        
        file_cache = self.cache_data[file_key]
        file_cache['file_hash'] = file_hash
        file_cache['last_updated'] = time.time()
        
        if step_name not in file_cache['completed_steps']:
            file_cache['completed_steps'].append(step_name)
        
        if metadata:
            file_cache['step_metadata'][step_name] = metadata
        
        self._save_cache()
        logger.info(f"Marked step '{step_name}' as completed for {file_path.name}")
    
    def get_step_metadata(self, file_path: Path, step_name: str) -> Optional[Dict[str, Any]]:
        """
        Get metadata for a completed step.
        
        Args:
            file_path: Path to the file
            step_name: Name of the processing step
            
        Returns:
            Step metadata or None if not found
        """
        file_key = str(file_path.absolute())
        if file_key in self.cache_data:
            return self.cache_data[file_key].get('step_metadata', {}).get(step_name)
        return None
    
    def get_completed_steps(self, file_path: Path) -> Set[str]:
        """
        Get all completed steps for a file.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Set of completed step names
        """
        file_key = str(file_path.absolute())
        if file_key in self.cache_data:
            return set(self.cache_data[file_key].get('completed_steps', []))
        return set()
    
    def clear_file_cache(self, file_path: Path):
        """Clear cache for a specific file."""
        file_key = str(file_path.absolute())
        if file_key in self.cache_data:
            del self.cache_data[file_key]
            self._save_cache()
            logger.info(f"Cleared cache for {file_path.name}")
    
    def clear_all_cache(self):
        """Clear all cache data."""
        self.cache_data = {}
        self._save_cache()
        logger.info("Cleared all processing cache")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        total_files = len(self.cache_data)
        total_steps = sum(len(file_cache.get('completed_steps', [])) 
                         for file_cache in self.cache_data.values())
        
        step_counts = {}
        for file_cache in self.cache_data.values():
            for step in file_cache.get('completed_steps', []):
                step_counts[step] = step_counts.get(step, 0) + 1
        
        return {
            'total_files': total_files,
            'total_steps': total_steps,
            'step_counts': step_counts,
            'cache_size_mb': self.cache_file.stat().st_size / (1024 * 1024) if self.cache_file.exists() else 0
        }


def get_processing_cache(cache_dir: Path) -> ProcessingCache:
    """
    Get processing cache instance.
    
    Args:
        cache_dir: Directory to store cache files
        
    Returns:
        ProcessingCache instance
    """
    return ProcessingCache(cache_dir)








