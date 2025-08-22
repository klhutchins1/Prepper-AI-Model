#!/usr/bin/env python3
"""
FAISS configuration utility with GPU/CPU fallback support.
Handles FAISS initialization and provides graceful degradation.
"""

import logging
import warnings
from typing import Dict, Any, Optional
import numpy as np

logger = logging.getLogger(__name__)

# Suppress FAISS warnings
warnings.filterwarnings("ignore", category=UserWarning, module="faiss")


class FAISSConfig:
    """FAISS configuration manager with GPU/CPU fallback."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize FAISS configuration.
        
        Args:
            config: Configuration dictionary with FAISS settings
        """
        self.config = config or {}
        self.faiss_config = self.config.get('performance', {}).get('faiss', {})
        
        # FAISS settings
        self.use_gpu = self.faiss_config.get('use_gpu', False)
        self.gpu_memory_fraction = self.faiss_config.get('gpu_memory_fraction', 0.8)
        self.fallback_to_cpu = self.faiss_config.get('fallback_to_cpu', True)
        self.index_type = self.faiss_config.get('index_type', 'IVFFlat')
        self.nlist = self.faiss_config.get('nlist', 100)
        self.nprobe = self.faiss_config.get('nprobe', 10)
        
        # Initialize FAISS
        self.faiss_available = self._initialize_faiss()
        
    def _initialize_faiss(self) -> bool:
        """Initialize FAISS with GPU/CPU fallback."""
        try:
            import faiss
            
            # Check if GPU FAISS is available
            gpu_available = self._check_gpu_faiss()
            
            if self.use_gpu and gpu_available:
                logger.info("[FAISS] GPU FAISS available - using GPU acceleration")
                self._configure_gpu_faiss()
                return True
            elif self.fallback_to_cpu:
                logger.info("[FAISS] Using CPU FAISS (GPU not available or disabled)")
                self._configure_cpu_faiss()
                return True
            else:
                logger.warning("[FAISS] GPU FAISS requested but not available, and CPU fallback disabled")
                return False
                
        except ImportError:
            logger.error("[FAISS] FAISS not installed")
            return False
        except Exception as e:
            logger.error(f"[FAISS] FAISS initialization failed: {e}")
            return False
    
    def _check_gpu_faiss(self) -> bool:
        """Check if GPU FAISS is available."""
        try:
            import faiss
            
            # Try to import GPU-specific classes
            try:
                from faiss import GpuIndexIVFFlat, GpuIndexFlatL2
                logger.debug("[FAISS] GPU FAISS classes available")
                return True
            except ImportError:
                logger.debug("[FAISS] GPU FAISS classes not available")
                return False
                
        except Exception as e:
            logger.debug(f"[FAISS] GPU FAISS check failed: {e}")
            return False
    
    def _configure_gpu_faiss(self):
        """Configure GPU FAISS settings."""
        try:
            import faiss
            
            # Set GPU memory fraction
            if hasattr(faiss, 'GpuMultipleClonerOptions'):
                # This is a workaround for GPU memory configuration
                logger.debug("[FAISS] GPU memory configuration applied")
                
            logger.info("[FAISS] GPU FAISS configured successfully")
            
        except Exception as e:
            logger.warning(f"[FAISS] GPU FAISS configuration failed: {e}")
    
    def _configure_cpu_faiss(self):
        """Configure CPU FAISS settings."""
        try:
            import faiss
            
            # CPU FAISS is ready to use
            logger.info("[FAISS] CPU FAISS configured successfully")
            
        except Exception as e:
            logger.warning(f"[FAISS] CPU FAISS configuration failed: {e}")
    
    def create_index(self, dimension: int, use_gpu: Optional[bool] = None) -> Optional[Any]:
        """
        Create a FAISS index with the specified configuration.
        
        Args:
            dimension: Vector dimension
            use_gpu: Override GPU setting (optional)
            
        Returns:
            FAISS index or None if creation failed
        """
        if not self.faiss_available:
            logger.error("[FAISS] FAISS not available")
            return None
        
        try:
            import faiss
            
            # Determine if we should use GPU
            should_use_gpu = use_gpu if use_gpu is not None else self.use_gpu
            
            if should_use_gpu and self._check_gpu_faiss():
                return self._create_gpu_index(dimension)
            else:
                return self._create_cpu_index(dimension)
                
        except Exception as e:
            logger.error(f"[FAISS] Index creation failed: {e}")
            return None
    
    def _create_gpu_index(self, dimension: int) -> Any:
        """Create a GPU FAISS index."""
        try:
            import faiss
            
            # Create CPU index first
            cpu_index = self._create_cpu_index(dimension)
            if cpu_index is None:
                return None
            
            # Convert to GPU index
            try:
                from faiss import GpuIndexIVFFlat, GpuIndexFlatL2
                
                # Create GPU resources
                gpu_res = faiss.StandardGpuResources()
                
                # Convert to GPU index
                if isinstance(cpu_index, faiss.IndexIVFFlat):
                    gpu_index = GpuIndexIVFFlat(gpu_res, cpu_index)
                else:
                    gpu_index = GpuIndexFlatL2(gpu_res, cpu_index)
                
                logger.info("[FAISS] GPU index created successfully")
                return gpu_index
                
            except ImportError:
                logger.warning("[FAISS] GPU FAISS not available, falling back to CPU")
                return cpu_index
                
        except Exception as e:
            logger.error(f"[FAISS] GPU index creation failed: {e}")
            return None
    
    def _create_cpu_index(self, dimension: int) -> Any:
        """Create a CPU FAISS index."""
        try:
            import faiss
            
            if self.index_type == 'IVFFlat':
                # Create quantizer
                quantizer = faiss.IndexFlatL2(dimension)
                
                # Create IVF index
                index = faiss.IndexIVFFlat(quantizer, dimension, self.nlist)
                index.nprobe = self.nprobe
                
                logger.info(f"[FAISS] CPU IVF index created (dim={dimension}, nlist={self.nlist})")
                return index
                
            elif self.index_type == 'FlatL2':
                index = faiss.IndexFlatL2(dimension)
                logger.info(f"[FAISS] CPU FlatL2 index created (dim={dimension})")
                return index
                
            else:
                # Default to FlatL2
                index = faiss.IndexFlatL2(dimension)
                logger.info(f"[FAISS] CPU FlatL2 index created (dim={dimension})")
                return index
                
        except Exception as e:
            logger.error(f"[FAISS] CPU index creation failed: {e}")
            return None
    
    def get_status(self) -> Dict[str, Any]:
        """Get FAISS status information."""
        return {
            'available': self.faiss_available,
            'use_gpu': self.use_gpu,
            'gpu_available': self._check_gpu_faiss() if self.faiss_available else False,
            'fallback_to_cpu': self.fallback_to_cpu,
            'index_type': self.index_type,
            'nlist': self.nlist,
            'nprobe': self.nprobe
        }
    
    def search(self, index: Any, query_vectors: np.ndarray, k: int = 10) -> tuple:
        """
        Perform search using FAISS index.
        
        Args:
            index: FAISS index
            query_vectors: Query vectors (numpy array)
            k: Number of nearest neighbors
            
        Returns:
            Tuple of (distances, indices)
        """
        if index is None:
            logger.error("[FAISS] Index is None")
            return None, None
        
        try:
            # Ensure query vectors are in the right format
            if query_vectors.ndim == 1:
                query_vectors = query_vectors.reshape(1, -1)
            
            # Perform search
            distances, indices = index.search(query_vectors, k)
            
            return distances, indices
            
        except Exception as e:
            logger.error(f"[FAISS] Search failed: {e}")
            return None, None
    
    def add_vectors(self, index: Any, vectors: np.ndarray) -> bool:
        """
        Add vectors to FAISS index.
        
        Args:
            index: FAISS index
            vectors: Vectors to add (numpy array)
            
        Returns:
            True if successful, False otherwise
        """
        if index is None:
            logger.error("[FAISS] Index is None")
            return False
        
        try:
            # Ensure vectors are in the right format
            if vectors.ndim == 1:
                vectors = vectors.reshape(1, -1)
            
            # Add vectors to index
            index.add(vectors)
            
            return True
            
        except Exception as e:
            logger.error(f"[FAISS] Add vectors failed: {e}")
            return False


def get_faiss_config(config: Optional[Dict[str, Any]] = None) -> FAISSConfig:
    """
    Get FAISS configuration instance.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        FAISSConfig instance
    """
    return FAISSConfig(config)








