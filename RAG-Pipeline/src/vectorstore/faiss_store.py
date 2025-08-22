"""
FAISS vector store implementation for RAG Pipeline.

This module provides vector storage functionality using FAISS for efficient
similarity search and retrieval.
"""

import os
import pickle
import numpy as np
from typing import List, Dict, Optional, Any
from pathlib import Path
import logging

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    logging.warning("FAISS not available. Install with: pip install faiss-cpu")

from .base_store import BaseVectorStore, SearchResult

logger = logging.getLogger(__name__)


class FAISSVectorStore(BaseVectorStore):
    """FAISS-based vector store for efficient similarity search."""
    
    def __init__(self, config: Dict):
        """
        Initialize the FAISS vector store.
        
        Args:
            config: Configuration dictionary with vector store parameters
        """
        if not FAISS_AVAILABLE:
            raise ImportError("FAISS is required for vector store functionality")
        
        self.index_type = config.get('index_type', 'IndexFlatIP')
        self.normalize_vectors = config.get('normalize_vectors', True)
        self.persist_directory = Path(config.get('persist_directory', 'data/vectorstore/'))
        self.collection_name = config.get('collection_name', 'prepper_documents')
        
        # Initialize storage
        self.index = None
        self.chunk_ids = []
        self.texts = []
        self.metadata = []
        self.dimension = None
        self.is_trained = False
        
        # Create persist directory
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Initialized FAISSVectorStore with index_type: {self.index_type}")
    
    def _create_index(self, dimension: int) -> faiss.Index:
        """Create a FAISS index based on configuration."""
        if self.index_type == 'IndexFlatIP':
            # Inner product index (for normalized vectors)
            index = faiss.IndexFlatIP(dimension)
        elif self.index_type == 'IndexFlatL2':
            # L2 distance index
            index = faiss.IndexFlatL2(dimension)
        elif self.index_type == 'IndexIVFFlat':
            # IVF index for larger datasets
            nlist = min(4096, max(1, len(self.chunk_ids) // 30))  # Number of clusters
            quantizer = faiss.IndexFlatIP(dimension)
            index = faiss.IndexIVFFlat(quantizer, dimension, nlist)
        else:
            # Default to flat IP index
            index = faiss.IndexFlatIP(dimension)
        
        return index
    
    def add_documents(self, chunk_ids: List[str], texts: List[str], 
                     embeddings: np.ndarray, metadata: List[Dict]) -> None:
        """
        Add documents to the vector store.
        
        Args:
            chunk_ids: List of unique chunk identifiers
            texts: List of text content for each chunk
            embeddings: Array of embeddings for each chunk
            metadata: List of metadata dictionaries for each chunk
        """
        if len(chunk_ids) != len(texts) or len(texts) != len(embeddings) or len(embeddings) != len(metadata):
            raise ValueError("All input lists must have the same length")
        
        if len(chunk_ids) == 0:
            return
        
        # Initialize index if not exists
        if self.index is None:
            self.dimension = embeddings.shape[1]
            self.index = self._create_index(self.dimension)
            logger.info(f"Created FAISS index with dimension {self.dimension}")
        
        # Normalize vectors if required
        if self.normalize_vectors:
            faiss.normalize_L2(embeddings)
        
        # Add to index
        if not self.is_trained and hasattr(self.index, 'is_trained') and not self.index.is_trained:
            # Train IVF index if needed
            if len(self.chunk_ids) >= 100:  # Need some data to train
                self.index.train(embeddings)
                self.is_trained = True
                logger.info("Trained FAISS index")
        
        self.index.add(embeddings.astype(np.float32))
        
        # Store metadata
        self.chunk_ids.extend(chunk_ids)
        self.texts.extend(texts)
        self.metadata.extend(metadata)
        
        logger.info(f"Added {len(chunk_ids)} documents to vector store. "
                   f"Total documents: {len(self.chunk_ids)}")
    
    def search(self, query_embedding: np.ndarray, top_k: int = 5, 
              score_threshold: Optional[float] = None) -> List[SearchResult]:
        """
        Search for similar documents.
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of top results to return
            score_threshold: Minimum similarity score threshold
            
        Returns:
            List of SearchResult objects
        """
        if self.index is None or len(self.chunk_ids) == 0:
            return []
        
        # Normalize query if required
        if self.normalize_vectors:
            query_embedding = query_embedding / np.linalg.norm(query_embedding)
        
        # Search
        query_embedding = query_embedding.reshape(1, -1).astype(np.float32)
        scores, indices = self.index.search(query_embedding, min(top_k, len(self.chunk_ids)))
        
        # Convert to results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:  # FAISS returns -1 for invalid indices
                continue
            
            if score_threshold is not None and score < score_threshold:
                continue
            
            results.append(SearchResult(
                chunk_id=self.chunk_ids[idx],
                text=self.texts[idx],
                score=float(score),
                metadata=self.metadata[idx]
            ))
        
        return results
    
    def get_document(self, chunk_id: str) -> Optional[SearchResult]:
        """
        Retrieve a specific document by chunk ID.
        
        Args:
            chunk_id: Unique chunk identifier
            
        Returns:
            SearchResult if found, None otherwise
        """
        try:
            idx = self.chunk_ids.index(chunk_id)
            return SearchResult(
                chunk_id=self.chunk_ids[idx],
                text=self.texts[idx],
                score=1.0,  # Perfect match
                metadata=self.metadata[idx]
            )
        except ValueError:
            return None
    
    def delete_document(self, chunk_id: str) -> bool:
        """
        Delete a document from the vector store.
        
        Note: FAISS doesn't support efficient deletion, so this is a simplified implementation.
        For production use, consider rebuilding the index or using a different approach.
        
        Args:
            chunk_id: Unique chunk identifier
            
        Returns:
            True if deleted, False if not found
        """
        try:
            idx = self.chunk_ids.index(chunk_id)
            
            # Remove from metadata
            del self.chunk_ids[idx]
            del self.texts[idx]
            del self.metadata[idx]
            
            # Note: FAISS doesn't support efficient deletion
            # In a real implementation, you might want to rebuild the index
            logger.warning("Document deletion in FAISS requires index rebuild. "
                          "Consider using a different vector store for frequent deletions.")
            
            return True
        except ValueError:
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the vector store.
        
        Returns:
            Dictionary with statistics
        """
        stats = {
            'total_documents': len(self.chunk_ids),
            'index_type': self.index_type,
            'dimension': self.dimension,
            'is_trained': self.is_trained
        }
        
        if self.index is not None:
            stats['index_size'] = self.index.ntotal
        
        return stats
    
    def save(self, path: str) -> None:
        """
        Save the vector store to disk.
        
        Args:
            path: Path to save the vector store
        """
        save_path = Path(path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        if self.index is not None:
            faiss.write_index(self.index, str(save_path / 'faiss.index'))
        
        # Save metadata
        metadata = {
            'chunk_ids': self.chunk_ids,
            'texts': self.texts,
            'metadata': self.metadata,
            'dimension': self.dimension,
            'is_trained': self.is_trained,
            'index_type': self.index_type,
            'normalize_vectors': self.normalize_vectors
        }
        
        with open(save_path / 'metadata.pkl', 'wb') as f:
            pickle.dump(metadata, f)
        
        logger.info(f"Saved vector store to {path}")
    
    def load(self, path: str) -> None:
        """
        Load the vector store from disk.
        
        Args:
            path: Path to load the vector store from
        """
        load_path = Path(path)
        
        # Load FAISS index
        index_path = load_path / 'faiss.index'
        if index_path.exists():
            self.index = faiss.read_index(str(index_path))
        
        # Load metadata
        metadata_path = load_path / 'metadata.pkl'
        if metadata_path.exists():
            with open(metadata_path, 'rb') as f:
                metadata = pickle.load(f)
            
            self.chunk_ids = metadata['chunk_ids']
            self.texts = metadata['texts']
            self.metadata = metadata['metadata']
            self.dimension = metadata['dimension']
            self.is_trained = metadata['is_trained']
            self.index_type = metadata.get('index_type', 'IndexFlatIP')
            self.normalize_vectors = metadata.get('normalize_vectors', True)
        
        logger.info(f"Loaded vector store from {path}. "
                   f"Total documents: {len(self.chunk_ids)}")
    
    def clear(self) -> None:
        """Clear all documents from the vector store."""
        self.index = None
        self.chunk_ids = []
        self.texts = []
        self.metadata = []
        self.dimension = None
        self.is_trained = False
        
        logger.info("Cleared vector store")
    
    def close(self) -> None:
        """Close the vector store and free resources."""
        try:
            # Save the current state before closing
            if self.index is not None and len(self.chunk_ids) > 0:
                self.save(str(self.persist_directory))
                logger.info("Saved vector store state before closing")
            
            # Clear resources
            self.index = None
            self.chunk_ids = []
            self.texts = []
            self.metadata = []
            self.dimension = None
            self.is_trained = False
            
            logger.info("Vector store closed successfully")
            
        except Exception as e:
            logger.warning(f"Error during vector store cleanup: {e}")
    
    def get_size(self) -> int:
        """Get the number of documents in the vector store."""
        return len(self.chunk_ids)




