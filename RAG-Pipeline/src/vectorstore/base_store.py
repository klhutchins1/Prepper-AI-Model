"""
Base vector store interface for RAG Pipeline.

This module defines the abstract base class for vector storage implementations.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Tuple, Any
import numpy as np
from dataclasses import dataclass


@dataclass
class SearchResult:
    """Represents a search result with metadata."""
    chunk_id: str
    text: str
    score: float
    metadata: Dict[str, Any]


class BaseVectorStore(ABC):
    """Abstract base class for vector storage implementations."""
    
    @abstractmethod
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
        pass
    
    @abstractmethod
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
        pass
    
    @abstractmethod
    def get_document(self, chunk_id: str) -> Optional[SearchResult]:
        """
        Retrieve a specific document by chunk ID.
        
        Args:
            chunk_id: Unique chunk identifier
            
        Returns:
            SearchResult if found, None otherwise
        """
        pass
    
    @abstractmethod
    def delete_document(self, chunk_id: str) -> bool:
        """
        Delete a document from the vector store.
        
        Args:
            chunk_id: Unique chunk identifier
            
        Returns:
            True if deleted, False if not found
        """
        pass
    
    @abstractmethod
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the vector store.
        
        Returns:
            Dictionary with statistics
        """
        pass
    
    @abstractmethod
    def save(self, path: str) -> None:
        """
        Save the vector store to disk.
        
        Args:
            path: Path to save the vector store
        """
        pass
    
    @abstractmethod
    def load(self, path: str) -> None:
        """
        Load the vector store from disk.
        
        Args:
            path: Path to load the vector store from
        """
        pass
    
    @abstractmethod
    def clear(self) -> None:
        """Clear all documents from the vector store."""
        pass




