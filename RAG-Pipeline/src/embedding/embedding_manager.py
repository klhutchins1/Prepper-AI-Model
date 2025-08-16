"""
Embedding manager for RAG Pipeline.

This module provides functionality to generate embeddings for text chunks
using sentence-transformers models.
"""

import os
import torch
import numpy as np
from typing import List, Dict, Optional, Union
from pathlib import Path
import logging
from tqdm import tqdm

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logging.warning("sentence-transformers not available. Install with: pip install sentence-transformers")

from .chunking import TextChunk

logger = logging.getLogger(__name__)


class EmbeddingManager:
    """Manages text embedding generation using sentence-transformers."""
    
    def __init__(self, config: Dict):
        """
        Initialize the embedding manager.
        
        Args:
            config: Configuration dictionary with embedding parameters
        """
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError("sentence-transformers is required for embedding functionality")
        
        self.model_name = config.get('model_name', 'all-MiniLM-L6-v2')
        self.model_path = Path(config.get('model_path', 'models/embeddings/'))
        # keep batch small to limit RAM
        self.batch_size = max(4, int(config.get('batch_size', 8)))
        self.max_length = config.get('max_length', 512)
        self.normalize_embeddings = config.get('normalize_embeddings', True)
        self.device = self._get_device(config.get('device', 'auto'))
        
        # Initialize the model
        self.model = self._load_model()
        
        logger.info(f"Initialized EmbeddingManager with model: {self.model_name}")
        logger.info(f"Device: {self.device}, Batch size: {self.batch_size}")
    
    def _get_device(self, device_config: str) -> torch.device:
        """Determine the best device to use for embedding generation."""
        if device_config == 'auto':
            if torch.cuda.is_available():
                return torch.device('cuda')
            elif torch.backends.mps.is_available():
                return torch.device('mps')
            else:
                return torch.device('cpu')
        else:
            return torch.device(device_config)
    
    def _load_model(self) -> SentenceTransformer:
        """Load the sentence transformer model."""
        try:
            # Try to load from local path first
            if self.model_path.exists() and (self.model_path / self.model_name).exists():
                model_path = self.model_path / self.model_name
                logger.info(f"Loading model from local path: {model_path}")
                model = SentenceTransformer(str(model_path))
            else:
                # Download from HuggingFace
                logger.info(f"Downloading model: {self.model_name}")
                model = SentenceTransformer(self.model_name)
                
                # Save locally for future use
                self.model_path.mkdir(parents=True, exist_ok=True)
                model.save(str(self.model_path / self.model_name))
                logger.info(f"Model saved to: {self.model_path / self.model_name}")
            
            model.to(self.device)
            return model
            
        except Exception as e:
            logger.error(f"Failed to load model {self.model_name}: {e}")
            raise
    
    def generate_embeddings(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            show_progress: Whether to show progress bar
            
        Returns:
            numpy array of embeddings
        """
        if not texts:
            return np.array([])
        
        # Filter out empty texts
        valid_texts = [text.strip() for text in texts if text.strip()]
        
        if not valid_texts:
            return np.array([])
        
        logger.info(f"Generating embeddings for {len(valid_texts)} texts")
        
        try:
            # Generate embeddings in batches
            embeddings = []
            
            if show_progress:
                iterator = tqdm(range(0, len(valid_texts), self.batch_size), 
                              desc="Generating embeddings")
            else:
                iterator = range(0, len(valid_texts), self.batch_size)
            
            for i in iterator:
                batch_texts = valid_texts[i:i + self.batch_size]
                # encode smaller sub-batches to reduce peak memory
                batch_embeddings = self.model.encode(
                    batch_texts,
                    batch_size=min(len(batch_texts), self.batch_size),
                    show_progress_bar=False,
                    normalize_embeddings=self.normalize_embeddings,
                    max_length=self.max_length,
                    convert_to_numpy=True
                )
                embeddings.append(batch_embeddings)
            
            # Concatenate all batches
            all_embeddings = np.vstack(embeddings)
            
            logger.info(f"Generated {len(all_embeddings)} embeddings with shape {all_embeddings.shape}")
            return all_embeddings
            
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise
    
    def generate_embeddings_for_chunks(self, chunks: List[TextChunk], 
                                     show_progress: bool = True) -> Dict[str, np.ndarray]:
        """
        Generate embeddings for text chunks with metadata.
        
        Args:
            chunks: List of TextChunk objects
            show_progress: Whether to show progress bar
            
        Returns:
            Dictionary mapping chunk IDs to embeddings
        """
        if not chunks:
            return {}
        
        # Extract texts and create mapping
        texts = [chunk.text for chunk in chunks]
        chunk_ids = [chunk.chunk_id for chunk in chunks]
        
        # Generate embeddings
        embeddings = self.generate_embeddings(texts, show_progress)
        
        # Create mapping
        chunk_embeddings = {}
        for chunk_id, embedding in zip(chunk_ids, embeddings):
            chunk_embeddings[chunk_id] = embedding
        
        return chunk_embeddings
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of the embeddings."""
        return self.model.get_sentence_embedding_dimension()
    
    def similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Cosine similarity score
        """
        if self.normalize_embeddings:
            # For normalized embeddings, cosine similarity is just dot product
            return np.dot(embedding1, embedding2)
        else:
            # Calculate cosine similarity manually
            norm1 = np.linalg.norm(embedding1)
            norm2 = np.linalg.norm(embedding2)
            if norm1 == 0 or norm2 == 0:
                return 0.0
            return np.dot(embedding1, embedding2) / (norm1 * norm2)
    
    def batch_similarity(self, query_embedding: np.ndarray, 
                        candidate_embeddings: np.ndarray) -> np.ndarray:
        """
        Calculate similarities between a query embedding and multiple candidates.
        
        Args:
            query_embedding: Query embedding vector
            candidate_embeddings: Array of candidate embedding vectors
            
        Returns:
            Array of similarity scores
        """
        if self.normalize_embeddings:
            return np.dot(candidate_embeddings, query_embedding)
        else:
            # Calculate cosine similarities
            query_norm = np.linalg.norm(query_embedding)
            candidate_norms = np.linalg.norm(candidate_embeddings, axis=1)
            
            # Avoid division by zero
            valid_mask = (query_norm > 0) & (candidate_norms > 0)
            similarities = np.zeros(len(candidate_embeddings))
            
            if valid_mask.any():
                similarities[valid_mask] = (
                    np.dot(candidate_embeddings[valid_mask], query_embedding) /
                    (query_norm * candidate_norms[valid_mask])
                )
            
            return similarities
