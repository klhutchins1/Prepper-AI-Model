"""
BM25 Sparse Retrieval Implementation.

This module provides BM25-based sparse retrieval for text search,
complementing the dense retrieval methods.
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass
import numpy as np
from rank_bm25 import BM25Okapi
import re
from collections import Counter

logger = logging.getLogger(__name__)


@dataclass
class BM25SearchResult:
    """Result from BM25 search."""
    chunk_id: str
    text: str
    score: float
    metadata: Dict[str, Any]
    rank: int


class BM25Retriever:
    """
    BM25-based sparse retrieval system.
    
    BM25 is a bag-of-words retrieval function that ranks documents based on
    the query terms appearing in each document, regardless of the proximity
    of the terms within the document.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize BM25 retriever.
        
        Args:
            config: Configuration dictionary containing BM25 parameters
        """
        self.config = config
        self.bm25_params = config.get('bm25', {})
        self.k1 = self.bm25_params.get('k1', 1.5)  # BM25 parameter k1
        self.b = self.bm25_params.get('b', 0.75)   # BM25 parameter b
        
        # BM25 model and document storage
        self.bm25_model: Optional[BM25Okapi] = None
        self.documents: List[Dict] = []
        self.document_ids: List[str] = []
        
        # Tokenization settings
        self.tokenization = config.get('tokenization', {})
        self.lowercase = self.tokenization.get('lowercase', True)
        self.remove_punctuation = self.tokenization.get('remove_punctuation', True)
        self.min_token_length = self.tokenization.get('min_token_length', 2)
        self.enable_phrase_boost = self.tokenization.get('enable_phrase_boost', False)
        self.phrase_boost = float(self.tokenization.get('phrase_boost', 1.0))
        
        logger.info(f"Initialized BM25 retriever with k1={self.k1}, b={self.b}")
    
    def _tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words.
        
        Args:
            text: Input text to tokenize
            
        Returns:
            List of tokens
        """
        if self.lowercase:
            text = text.lower()
        
        if self.remove_punctuation:
            # Remove punctuation but keep apostrophes for contractions
            text = re.sub(r'[^\w\s\']', ' ', text)
        
        # Split on whitespace and filter tokens
        tokens = text.split()
        tokens = [token for token in tokens if len(token) >= self.min_token_length]
        
        return tokens
    
    def _preprocess_documents(self, documents: List[Dict]) -> List[List[str]]:
        """
        Preprocess documents for BM25 indexing.
        
        Args:
            documents: List of document dictionaries with 'text' field
            
        Returns:
            List of tokenized documents
        """
        tokenized_docs = []
        
        for doc in documents:
            text = doc.get('text', '')
            tokens = self._tokenize(text)
            tokenized_docs.append(tokens)
        
        return tokenized_docs
    
    def add_documents(self, documents: List[Dict]) -> None:
        """
        Add documents to the BM25 index.
        
        Args:
            documents: List of document dictionaries with 'text' and 'chunk_id' fields
        """
        if not documents:
            logger.warning("No documents provided to add_documents")
            return
        
        # Store original documents
        self.documents = documents
        self.document_ids = [doc.get('chunk_id', f'doc_{i}') for i, doc in enumerate(documents)]
        
        # Preprocess documents for BM25
        tokenized_docs = self._preprocess_documents(documents)
        
        # Create BM25 model
        self.bm25_model = BM25Okapi(
            tokenized_docs,
            k1=self.k1,
            b=self.b
        )
        
        logger.info(f"Added {len(documents)} documents to BM25 index")
    
    def search(self, query: str, top_k: int = 5, score_threshold: Optional[float] = None) -> List[BM25SearchResult]:
        """
        Search documents using BM25.
        
        Args:
            query: Search query string
            top_k: Number of top results to return
            score_threshold: Minimum score threshold (optional)
            
        Returns:
            List of BM25SearchResult objects
        """
        if self.bm25_model is None:
            logger.error("BM25 model not initialized. Call add_documents first.")
            return []
        
        # Tokenize query
        query_tokens = self._tokenize(query)
        
        if not query_tokens:
            logger.warning("Query tokenization resulted in no tokens")
            return []
        
        # Get BM25 scores
        scores = self.bm25_model.get_scores(query_tokens)
        
        # Optional phrase boosting: exact phrase occurrences get a boost
        if self.enable_phrase_boost and len(query.strip()) >= 8:
            phrase = query.lower()
            for idx, doc in enumerate(self.documents):
                text = doc.get('text', '').lower()
                if phrase in text:
                    scores[idx] = scores[idx] * self.phrase_boost
        
        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for rank, idx in enumerate(top_indices):
            score = scores[idx]
            
            # Apply score threshold if specified
            if score_threshold is not None and score < score_threshold:
                continue
            
            # Get document info
            doc = self.documents[idx]
            chunk_id = doc.get('chunk_id', f'doc_{idx}')
            text = doc.get('text', '')
            metadata = doc.get('metadata', {})
            
            result = BM25SearchResult(
                chunk_id=chunk_id,
                text=text,
                score=float(score),
                metadata=metadata,
                rank=rank + 1
            )
            results.append(result)
        
        logger.info(f"BM25 search returned {len(results)} results for query: '{query}'")
        return results
    
    def get_document_frequency(self, term: str) -> int:
        """
        Get document frequency for a term.
        
        Args:
            term: Term to look up
            
        Returns:
            Number of documents containing the term
        """
        if self.bm25_model is None:
            return 0
        
        term_tokens = self._tokenize(term)
        if not term_tokens:
            return 0
        
        # Get document frequency for the first token
        return self.bm25_model.doc_freqs.get(term_tokens[0], 0)
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the BM25 index.
        
        Returns:
            Dictionary containing index statistics
        """
        if self.bm25_model is None:
            return {
                'num_documents': 0,
                'vocabulary_size': 0,
                'avg_doc_length': 0,
                'total_terms': 0
            }
        
        # Calculate statistics
        num_docs = len(self.documents)
        vocab_size = len(self.bm25_model.doc_freqs)
        
        # Calculate average document length
        doc_lengths = [len(self._tokenize(doc.get('text', ''))) for doc in self.documents]
        avg_doc_length = np.mean(doc_lengths) if doc_lengths else 0
        total_terms = sum(doc_lengths)
        
        return {
            'num_documents': num_docs,
            'vocabulary_size': vocab_size,
            'avg_doc_length': float(avg_doc_length),
            'total_terms': total_terms,
            'bm25_params': {
                'k1': self.k1,
                'b': self.b
            }
        }
    
    def save(self, path: str) -> None:
        """
        Save BM25 index to disk.
        
        Args:
            path: Path to save the index
        """
        if self.bm25_model is None:
            logger.error("No BM25 model to save")
            return
        
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save documents and metadata
        data = {
            'documents': self.documents,
            'document_ids': self.document_ids,
            'config': self.config,
            'bm25_params': {
                'k1': self.k1,
                'b': self.b
            }
        }
        
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved BM25 index to {path}")
    
    def load(self, path: str) -> None:
        """
        Load BM25 index from disk.
        
        Args:
            path: Path to load the index from
        """
        load_path = Path(path)
        
        if not load_path.exists():
            logger.error(f"BM25 index file not found: {path}")
            return
        
        with open(load_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Restore documents and configuration
        self.documents = data['documents']
        self.document_ids = data['document_ids']
        self.config = data['config']
        
        # Restore BM25 parameters
        bm25_params = data.get('bm25_params', {})
        self.k1 = bm25_params.get('k1', 1.5)
        self.b = bm25_params.get('b', 0.75)
        
        # Rebuild BM25 model
        tokenized_docs = self._preprocess_documents(self.documents)
        self.bm25_model = BM25Okapi(
            tokenized_docs,
            k1=self.k1,
            b=self.b
        )
        
        logger.info(f"Loaded BM25 index from {path} with {len(self.documents)} documents")
    
    def clear(self) -> None:
        """Clear the BM25 index."""
        self.bm25_model = None
        self.documents = []
        self.document_ids = []
        logger.info("Cleared BM25 index")
