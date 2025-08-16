"""
Main RAG Pipeline for Prepper-AI-Model.

This module provides the main pipeline for building and querying a RAG system
using processed documents from the document processor.
"""

import json
import logging
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

from embedding import EmbeddingManager, TextChunker
from vectorstore import FAISSVectorStore, SearchResult
from retrieval import BM25Retriever, HybridRetriever
from caching import CacheManager, QueryCache
from reranking import CrossEncoderReranker, RerankResult

logger = logging.getLogger(__name__)


class RAGPipeline:
    """Main RAG pipeline for document processing and retrieval."""
    
    def __init__(self, config_path: Optional[Path] = None):
        """
        Initialize the RAG pipeline.
        
        Args:
            config_path: Path to configuration file
        """
        # Load configuration
        if config_path is None:
            config_path = Path(__file__).parent.parent / 'config' / 'rag_config.json'
        
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        # Initialize components
        self.embedding_manager = EmbeddingManager(self.config['embedding'])
        self.chunker = TextChunker(self.config['chunking'])
        self.vector_store = FAISSVectorStore(self.config['vectorstore'])
        
        # Initialize retrieval components
        self.bm25_retriever = BM25Retriever(self.config)
        self.hybrid_retriever = HybridRetriever(self.config, self, self.bm25_retriever)
        
        # Initialize caching components
        self.cache_manager = CacheManager(self.config)
        self.query_cache = QueryCache(self.cache_manager)
        
        # Initialize re-ranking component
        self.reranker = CrossEncoderReranker(self.config)
        
        # Setup logging
        self._setup_logging()
        
        logger.info("RAG Pipeline initialized successfully")
    
    def _setup_logging(self):
        """Setup logging configuration."""
        log_config = self.config.get('logging', {})
        log_level = getattr(logging, log_config.get('level', 'INFO'))
        log_file = log_config.get('log_file', 'logs/rag_pipeline.log')
        
        # Create logs directory
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        
        # Configure logging
        logging.basicConfig(
            level=log_level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
    
    def load_documents(self, input_directory: Optional[Path] = None) -> List[Dict]:
        """
        Load processed documents from the input directory.
        
        Args:
            input_directory: Directory containing processed documents
            
        Returns:
            List of document dictionaries
        """
        if input_directory is None:
            input_directory = Path(self.config['processing']['input_directory'])
        
        documents = []
        supported_formats = self.config['processing']['supported_formats']
        
        logger.info(f"Loading documents from {input_directory}")
        
        # Find all document directories
        for doc_dir in input_directory.iterdir():
            if not doc_dir.is_dir():
                continue
            
            # Look for processed text files
            for format_suffix in supported_formats:
                text_file = doc_dir / f"{doc_dir.name}{format_suffix}"
                if text_file.exists():
                    try:
                        with open(text_file, 'r', encoding='utf-8') as f:
                            text_content = f.read()
                        
                        # Load metadata if available
                        metadata_file = doc_dir / f"{doc_dir.name}_metadata.json"
                        metadata = {}
                        if metadata_file.exists():
                            with open(metadata_file, 'r', encoding='utf-8') as f:
                                metadata = json.load(f)
                        
                        # Load quality assessment if available
                        quality_file = doc_dir / f"{doc_dir.name}_quality_assessment.json"
                        quality_data = {}
                        if quality_file.exists():
                            with open(quality_file, 'r', encoding='utf-8') as f:
                                quality_data = json.load(f)
                        
                        documents.append({
                            'id': doc_dir.name,
                            'text': text_content,
                            'metadata': metadata,
                            'quality_assessment': quality_data,
                            'source_file': str(text_file)
                        })
                        
                        logger.debug(f"Loaded document: {doc_dir.name}")
                        break  # Use first available format
                        
                    except Exception as e:
                        logger.warning(f"Failed to load document {doc_dir.name}: {e}")
                        continue
        
        logger.info(f"Loaded {len(documents)} documents")
        return documents
    
    def process_documents(self, documents: List[Dict], show_progress: bool = True) -> None:
        """
        Process documents through the RAG pipeline.
        
        Args:
            documents: List of document dictionaries
            show_progress: Whether to show progress bars
        """
        if not documents:
            logger.warning("No documents to process")
            return
        
        logger.info(f"Processing {len(documents)} documents through RAG pipeline")
        
        # Process documents in batches
        batch_size = self.config['embedding']['batch_size']
        all_chunks = []
        all_embeddings = []
        
        if show_progress:
            doc_iterator = tqdm(documents, desc="Processing documents")
        else:
            doc_iterator = documents
        
        for doc in doc_iterator:
            try:
                # Chunk the document
                chunks = self.chunker.chunk_text(
                    doc['text'], 
                    doc['id'], 
                    metadata={
                        'document_id': doc['id'],
                        'source_file': doc['source_file'],
                        **doc.get('metadata', {}),
                        'quality_assessment': doc.get('quality_assessment', {})
                    }
                )
                
                if not chunks:
                    logger.warning(f"No chunks created for document {doc['id']}")
                    continue
                
                # Generate embeddings for chunks
                chunk_embeddings = self.embedding_manager.generate_embeddings_for_chunks(
                    chunks, show_progress=False
                )
                
                # Prepare data for vector store
                chunk_ids = [chunk.chunk_id for chunk in chunks]
                texts = [chunk.text for chunk in chunks]
                embeddings = np.array([chunk_embeddings[chunk_id] for chunk_id in chunk_ids])
                metadata = [chunk.metadata for chunk in chunks]
                
                # Add to vector store
                self.vector_store.add_documents(chunk_ids, texts, embeddings, metadata)
                
                all_chunks.extend(chunks)
                
                # Prepare documents for BM25 indexing
                bm25_docs = []
                for chunk in chunks:
                    bm25_docs.append({
                        'chunk_id': chunk.chunk_id,
                        'text': chunk.text,
                        'metadata': chunk.metadata
                    })
                
                # Add to BM25 index
                self.bm25_retriever.add_documents(bm25_docs)
                
            except Exception as e:
                logger.error(f"Failed to process document {doc['id']}: {e}")
                continue
        
        logger.info(f"Successfully processed {len(all_chunks)} chunks")
    
    @property
    def _cached_search(self):
        """Cached version of dense search."""
        return self.query_cache.cache_query('dense')(self._search_dense_impl)
    
    def _search_dense_impl(self, query: str, top_k: int = 5, 
                          score_threshold: Optional[float] = None) -> List[SearchResult]:
        """
        Internal implementation of dense search (without caching).
        
        Args:
            query: Search query
            top_k: Number of top results to return
            score_threshold: Minimum similarity score threshold
            
        Returns:
            List of SearchResult objects
        """
        if score_threshold is None:
            score_threshold = self.config['retrieval']['similarity_threshold']
        
        # Check cache for query embedding
        query_embedding = self.cache_manager.get_cached_embedding(query)
        if query_embedding is None:
            query_embedding = self.embedding_manager.generate_embeddings([query], show_progress=False)[0]
            self.cache_manager.cache_embedding(query, query_embedding)
        
        # Search vector store
        results = self.vector_store.search(
            query_embedding, 
            top_k=top_k, 
            score_threshold=score_threshold
        )
        
        return results
    
    def search(self, query: str, top_k: int = 5, 
              score_threshold: Optional[float] = None) -> List[SearchResult]:
        """
        Search for relevant documents using dense retrieval with caching.
        
        Args:
            query: Search query
            top_k: Number of top results to return
            score_threshold: Minimum similarity score threshold
            
        Returns:
            List of SearchResult objects
        """
        results = self._cached_search(query, top_k, score_threshold)
        logger.info(f"Dense search returned {len(results)} results for query: {query}")
        return results
    
    @property
    def _cached_search_bm25(self):
        """Cached version of BM25 search."""
        return self.query_cache.cache_query('bm25')(self._search_bm25_impl)
    
    def _search_bm25_impl(self, query: str, top_k: int = 5, 
                         score_threshold: Optional[float] = None):
        """
        Internal implementation of BM25 search (without caching).
        
        Args:
            query: Search query
            top_k: Number of top results to return
            score_threshold: Minimum score threshold
            
        Returns:
            List of BM25SearchResult objects
        """
        return self.bm25_retriever.search(query, top_k=top_k, score_threshold=score_threshold)
    
    def search_bm25(self, query: str, top_k: int = 5, 
                   score_threshold: Optional[float] = None):
        """
        Search for relevant documents using BM25 sparse retrieval with caching.
        
        Args:
            query: Search query
            top_k: Number of top results to return
            score_threshold: Minimum score threshold
            
        Returns:
            List of BM25SearchResult objects
        """
        results = self._cached_search_bm25(query, top_k, score_threshold)
        logger.info(f"BM25 search returned {len(results)} results for query: {query}")
        return results
    
    @property
    def _cached_search_hybrid(self):
        """Cached version of hybrid search."""
        return self.query_cache.cache_query('hybrid')(self._search_hybrid_impl)
    
    def _search_hybrid_impl(self, query: str, top_k: int = 5, 
                           score_threshold: Optional[float] = None):
        """
        Internal implementation of hybrid search (without caching).
        
        Args:
            query: Search query
            top_k: Number of top results to return
            score_threshold: Minimum combined score threshold
            
        Returns:
            List of HybridSearchResult objects
        """
        return self.hybrid_retriever.search(query, top_k=top_k, score_threshold=score_threshold)
    
    def search_hybrid(self, query: str, top_k: int = 5, 
                     score_threshold: Optional[float] = None):
        """
        Search for relevant documents using hybrid retrieval with caching.
        
        Args:
            query: Search query
            top_k: Number of top results to return
            score_threshold: Minimum combined score threshold
            
        Returns:
            List of HybridSearchResult objects
        """
        results = self._cached_search_hybrid(query, top_k, score_threshold)
        logger.info(f"Hybrid search returned {len(results)} results for query: {query}")
        return results
    
    @property
    def _cached_search_rerank(self):
        """Cached version of re-ranked search."""
        return self.query_cache.cache_query('rerank')(self._search_rerank_impl)
    
    def _search_rerank_impl(self, query: str, top_k: int = 5, 
                           score_threshold: Optional[float] = None,
                           base_method: str = 'hybrid') -> List[RerankResult]:
        """
        Internal implementation of re-ranked search (without caching).
        
        Args:
            query: Search query
            top_k: Number of top results to return after re-ranking
            score_threshold: Minimum score threshold
            base_method: Base retrieval method ('dense', 'bm25', 'hybrid')
            
        Returns:
            List of RerankResult objects
        """
        # Get base results from specified method
        if base_method == 'dense':
            base_results = self._search_dense_impl(query, top_k * 3, score_threshold)
        elif base_method == 'bm25':
            base_results = self._search_bm25_impl(query, top_k * 3, score_threshold)
        elif base_method == 'hybrid':
            base_results = self._search_hybrid_impl(query, top_k * 3, score_threshold)
        else:
            logger.error(f"Unknown base method for re-ranking: {base_method}")
            return []
        
        # Apply re-ranking
        reranked_results = self.reranker.rerank(query, base_results, top_k)
        
        return reranked_results
    
    def search_rerank(self, query: str, top_k: int = 5, 
                     score_threshold: Optional[float] = None,
                     base_method: str = 'hybrid') -> List[RerankResult]:
        """
        Search for relevant documents using re-ranked retrieval with caching.
        
        Args:
            query: Search query
            top_k: Number of top results to return after re-ranking
            score_threshold: Minimum score threshold
            base_method: Base retrieval method ('dense', 'bm25', 'hybrid')
            
        Returns:
            List of RerankResult objects
        """
        results = self._cached_search_rerank(query, top_k, score_threshold, base_method)
        logger.info(f"Re-ranked search returned {len(results)} results for query: {query} (base: {base_method})")
        return results
    
    def get_document_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the processed documents.
        
        Returns:
            Dictionary with statistics
        """
        stats = self.vector_store.get_stats()
        stats['embedding_dimension'] = self.embedding_manager.get_embedding_dimension()
        
        # Add BM25 statistics
        bm25_stats = self.bm25_retriever.get_stats()
        stats['bm25'] = bm25_stats
        
        # Add hybrid statistics
        hybrid_stats = self.hybrid_retriever.get_stats()
        stats['hybrid'] = hybrid_stats
        
        # Add cache statistics
        cache_stats = self.cache_manager.get_cache_stats()
        stats['caching'] = cache_stats
        
        # Add re-ranking statistics
        rerank_stats = self.reranker.get_stats()
        stats['reranking'] = rerank_stats
        
        return stats
    
    def save_vector_store(self, path: Optional[str] = None) -> None:
        """
        Save the vector store to disk.
        
        Args:
            path: Path to save the vector store
        """
        if path is None:
            path = self.config['vectorstore']['persist_directory']
        
        self.vector_store.save(path)
        logger.info(f"Vector store saved to {path}")
    
    def save_bm25_index(self, path: Optional[str] = None) -> None:
        """
        Save the BM25 index to disk.
        
        Args:
            path: Path to save the BM25 index
        """
        if path is None:
            path = self.config['vectorstore']['persist_directory'] + '/bm25_index.json'
        
        self.bm25_retriever.save(path)
        logger.info(f"BM25 index saved to {path}")
    
    def load_vector_store(self, path: Optional[str] = None) -> None:
        """
        Load the vector store from disk.
        
        Args:
            path: Path to load the vector store from
        """
        if path is None:
            path = self.config['vectorstore']['persist_directory']
        
        self.vector_store.load(path)
        logger.info(f"Vector store loaded from {path}")
    
    def load_bm25_index(self, path: Optional[str] = None) -> None:
        """
        Load the BM25 index from disk.
        
        Args:
            path: Path to load the BM25 index from
        """
        if path is None:
            path = self.config['vectorstore']['persist_directory'] + '/bm25_index.json'
        
        self.bm25_retriever.load(path)
        logger.info(f"BM25 index loaded from {path}")
    
    def build_index(self, input_directory: Optional[Path] = None, 
                   save_index: bool = True) -> None:
        """
        Build the complete RAG index from documents.
        
        Args:
            input_directory: Directory containing processed documents
            save_index: Whether to save the index after building
        """
        logger.info("Starting RAG index build")
        
        # Load documents
        documents = self.load_documents(input_directory)
        
        if not documents:
            logger.warning("No documents found to build index")
            return
        
        # Process documents
        self.process_documents(documents)
        
        # Save indices if requested
        if save_index:
            self.save_vector_store()
            self.save_bm25_index()
        
        # Log statistics
        stats = self.get_document_stats()
        logger.info(f"RAG index build completed. Statistics: {stats}")
    
    def query(self, query: str, top_k: int = 5, 
             include_metadata: bool = True) -> Dict[str, Any]:
        """
        Query the RAG system and return formatted results.
        
        Args:
            query: Search query
            top_k: Number of top results to return
            include_metadata: Whether to include metadata in results
            
        Returns:
            Dictionary with query results
        """
        # Search for relevant documents
        results = self.search(query, top_k=top_k)
        
        # Format results
        formatted_results = []
        for result in results:
            formatted_result = {
                'chunk_id': result.chunk_id,
                'text': result.text,
                'score': result.score,
                'document_id': result.metadata.get('document_id', 'unknown')
            }
            
            if include_metadata:
                formatted_result['metadata'] = result.metadata
            
            formatted_results.append(formatted_result)
        
        return {
            'query': query,
            'results': formatted_results,
            'total_results': len(formatted_results),
            'stats': self.get_document_stats()
        }
    
    # Cache management methods
    def clear_cache(self, cache_type: Optional[str] = None) -> None:
        """
        Clear cache entries.
        
        Args:
            cache_type: Type of cache to clear ('embeddings', 'search', or None for all)
        """
        self.cache_manager.clear_cache(cache_type)
        logger.info(f"Cleared {cache_type or 'all'} cache")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics.
        
        Returns:
            Dictionary with cache statistics
        """
        return self.cache_manager.get_cache_stats()
    
    def clear_query_cache(self, method: Optional[str] = None) -> None:
        """
        Clear query cache for specific method or all methods.
        
        Args:
            method: Search method to clear ('dense', 'bm25', 'hybrid') or None for all
        """
        self.query_cache.clear_query_cache(method)
        logger.info(f"Cleared {method or 'all'} query cache")
