"""
Updated RAG Pipeline for Prepper-AI-Model using Core Infrastructure.

This module provides the main pipeline for building and querying a RAG system
using processed documents from the document processor.
"""

import sys
from pathlib import Path

# Add core to path
sys.path.append(str(Path(__file__).parent.parent.parent / "core"))

import json
import logging
import numpy as np
from typing import List, Dict, Optional, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# Import core infrastructure
from utils.config_manager import ConfigManager
from utils.path_manager import PathManager
from utils.logging_config import LoggingConfig
from utils.exceptions import RAGError, ConfigurationError, DataError
from interfaces.base_pipeline import BasePipeline

# Import RAG components
from embedding import EmbeddingManager, TextChunker
from vectorstore import FAISSVectorStore, SearchResult
from retrieval import BM25Retriever, HybridRetriever
from caching import CacheManager, QueryCache
from reranking import CrossEncoderReranker, RerankResult


class RAGPipeline(BasePipeline):
    """Main RAG pipeline for document processing and retrieval using core infrastructure."""
    
    def __init__(self, config_name: str = "rag_config"):
        """
        Initialize the RAG pipeline using core infrastructure.
        
        Args:
            config_name: Name of the configuration file to load
        """
        # Initialize core infrastructure
        self.config_manager = ConfigManager()
        self.path_manager = PathManager()
        self.logging_config = LoggingConfig()
        
        # Load configuration using core infrastructure
        try:
            self.config = self.config_manager.load_config(config_name)
        except Exception as e:
            raise ConfigurationError(f"Failed to load configuration '{config_name}': {e}")
        
        # Setup logging using core infrastructure
        self.logger = self.logging_config.setup_component_logging("rag_system", self.config)
        
        # Initialize core infrastructure first
        super().__init__(self.config)
        
        # Initialize RAG components
        self._initialize_components()
        
        self.logger.info("RAG Pipeline initialized successfully using core infrastructure")
    
    def _initialize_components(self):
        """Initialize RAG-specific components."""
        try:
            # Initialize embedding components
            self.embedding_manager = EmbeddingManager(self.config['embedding'])
            self.chunker = TextChunker(self.config['chunking'])
            
            # Initialize vector store using core path management
            vectorstore_config = self.config['vectorstore'].copy()
            vectorstore_config['persist_directory'] = str(self.path_manager.get_vectorstore_dir())
            self.vector_store = FAISSVectorStore(vectorstore_config)
            
            # Try to load existing vector store data
            vectorstore_path = self.path_manager.get_vectorstore_dir()
            if vectorstore_path.exists() and (vectorstore_path / 'faiss.index').exists():
                try:
                    self.vector_store.load(str(vectorstore_path))
                    self.logger.info(f"Loaded existing vector store with {self.vector_store.get_size()} documents")
                except Exception as e:
                    self.logger.warning(f"Failed to load existing vector store: {e}")
            
            # Initialize retrieval components
            self.bm25_retriever = BM25Retriever(self.config)
            self.hybrid_retriever = HybridRetriever(self.config, self, self.bm25_retriever)
            
            # Try to load existing BM25 data if vector store has documents
            if self.vector_store.get_size() > 0:
                try:
                    # Reconstruct BM25 documents from vector store
                    bm25_documents = []
                    for i in range(self.vector_store.get_size()):
                        chunk_id = self.vector_store.chunk_ids[i] if i < len(self.vector_store.chunk_ids) else f"doc_{i}"
                        text = self.vector_store.texts[i] if i < len(self.vector_store.texts) else ""
                        metadata = self.vector_store.metadata[i] if i < len(self.vector_store.metadata) else {}
                        bm25_documents.append({
                            'chunk_id': chunk_id,
                            'text': text,
                            'metadata': metadata
                        })
                    self.bm25_retriever.add_documents(bm25_documents)
                    self.logger.info(f"Loaded existing BM25 index with {len(bm25_documents)} documents")
                except Exception as e:
                    self.logger.warning(f"Failed to load existing BM25 index: {e}")
            
            # Initialize caching components using core path management
            cache_config = self.config.get('caching', {}).copy()
            cache_config['cache_directory'] = str(self.path_manager.get_cache_dir())
            self.cache_manager = CacheManager(cache_config)
            self.query_cache = QueryCache(self.cache_manager)
            
            # Initialize re-ranking component
            self.reranker = CrossEncoderReranker(self.config)
            
        except Exception as e:
            raise RAGError(f"Failed to initialize RAG components: {e}")
    
    def initialize(self) -> bool:
        """Initialize the pipeline using core infrastructure."""
        try:
            self.logger.info("Initializing RAG Pipeline...")
            
            # Validate configuration
            required_keys = ['embedding', 'chunking', 'vectorstore', 'retrieval']
            self.config_manager.validate_config(self.config, required_keys)
            
            # Ensure required directories exist
            self.path_manager.ensure_dir(self.path_manager.get_vectorstore_dir())
            self.path_manager.ensure_dir(self.path_manager.get_cache_dir())
            
            # Initialize components
            self._initialize_components()
            
            self.initialized = True
            self.logger.info("RAG Pipeline initialized successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to initialize RAG Pipeline: {e}")
            return False
    
    def validate(self) -> bool:
        """Validate pipeline configuration and state."""
        try:
            # Check if components are initialized
            if not hasattr(self, 'embedding_manager') or not hasattr(self, 'vector_store'):
                return False
            
            # Check if vector store is accessible
            if not self.path_manager.get_vectorstore_dir().exists():
                return False
            
            # Check configuration
            required_keys = ['embedding', 'chunking', 'vectorstore']
            self.config_manager.validate_config(self.config, required_keys)
            
            return True
            
        except Exception as e:
            self.logger.error(f"Validation failed: {e}")
            return False
    
    def process(self, input_data: Any) -> Any:
        """Process input data (documents) through the RAG pipeline."""
        if not self.is_ready():
            raise RAGError("RAG Pipeline is not ready for processing")
        
        try:
            if isinstance(input_data, (str, Path)):
                # Process single document or directory
                return self.load_and_process_documents(input_data)
            elif isinstance(input_data, list):
                # Process list of documents
                return self.process_document_list(input_data)
            else:
                raise DataError(f"Unsupported input data type: {type(input_data)}")
                
        except Exception as e:
            self.logger.error(f"Failed to process input data: {e}")
            raise RAGError(f"Processing failed: {e}")
    
    def load_documents(self, input_directory: Optional[Path] = None) -> List[Dict]:
        """
        Load processed documents from the input directory using core infrastructure.
        
        Args:
            input_directory: Directory containing processed documents
            
        Returns:
            List of document dictionaries
        """
        if input_directory is None:
            # Use core configuration to get input directory
            input_dir = self.config.get('processing', {}).get('input_directory')
            if input_dir:
                input_directory = self.path_manager.resolve_path(input_dir)
            else:
                # Fallback to Process-Books data
                input_directory = self.path_manager.get_component_dir("Process-Books") / "data" / "rag_ready"
        
        documents = []
        supported_formats = self.config.get('processing', {}).get('supported_formats', [])
        
        self.logger.info(f"Loading documents from {input_directory}")
        
        if not input_directory.exists():
            raise DataError(f"Input directory does not exist: {input_directory}")
        
        # Find all document files
        for file_path in input_directory.rglob("*"):
            if file_path.is_file():
                for format_suffix in supported_formats:
                    if file_path.name.endswith(format_suffix):
                        try:
                            if format_suffix == ".json":
                                # Handle JSON files
                                with open(file_path, 'r', encoding='utf-8') as f:
                                    import json
                                    json_data = json.load(f)
                                
                                # Extract text content from JSON structure
                                if isinstance(json_data, dict):
                                    # Look for common text fields in the JSON
                                    text_content = ""
                                    if 'text' in json_data:
                                        text_content = json_data['text']
                                    elif 'content' in json_data:
                                        text_content = json_data['content']
                                    elif 'document' in json_data:
                                        text_content = json_data['document']
                                    elif 'chunks' in json_data:
                                        # If it's a chunked document, combine all chunks
                                        chunks = json_data['chunks']
                                        if isinstance(chunks, list):
                                            text_content = " ".join([chunk.get('text', '') for chunk in chunks])
                                        else:
                                            text_content = str(chunks)
                                    else:
                                        # Fallback: convert the entire JSON to string
                                        text_content = str(json_data)
                                    
                                    documents.append({
                                        'id': file_path.stem,
                                        'content': text_content,
                                        'source': str(file_path),
                                        'metadata': {
                                            'filename': file_path.name,
                                            'size': len(text_content),
                                            'format': format_suffix,
                                            'json_keys': list(json_data.keys()) if isinstance(json_data, dict) else []
                                        }
                                    })
                            else:
                                # Handle text files
                                with open(file_path, 'r', encoding='utf-8') as f:
                                    content = f.read()
                                
                                documents.append({
                                    'id': file_path.stem,
                                    'content': content,
                                    'source': str(file_path),
                                    'metadata': {
                                        'filename': file_path.name,
                                        'size': len(content),
                                        'format': format_suffix
                                    }
                                })
                            break
                        except Exception as e:
                            self.logger.warning(f"Failed to load document {file_path}: {e}")
        
        self.logger.info(f"Loaded {len(documents)} documents")
        return documents
    
    def build_index(self, documents: List[Dict]) -> bool:
        """
        Build the vector index from documents.
        
        Args:
            documents: List of document dictionaries
            
        Returns:
            True if successful, False otherwise
        """
        if not self.is_ready():
            raise RAGError("RAG Pipeline is not ready for indexing")
        
        try:
            self.logger.info(f"Building index from {len(documents)} documents")
            
            # Chunk documents
            chunks = []
            for doc in documents:
                doc_chunks = self.chunker.chunk_text(doc['content'], doc['id'], doc['metadata'])
                for i, chunk in enumerate(doc_chunks):
                    chunks.append({
                        'id': f"{doc['id']}_chunk_{i}",
                        'content': chunk.text,
                        'metadata': {
                            **doc['metadata'],
                            'chunk_index': i,
                            'total_chunks': len(doc_chunks)
                        }
                    })
            
            # Generate embeddings
            texts = [chunk['content'] for chunk in chunks]
            embeddings = self.embedding_manager.generate_embeddings(texts)
            
            # Add to vector store
            chunk_ids = [chunk['id'] for chunk in chunks]
            self.vector_store.add_documents(
                chunk_ids=chunk_ids,
                texts=texts,
                metadata=[chunk['metadata'] for chunk in chunks],
                embeddings=embeddings
            )
            
            # Add documents to BM25 retriever for sparse retrieval
            bm25_documents = []
            for chunk in chunks:
                bm25_documents.append({
                    'chunk_id': chunk['id'],
                    'text': chunk['content'],
                    'metadata': chunk['metadata']
                })
            self.bm25_retriever.add_documents(bm25_documents)
            
            self.logger.info(f"Successfully built index with {len(chunks)} chunks")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to build index: {e}")
            raise RAGError(f"Index building failed: {e}")
    
    def query(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        """
        Query the RAG system.
        
        Args:
            query: Query string
            top_k: Number of results to return
            
        Returns:
            Query results dictionary
        """
        if not self.is_ready():
            raise RAGError("RAG Pipeline is not ready for querying")
        
        try:
            self.logger.info(f"Processing query: {query}")
            
            # Check cache first
            cached_result = self.query_cache.get(query)
            if cached_result:
                self.logger.info("Returning cached result")
                return cached_result
            
            # Perform hybrid search
            results = self.hybrid_retriever.search(query, top_k=top_k)
            
            # Re-rank if enabled
            if self.config.get('reranking', {}).get('enabled', False):
                results = self.reranker.rerank(query, results)
            
            # Format results
            formatted_results = []
            for result in results:
                # Handle different result types
                if hasattr(result, 'content'):
                    content = result.content
                    score = result.score
                elif hasattr(result, 'text'):
                    content = result.text
                    score = result.combined_score if hasattr(result, 'combined_score') else result.score
                else:
                    content = str(result)
                    score = 0.0
                
                formatted_results.append({
                    'content': content,
                    'score': score,
                    'metadata': result.metadata
                })
            
            # Cache results
            result_dict = {
                'query': query,
                'results': formatted_results,
                'total_results': len(formatted_results)
            }
            self.query_cache.set(query, result_dict)
            
            self.logger.info(f"Query completed, found {len(formatted_results)} results")
            return result_dict
            
        except Exception as e:
            self.logger.error(f"Query failed: {e}")
            raise RAGError(f"Query failed: {e}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get pipeline statistics."""
        try:
            stats = {
                'initialized': self.initialized,
                'ready': self.is_ready(),
                'vector_store_size': self.vector_store.get_size() if hasattr(self, 'vector_store') else 0,
                'cache_size': self.cache_manager.get_size() if hasattr(self, 'cache_manager') else 0,
                'config_keys': list(self.config.keys())
            }
            return stats
        except Exception as e:
            self.logger.error(f"Failed to get stats: {e}")
            return {'error': str(e)}
    
    def cleanup(self):
        """Clean up resources."""
        try:
            self.logger.info("Cleaning up RAG Pipeline resources")
            
            # Clean up components
            if hasattr(self, 'vector_store'):
                self.vector_store.close()
            
            if hasattr(self, 'cache_manager'):
                self.cache_manager.close()
            
            # Call parent cleanup
            super().cleanup()
            
            self.logger.info("RAG Pipeline cleanup completed")
            
        except Exception as e:
            self.logger.error(f"Cleanup failed: {e}")
    
    def load_and_process_documents(self, input_path: str | Path) -> bool:
        """Load and process documents from a path."""
        documents = self.load_documents(Path(input_path))
        return self.build_index(documents)
    
    def process_document_list(self, documents: List[Dict]) -> bool:
        """Process a list of documents."""
        return self.build_index(documents)
