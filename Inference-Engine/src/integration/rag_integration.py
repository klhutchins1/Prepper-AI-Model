"""
RAG Integration for Inference Engine.

This module provides integration between the inference engine and RAG system,
enabling context-aware text generation with retrieved knowledge.
"""

import logging
import sys
import os
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import json

# Add the RAG-Pipeline to the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', '..', 'RAG-Pipeline'))

try:
    from src.rag_pipeline import RAGPipeline
    from src.vectorstore.base_store import SearchResult
    from src.retrieval.hybrid_retriever import HybridRetriever
    from src.reranking.cross_encoder_reranker import CrossEncoderReranker
except ImportError as e:
    logging.warning(f"RAG Pipeline not available: {e}")
    RAGPipeline = None
    SearchResult = None
    HybridRetriever = None
    CrossEncoderReranker = None

from inference.text_generator import TextGenerator
from integration.context_manager import ContextManager


@dataclass
class RAGQuery:
    """Represents a RAG query with context and generation parameters."""
    query: str
    retrieved_chunks: List[SearchResult]
    max_context_length: int = 2048
    include_metadata: bool = True
    generation_params: Optional[Dict[str, Any]] = None


@dataclass
class RAGResponse:
    """Represents a RAG-enhanced response."""
    generated_text: str
    retrieved_context: List[SearchResult]
    confidence_score: float
    context_used: bool
    fallback_used: bool = False


class RAGIntegration:
    """Integrates RAG system with inference engine for context-aware generation."""
    
    def __init__(self, 
                 rag_pipeline: Optional[RAGPipeline] = None,
                 text_generator: Optional[TextGenerator] = None,
                 context_manager: Optional[ContextManager] = None,
                 config_path: str = "config/inference_config.json"):
        """Initialize RAG integration.
        
        Args:
            rag_pipeline: RAG pipeline instance
            text_generator: Text generator instance
            context_manager: Context manager instance
            config_path: Path to configuration file
        """
        self.logger = logging.getLogger(__name__)
        
        # Load configuration
        self.config = self._load_config(config_path)
        self.rag_config = self.config.get('rag_integration', {})
        
        # Initialize components
        self.rag_pipeline = rag_pipeline
        self.text_generator = text_generator
        self.context_manager = context_manager or ContextManager()
        
        # RAG settings
        self.enabled = self.rag_config.get('enabled', True)
        self.context_window_size = self.rag_config.get('context_window_size', 2048)
        self.max_retrieved_chunks = self.rag_config.get('max_retrieved_chunks', 5)
        self.min_similarity_threshold = self.rag_config.get('min_similarity_threshold', 0.1)
        
        self.logger.info(f"RAG Integration initialized (enabled: {self.enabled})")
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from file."""
        try:
            with open(config_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            self.logger.warning(f"Config file not found: {config_path}")
            return {}
        except json.JSONDecodeError as e:
            self.logger.error(f"Invalid config file: {e}")
            return {}
    
    def set_rag_pipeline(self, rag_pipeline: RAGPipeline):
        """Set the RAG pipeline instance."""
        self.rag_pipeline = rag_pipeline
        self.logger.info("RAG pipeline set")
    
    def set_text_generator(self, text_generator: TextGenerator):
        """Set the text generator instance."""
        self.text_generator = text_generator
        self.logger.info("Text generator set")
    
    def generate_with_rag(self, query: str, **kwargs) -> RAGResponse:
        """Generate text with RAG-enhanced context.
        
        Args:
            query: User query
            **kwargs: Additional generation parameters
            
        Returns:
            RAGResponse with generated text and context
        """
        if not self.enabled or not self.rag_pipeline:
            return self._fallback_generation(query, **kwargs)
        
        try:
            # Retrieve relevant context
            retrieved_chunks = self._retrieve_context(query)
            
            if not retrieved_chunks:
                self.logger.warning("No relevant context found, using fallback")
                return self._fallback_generation(query, **kwargs)
            
            # Create RAG query
            rag_query = RAGQuery(
                query=query,
                retrieved_chunks=retrieved_chunks,
                max_context_length=self.context_window_size,
                generation_params=kwargs
            )
            
            # Generate enhanced prompt
            enhanced_prompt = self._create_enhanced_prompt(rag_query)
            
            # Generate response
            if self.text_generator:
                generated_text = self.text_generator.generate(
                    enhanced_prompt, 
                    **kwargs
                )
            else:
                generated_text = f"Based on the retrieved context: {query}"
            
            # Calculate confidence
            confidence = self._calculate_confidence(retrieved_chunks)
            
            return RAGResponse(
                generated_text=generated_text,
                retrieved_context=retrieved_chunks,
                confidence_score=confidence,
                context_used=True
            )
            
        except Exception as e:
            self.logger.error(f"Error in RAG generation: {e}")
            return self._fallback_generation(query, **kwargs)
    
    def _retrieve_context(self, query: str) -> List[SearchResult]:
        """Retrieve relevant context for the query."""
        try:
            # Use hybrid search with re-ranking
            results = self.rag_pipeline.search_rerank(
                query, 
                top_k=self.max_retrieved_chunks * 2  # Get more for filtering
            )
            
            # Filter by similarity threshold
            filtered_results = [
                result for result in results 
                if hasattr(result, 'score') and result.score >= self.min_similarity_threshold
            ]
            
            # Limit to max chunks
            return filtered_results[:self.max_retrieved_chunks]
            
        except Exception as e:
            self.logger.error(f"Error retrieving context: {e}")
            return []
    
    def _create_enhanced_prompt(self, rag_query: RAGQuery) -> str:
        """Create an enhanced prompt with retrieved context."""
        context_parts = []
        
        for i, chunk in enumerate(rag_query.retrieved_chunks):
            # Extract content and metadata
            content = chunk.content if hasattr(chunk, 'content') else str(chunk)
            
            if rag_query.include_metadata and hasattr(chunk, 'metadata'):
                metadata = chunk.metadata
                source = metadata.get('source', 'Unknown')
                context_parts.append(f"Context {i+1} (from {source}):\n{content}\n")
            else:
                context_parts.append(f"Context {i+1}:\n{content}\n")
        
        # Combine context with query
        context_text = "\n".join(context_parts)
        enhanced_prompt = f"""Based on the following context, please answer the question:

{context_text}

Question: {rag_query.query}

Answer:"""
        
        return enhanced_prompt
    
    def _calculate_confidence(self, retrieved_chunks: List[SearchResult]) -> float:
        """Calculate confidence score based on retrieved chunks."""
        if not retrieved_chunks:
            return 0.0
        
        # Average similarity scores
        scores = []
        for chunk in retrieved_chunks:
            if hasattr(chunk, 'score'):
                scores.append(chunk.score)
        
        if scores:
            return sum(scores) / len(scores)
        
        return 0.5  # Default confidence
    
    def _fallback_generation(self, query: str, **kwargs) -> RAGResponse:
        """Fallback generation without RAG context."""
        if self.text_generator:
            generated_text = self.text_generator.generate(query, **kwargs)
        else:
            generated_text = f"I cannot provide a specific answer to: {query}"
        
        return RAGResponse(
            generated_text=generated_text,
            retrieved_context=[],
            confidence_score=0.0,
            context_used=False,
            fallback_used=True
        )
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about RAG integration usage."""
        return {
            'enabled': self.enabled,
            'context_window_size': self.context_window_size,
            'max_retrieved_chunks': self.max_retrieved_chunks,
            'min_similarity_threshold': self.min_similarity_threshold,
            'rag_pipeline_available': self.rag_pipeline is not None,
            'text_generator_available': self.text_generator is not None
        }




