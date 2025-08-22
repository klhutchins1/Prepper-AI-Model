"""
GGUF Model Integration for RAG Pipeline.

This module provides integration with GGUF models for text generation
in the RAG pipeline.
"""

import logging
import json
from pathlib import Path
from typing import Dict, List, Optional, Any, Generator
import time

try:
    from llama_cpp import Llama
except ImportError:
    Llama = None
    logging.warning("llama-cpp-python not installed. Install with: pip install llama-cpp-python")

logger = logging.getLogger(__name__)


class GGUFModelManager:
    """Manages GGUF model loading and inference."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the GGUF model manager.
        
        Args:
            config: Configuration dictionary containing model settings
        """
        self.config = config
        self.model = None
        self.model_path = Path(config.get('model_path', ''))
        self.context_length = config.get('context_length', 4096)
        self.max_tokens = config.get('max_tokens', 512)
        self.temperature = config.get('temperature', 0.7)
        self.top_p = config.get('top_p', 0.9)
        self.n_gpu_layers = config.get('n_gpu_layers', 0)
        self.n_ctx = config.get('n_ctx', 4096)
        self.n_batch = config.get('n_batch', 512)
        
        logger.info(f"GGUF Model Manager initialized with model: {self.model_path}")
    
    def load_model(self) -> bool:
        """
        Load the GGUF model.
        
        Returns:
            True if model loaded successfully, False otherwise
        """
        if Llama is None:
            logger.error("llama-cpp-python not available. Please install it first.")
            return False
        
        if not self.model_path.exists():
            logger.error(f"Model file not found: {self.model_path}")
            return False
        
        try:
            logger.info(f"Loading GGUF model from: {self.model_path}")
            
            self.model = Llama(
                model_path=str(self.model_path),
                n_ctx=self.n_ctx,
                n_batch=self.n_batch,
                n_gpu_layers=self.n_gpu_layers,
                verbose=False
            )
            
            logger.info("GGUF model loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load GGUF model: {e}")
            return False
    
    def generate_response(self, 
                         prompt: str, 
                         context: Optional[str] = None,
                         max_tokens: Optional[int] = None,
                         temperature: Optional[float] = None) -> str:
        """
        Generate a response using the GGUF model.
        
        Args:
            prompt: The user's question/prompt
            context: Retrieved context from RAG system
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            
        Returns:
            Generated response text
        """
        if self.model is None:
            return "Error: Model not loaded"
        
        try:
            # Build the full prompt with context if provided
            if context:
                full_prompt = self._build_rag_prompt(prompt, context)
            else:
                full_prompt = prompt
            
            # Use provided parameters or defaults
            max_tokens = max_tokens or self.max_tokens
            temperature = temperature or self.temperature
            
            logger.info(f"Generating response with {max_tokens} max tokens, temp={temperature}")
            
            # Generate response
            response = self.model(
                full_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=self.top_p,
                stop=["</s>", "\n\n\n", "Human:", "Assistant:"],
                echo=False
            )
            
            # Extract the generated text
            if 'choices' in response and len(response['choices']) > 0:
                generated_text = response['choices'][0]['text'].strip()
                logger.info(f"Generated response length: {len(generated_text)} characters")
                return generated_text
            else:
                logger.warning("No response generated from model")
                return "No response generated"
                
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return f"Error generating response: {str(e)}"
    
    def _build_rag_prompt(self, question: str, context: str) -> str:
        """
        Build a RAG prompt with context and question.
        
        Args:
            question: User's question
            context: Retrieved context
            
        Returns:
            Formatted prompt for the model
        """
        # Use a simple but effective RAG prompt format
        prompt_template = f"""Based on the following context, please answer the question. If the context doesn't contain enough information to answer the question, say so.

Context:
{context}

Question: {question}

Answer:"""
        
        return prompt_template
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded model.
        
        Returns:
            Dictionary with model information
        """
        if self.model is None:
            return {"status": "not_loaded"}
        
        try:
            # Get basic model info
            info = {
                "status": "loaded",
                "model_path": str(self.model_path),
                "context_length": self.n_ctx,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "gpu_layers": self.n_gpu_layers
            }
            
            # Try to get model metadata if available
            try:
                if hasattr(self.model, 'metadata'):
                    info["metadata"] = self.model.metadata
            except:
                pass
            
            return info
            
        except Exception as e:
            logger.error(f"Error getting model info: {e}")
            return {"status": "error", "error": str(e)}


class RAGWithGGUF:
    """RAG system integrated with GGUF model for text generation."""
    
    def __init__(self, rag_pipeline, gguf_config: Dict[str, Any]):
        """
        Initialize RAG with GGUF integration.
        
        Args:
            rag_pipeline: Initialized RAG pipeline
            gguf_config: GGUF model configuration
        """
        self.rag_pipeline = rag_pipeline
        self.gguf_manager = GGUFModelManager(gguf_config)
        
        logger.info("RAG with GGUF integration initialized")
    
    def load_model(self) -> bool:
        """
        Load the GGUF model.
        
        Returns:
            True if successful, False otherwise
        """
        return self.gguf_manager.load_model()
    
    def query_with_generation(self, 
                             question: str, 
                             top_k: int = 3,
                             max_tokens: Optional[int] = None,
                             temperature: Optional[float] = None) -> Dict[str, Any]:
        """
        Query the RAG system and generate a response using the GGUF model.
        
        Args:
            question: User's question
            top_k: Number of documents to retrieve
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            
        Returns:
            Dictionary containing retrieved documents and generated response
        """
        try:
            # Step 1: Retrieve relevant documents
            logger.info(f"Retrieving documents for question: {question}")
            retrieval_results = self.rag_pipeline.query(question, top_k=top_k)
            
            # Step 2: Build context from retrieved documents
            context = self._build_context_from_results(retrieval_results)
            
            # Step 3: Generate response using GGUF model
            logger.info("Generating response with GGUF model")
            response = self.gguf_manager.generate_response(
                question, 
                context, 
                max_tokens=max_tokens,
                temperature=temperature
            )
            
            # Step 4: Return combined results
            return {
                "question": question,
                "response": response,
                "context": context,
                "retrieved_documents": retrieval_results['results'],
                "total_retrieved": retrieval_results['total_results'],
                "generation_time": time.time()
            }
            
        except Exception as e:
            logger.error(f"Error in query with generation: {e}")
            return {
                "question": question,
                "response": f"Error: {str(e)}",
                "context": "",
                "retrieved_documents": [],
                "total_retrieved": 0,
                "error": str(e)
            }
    
    def _build_context_from_results(self, retrieval_results: Dict[str, Any]) -> str:
        """
        Build context string from retrieved documents.
        
        Args:
            retrieval_results: Results from RAG retrieval
            
        Returns:
            Formatted context string
        """
        if not retrieval_results.get('results'):
            return "No relevant documents found."
        
        context_parts = []
        for i, result in enumerate(retrieval_results['results'], 1):
            doc_text = result.get('text', '')
            doc_id = result.get('document_id', f'Document {i}')
            score = result.get('score', 0.0)
            
            context_parts.append(f"Document {i} ({doc_id}, relevance: {score:.3f}):\n{doc_text}\n")
        
        return "\n".join(context_parts)
    
    def get_system_info(self) -> Dict[str, Any]:
        """
        Get information about the RAG system and GGUF model.
        
        Returns:
            Dictionary with system information
        """
        rag_stats = self.rag_pipeline.get_document_stats()
        model_info = self.gguf_manager.get_model_info()
        
        return {
            "rag_system": rag_stats,
            "gguf_model": model_info,
            "status": "ready" if model_info.get("status") == "loaded" else "not_ready"
        }





