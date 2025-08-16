"""
Inference Pipeline for Inference Engine.

This module provides the main inference pipeline that coordinates model loading,
text generation, caching, and RAG integration.
"""

import logging
import time
from typing import Dict, Any, Optional, List
from dataclasses import dataclass

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from models import ModelManager
from inference.text_generator import TextGenerator
from inference.response_cache import ResponseCache

logger = logging.getLogger(__name__)

@dataclass
class GenerationConfig:
    """Configuration for text generation."""
    max_length: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.1
    do_sample: bool = True
    pad_token_id: int = 50256
    eos_token_id: int = 50256

@dataclass
class InferenceResult:
    """Result of an inference operation."""
    generated_text: str
    input_text: str
    generation_time: float
    tokens_generated: int
    model_name: str
    cache_hit: bool = False
    rag_context: Optional[str] = None

class InferencePipeline:
    """Main inference pipeline for text generation."""
    
    def __init__(self, config_path: str, rag_pipeline=None):
        """Initialize the inference pipeline.
        
        Args:
            config_path: Path to the inference configuration file
            rag_pipeline: Optional RAG pipeline for context retrieval
        """
        self.config_path = config_path
        self.rag_pipeline = rag_pipeline
        
        # Initialize components
        self.model_manager = ModelManager(config_path)
        self.text_generator = None
        self.response_cache = ResponseCache(self.model_manager.config)
        
        # Load configuration
        self.config = self.model_manager.config
        self.inference_config = self.config.get('inference', {})
        self.rag_config = self.config.get('rag_integration', {})
        
        # Initialize generation config
        self.generation_config = GenerationConfig(
            max_length=self.inference_config.get('max_length', 512),
            temperature=self.inference_config.get('temperature', 0.7),
            top_p=self.inference_config.get('top_p', 0.9),
            top_k=self.inference_config.get('top_k', 50),
            repetition_penalty=self.inference_config.get('repetition_penalty', 1.1),
            do_sample=self.inference_config.get('do_sample', True),
            pad_token_id=self.inference_config.get('pad_token_id', 50256),
            eos_token_id=self.inference_config.get('eos_token_id', 50256)
        )
        
        logger.info("InferencePipeline initialized")
    
    def load_model(self, model_name: Optional[str] = None) -> bool:
        """Load the model for inference.
        
        Args:
            model_name: Name of the model to load
            
        Returns:
            True if model loaded successfully, False otherwise
        """
        try:
            success = self.model_manager.load_model(model_name)
            if success:
                # Initialize text generator with loaded model
                self.text_generator = TextGenerator(
                    self.model_manager.current_model,
                    self.model_manager.current_tokenizer,
                    self.generation_config
                )
                logger.info("Model loaded and text generator initialized")
                return True
            return False
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False
    
    def generate_text(self, prompt: str, 
                     use_rag: bool = True,
                     max_length: Optional[int] = None,
                     temperature: Optional[float] = None) -> InferenceResult:
        """Generate text based on a prompt.
        
        Args:
            prompt: Input prompt for text generation
            use_rag: Whether to use RAG for context retrieval
            max_length: Override max length for this generation
            temperature: Override temperature for this generation
            
        Returns:
            InferenceResult with generated text and metadata
        """
        if self.text_generator is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        start_time = time.time()
        
        # Check cache first
        cache_key = self._create_cache_key(prompt, use_rag, max_length, temperature)
        cached_result = self.response_cache.get(cache_key)
        
        if cached_result:
            logger.info("Cache hit for text generation")
            return InferenceResult(
                generated_text=cached_result['text'],
                input_text=prompt,
                generation_time=0.0,  # Cached, so no generation time
                tokens_generated=cached_result.get('tokens_generated', 0),
                model_name=self.model_manager.model_info.name if self.model_manager.model_info else 'unknown',
                cache_hit=True,
                rag_context=cached_result.get('rag_context')
            )
        
        # Prepare input with RAG context if enabled
        input_text = prompt
        rag_context = None
        
        if use_rag and self.rag_pipeline and self.rag_config.get('enabled', True):
            rag_context = self._get_rag_context(prompt)
            if rag_context:
                input_text = self._format_rag_input(prompt, rag_context)
                logger.info(f"Added RAG context ({len(rag_context)} chars) to input")
        
        # Generate text
        try:
            generation_config = self.generation_config
            if max_length is not None:
                generation_config = GenerationConfig(
                    max_length=max_length,
                    temperature=temperature or self.generation_config.temperature,
                    top_p=self.generation_config.top_p,
                    top_k=self.generation_config.top_k,
                    repetition_penalty=self.generation_config.repetition_penalty,
                    do_sample=self.generation_config.do_sample,
                    pad_token_id=self.generation_config.pad_token_id,
                    eos_token_id=self.generation_config.eos_token_id
                )
            
            generated_text, tokens_generated = self.text_generator.generate(
                input_text, generation_config
            )
            
            generation_time = time.time() - start_time
            
            # Cache the result
            self.response_cache.set(cache_key, {
                'text': generated_text,
                'tokens_generated': tokens_generated,
                'rag_context': rag_context
            })
            
            logger.info(f"Generated {tokens_generated} tokens in {generation_time:.2f}s")
            
            return InferenceResult(
                generated_text=generated_text,
                input_text=prompt,
                generation_time=generation_time,
                tokens_generated=tokens_generated,
                model_name=self.model_manager.model_info.name if self.model_manager.model_info else 'unknown',
                cache_hit=False,
                rag_context=rag_context
            )
            
        except Exception as e:
            logger.error(f"Text generation failed: {e}")
            raise
    
    def _get_rag_context(self, prompt: str) -> Optional[str]:
        """Get relevant context from RAG pipeline."""
        try:
            if not self.rag_pipeline:
                return None
            
            # Search for relevant documents
            search_results = self.rag_pipeline.search_hybrid(
                prompt, 
                top_k=self.rag_config.get('max_retrieved_chunks', 5)
            )
            
            if not search_results:
                return None
            
            # Extract and combine context
            context_parts = []
            for result in search_results:
                if hasattr(result, 'text'):
                    context_parts.append(result.text)
                elif hasattr(result, 'content'):
                    context_parts.append(result.content)
            
            if context_parts:
                return "\n\n".join(context_parts)
            
            return None
            
        except Exception as e:
            logger.error(f"Failed to get RAG context: {e}")
            return None
    
    def _format_rag_input(self, prompt: str, context: str) -> str:
        """Format input with RAG context."""
        max_context_size = self.rag_config.get('context_window_size', 2048)
        
        # Truncate context if too long
        if len(context) > max_context_size:
            context = context[:max_context_size] + "..."
        
        # Format: Context + Query
        return f"Context: {context}\n\nQuery: {prompt}\n\nAnswer:"
    
    def _create_cache_key(self, prompt: str, use_rag: bool, 
                         max_length: Optional[int], 
                         temperature: Optional[float]) -> str:
        """Create a cache key for the generation request."""
        import hashlib
        
        key_parts = [
            prompt,
            str(use_rag),
            str(max_length or self.generation_config.max_length),
            str(temperature or self.generation_config.temperature)
        ]
        
        key_string = "|".join(key_parts)
        return hashlib.sha256(key_string.encode()).hexdigest()
    
    def get_pipeline_stats(self) -> Dict[str, Any]:
        """Get statistics about the inference pipeline."""
        stats = {
            'model_stats': self.model_manager.get_model_stats(),
            'cache_stats': self.response_cache.get_stats(),
            'generation_config': {
                'max_length': self.generation_config.max_length,
                'temperature': self.generation_config.temperature,
                'top_p': self.generation_config.top_p,
                'top_k': self.generation_config.top_k,
                'repetition_penalty': self.generation_config.repetition_penalty
            },
            'rag_enabled': self.rag_config.get('enabled', True) and self.rag_pipeline is not None
        }
        
        return stats
    
    def clear_cache(self):
        """Clear the response cache."""
        self.response_cache.clear()
        logger.info("Response cache cleared")
    
    def optimize_model(self, optimization_type: str = 'all') -> bool:
        """Optimize the loaded model."""
        return self.model_manager.optimize_model(optimization_type)
    
    def unload_model(self):
        """Unload the model to free memory."""
        self.model_manager.unload_model()
        self.text_generator = None
        logger.info("Model unloaded")
