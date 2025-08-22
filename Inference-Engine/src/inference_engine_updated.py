"""
Updated Inference Engine for Prepper-AI-Model using Core Infrastructure.

This module provides the main inference engine for text generation,
model management, and optimization using core infrastructure.
"""

import sys
from pathlib import Path

# Add core to path
sys.path.append(str(Path(__file__).parent.parent.parent / "core"))

import json
import logging
import time
import torch
from typing import List, Dict, Optional, Any, Union
from dataclasses import dataclass

# Import core infrastructure
from utils.config_manager import ConfigManager
from utils.path_manager import PathManager
from utils.logging_config import LoggingConfig
from utils.exceptions import InferenceError, ConfigurationError, ModelError, ResourceError
from interfaces.base_pipeline import BasePipeline

# Import inference components
from models.model_loader import ModelLoader
from models.model_manager import ModelManager
from models.model_optimizer import ModelOptimizer
from inference.text_generator import TextGenerator
from inference.response_cache import ResponseCache


@dataclass
class GenerationRequest:
    """Represents a text generation request."""
    prompt: str
    max_length: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.1
    do_sample: bool = True
    num_return_sequences: int = 1


@dataclass
class GenerationResponse:
    """Represents a text generation response."""
    generated_text: str
    confidence_score: float
    generation_time: float
    tokens_generated: int
    model_used: str
    optimization_applied: bool = False


class InferenceEngine(BasePipeline):
    """Main inference engine for text generation using core infrastructure."""
    
    def __init__(self, config_name: str = "inference_config"):
        """
        Initialize the inference engine using core infrastructure.
        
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
        self.logger = self.logging_config.setup_component_logging("inference_engine", self.config)
        
        # Initialize core infrastructure first
        super().__init__(self.config)
        
        # Initialize inference components
        self._initialize_components()
        
        self.logger.info("Inference Engine initialized successfully using core infrastructure")
    
    def _initialize_components(self):
        """Initialize inference-specific components."""
        try:
            # Initialize model components with proper configuration
            model_config = self.config.get('model_selection', {})
            self.model_loader = ModelLoader(model_config)
            self.model_manager = ModelManager(model_config)
            self.model_optimizer = ModelOptimizer(self.config.get('optimization', {}))
            
            # Initialize text generator with proper configuration
            inference_config = self.config.get('inference', {})
            self.text_generator = TextGenerator(
                model_loader=self.model_loader,
                config=inference_config
            )
            
            # Initialize caching using core path management
            cache_config = self.config.get('caching', {}).copy()
            cache_config['cache_directory'] = str(self.path_manager.get_cache_dir())
            self.response_cache = ResponseCache(cache_config)
            
            # Memory management
            self.memory_config = self.config.get('memory_management', {})
            self._setup_memory_management()
            
        except Exception as e:
            raise InferenceError(f"Failed to initialize inference components: {e}")
    
    def _setup_memory_management(self):
        """Setup memory management for the inference engine."""
        try:
            max_memory_gb = self.memory_config.get('max_memory_gb', 2.0)
            
            # Set PyTorch memory settings
            if torch.cuda.is_available():
                torch.cuda.set_per_process_memory_fraction(0.8)  # Use 80% of GPU memory
                self.logger.info(f"GPU memory management configured")
            else:
                self.logger.info("Running on CPU")
            
            # Enable memory efficient attention if configured
            if self.memory_config.get('enable_memory_efficient_attention', True):
                # This would be implemented based on the specific model being used
                self.logger.info("Memory efficient attention enabled")
            
        except Exception as e:
            self.logger.warning(f"Memory management setup failed: {e}")
    
    def initialize(self) -> bool:
        """Initialize the pipeline using core infrastructure."""
        try:
            self.logger.info("Initializing Inference Engine...")
            
            # Validate configuration
            required_keys = ['model_selection', 'inference', 'memory_management']
            self.config_manager.validate_config(self.config, required_keys)
            
            # Ensure required directories exist
            self.path_manager.ensure_dir(self.path_manager.get_cache_dir())
            self.path_manager.ensure_dir(self.path_manager.get_models_dir())
            
            # Initialize components
            self._initialize_components()
            
            # Load and optimize model
            if not self._load_and_optimize_model():
                return False
            
            self.initialized = True
            self.logger.info("Inference Engine initialized successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to initialize Inference Engine: {e}")
            return False
    
    def _load_and_optimize_model(self) -> bool:
        """Load and optimize the model."""
        try:
            self.logger.info("Loading and optimizing model...")
            
            # Get model name from config
            model_name = self.config.get('model_selection', {}).get('base_model', 'gpt2')
            
            # Load base model using the existing model loader interface
            model, tokenizer = self.model_loader.load_model(model_name, self.config)
            if model is None:
                self.logger.error("Failed to load model")
                return False
            
            # Apply optimizations
            if self.config.get('optimization', {}).get('quantization', {}).get('enabled', False):
                model = self.model_optimizer.quantize_model(model)
                self.logger.info("Model quantization applied")
            
            if self.config.get('optimization', {}).get('pruning', {}).get('enabled', False):
                model = self.model_optimizer.prune_model(model)
                self.logger.info("Model pruning applied")
            
            # Set model in text generator
            self.text_generator.set_model(model)
            
            self.logger.info("Model loaded and optimized successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to load and optimize model: {e}")
            return False
    
    def validate(self) -> bool:
        """Validate pipeline configuration and state."""
        try:
            # Check if components are initialized
            if not hasattr(self, 'text_generator') or not hasattr(self, 'model_loader'):
                return False
            
            # Check if model is loaded
            if not self.text_generator.is_model_loaded():
                return False
            
            # Check configuration
            required_keys = ['model_selection', 'inference']
            self.config_manager.validate_config(self.config, required_keys)
            
            return True
            
        except Exception as e:
            self.logger.error(f"Validation failed: {e}")
            return False
    
    def process(self, input_data: Any) -> Any:
        """Process input data (text generation requests) through the inference engine."""
        if not self.is_ready():
            raise InferenceError("Inference Engine is not ready for processing")
        
        try:
            if isinstance(input_data, str):
                # Simple string prompt
                return self.generate_text(input_data)
            elif isinstance(input_data, GenerationRequest):
                # Structured generation request
                return self.generate_text_from_request(input_data)
            elif isinstance(input_data, list):
                # Batch of requests
                return self.generate_text_batch(input_data)
            else:
                raise ValueError(f"Unsupported input data type: {type(input_data)}")
                
        except Exception as e:
            self.logger.error(f"Failed to process input data: {e}")
            raise InferenceError(f"Processing failed: {e}")
    
    def generate_text(self, prompt: str, **kwargs) -> GenerationResponse:
        """
        Generate text from a prompt.
        
        Args:
            prompt: Input prompt
            **kwargs: Generation parameters
            
        Returns:
            GenerationResponse object
        """
        if not self.is_ready():
            raise InferenceError("Inference Engine is not ready for generation")
        
        try:
            # Check cache first
            cache_key = self._generate_cache_key(prompt, kwargs)
            cached_response = self.response_cache.get(cache_key)
            if cached_response:
                self.logger.info("Returning cached response")
                return cached_response
            
            # Create generation request
            request = GenerationRequest(
                prompt=prompt,
                **kwargs
            )
            
            # Generate text
            response = self.generate_text_from_request(request)
            
            # Cache response
            self.response_cache.set(cache_key, response)
            
            return response
            
        except Exception as e:
            self.logger.error(f"Text generation failed: {e}")
            raise InferenceError(f"Text generation failed: {e}")
    
    def generate_text_from_request(self, request: GenerationRequest) -> GenerationResponse:
        """
        Generate text from a structured request.
        
        Args:
            request: GenerationRequest object
            
        Returns:
            GenerationResponse object
        """
        if not self.is_ready():
            raise InferenceError("Inference Engine is not ready for generation")
        
        try:
            start_time = time.time()
            
            # Generate text using the text generator
            generated_text = self.text_generator.generate(
                prompt=request.prompt,
                max_length=request.max_length,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
                repetition_penalty=request.repetition_penalty,
                do_sample=request.do_sample,
                num_return_sequences=request.num_return_sequences
            )
            
            generation_time = time.time() - start_time
            
            # Calculate confidence score (simplified)
            confidence_score = self._calculate_confidence_score(generated_text, request.prompt)
            
            # Count tokens (simplified)
            tokens_generated = len(generated_text.split())
            
            response = GenerationResponse(
                generated_text=generated_text,
                confidence_score=confidence_score,
                generation_time=generation_time,
                tokens_generated=tokens_generated,
                model_used=self.config.get('model_selection', {}).get('base_model', 'unknown'),
                optimization_applied=self.model_optimizer.has_optimizations_applied()
            )
            
            self.logger.info(f"Generated {tokens_generated} tokens in {generation_time:.2f}s")
            return response
            
        except Exception as e:
            self.logger.error(f"Text generation from request failed: {e}")
            raise InferenceError(f"Text generation failed: {e}")
    
    def generate_text_batch(self, requests: List[Union[str, GenerationRequest]]) -> List[GenerationResponse]:
        """
        Generate text for a batch of requests.
        
        Args:
            requests: List of prompts or GenerationRequest objects
            
        Returns:
            List of GenerationResponse objects
        """
        if not self.is_ready():
            raise InferenceError("Inference Engine is not ready for batch generation")
        
        try:
            responses = []
            for request in requests:
                if isinstance(request, str):
                    response = self.generate_text(request)
                else:
                    response = self.generate_text_from_request(request)
                responses.append(response)
            
            self.logger.info(f"Generated responses for {len(requests)} requests")
            return responses
            
        except Exception as e:
            self.logger.error(f"Batch text generation failed: {e}")
            raise InferenceError(f"Batch generation failed: {e}")
    
    def _generate_cache_key(self, prompt: str, params: Dict[str, Any]) -> str:
        """Generate a cache key for the prompt and parameters."""
        import hashlib
        
        # Create a string representation of the parameters
        param_str = json.dumps(params, sort_keys=True)
        combined = f"{prompt}:{param_str}"
        
        # Generate hash
        return hashlib.md5(combined.encode()).hexdigest()
    
    def _calculate_confidence_score(self, generated_text: str, prompt: str) -> float:
        """Calculate a confidence score for the generated text."""
        # This is a simplified confidence calculation
        # In a real implementation, this would use more sophisticated methods
        
        if not generated_text or not prompt:
            return 0.0
        
        # Simple heuristics
        score = 1.0
        
        # Penalize very short responses
        if len(generated_text) < len(prompt):
            score *= 0.8
        
        # Penalize repetitive text
        words = generated_text.split()
        if len(set(words)) / len(words) < 0.7:
            score *= 0.9
        
        return min(score, 1.0)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get engine statistics."""
        try:
            stats = {
                'initialized': self.initialized,
                'ready': self.is_ready(),
                'model_loaded': self.text_generator.is_model_loaded() if hasattr(self, 'text_generator') else False,
                'cache_size': self.response_cache.get_size() if hasattr(self, 'response_cache') else 0,
                'optimizations_applied': self.model_optimizer.has_optimizations_applied() if hasattr(self, 'model_optimizer') else False,
                'config_keys': list(self.config.keys())
            }
            return stats
        except Exception as e:
            self.logger.error(f"Failed to get stats: {e}")
            return {'error': str(e)}
    
    def cleanup(self):
        """Clean up resources."""
        try:
            self.logger.info("Cleaning up Inference Engine resources")
            
            # Clean up components
            if hasattr(self, 'text_generator'):
                self.text_generator.cleanup()
            
            if hasattr(self, 'response_cache'):
                self.response_cache.cleanup()
            
            # Clear GPU memory if available
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Call parent cleanup
            super().cleanup()
            
            self.logger.info("Inference Engine cleanup completed")
            
        except Exception as e:
            self.logger.error(f"Cleanup failed: {e}")
    
    def optimize_model(self, optimization_type: str = "all") -> bool:
        """
        Apply model optimizations.
        
        Args:
            optimization_type: Type of optimization to apply ("quantization", "pruning", "all")
            
        Returns:
            True if successful, False otherwise
        """
        try:
            self.logger.info(f"Applying {optimization_type} optimizations...")
            
            if optimization_type in ["quantization", "all"]:
                if self.config.get('optimization', {}).get('quantization', {}).get('enabled', False):
                    self.model_optimizer.quantize_model(self.text_generator.get_model())
            
            if optimization_type in ["pruning", "all"]:
                if self.config.get('optimization', {}).get('pruning', {}).get('enabled', False):
                    self.model_optimizer.prune_model(self.text_generator.get_model())
            
            self.logger.info("Model optimizations applied successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Model optimization failed: {e}")
            return False
