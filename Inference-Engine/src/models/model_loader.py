"""
Model Loader for Inference Engine.

This module provides functionality for loading models from various sources
including Hugging Face Hub, local files, and optimized model formats.
"""

import os
import logging
from typing import Tuple, Dict, Any, Optional
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig

logger = logging.getLogger(__name__)

class ModelLoader:
    """Handles model loading from various sources."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize the model loader.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.memory_config = config.get('memory_management', {})
        
    def load_model(self, model_name: str, config: Dict[str, Any]) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
        """Load a model and tokenizer.
        
        Args:
            model_name: Name or path of the model to load
            config: Configuration dictionary
            
        Returns:
            Tuple of (model, tokenizer)
        """
        logger.info(f"Loading model: {model_name}")
        
        # Check if model exists locally first
        local_path = self._find_local_model(model_name)
        if local_path:
            logger.info(f"Found local model at: {local_path}")
            return self._load_local_model(local_path)
        
        # Try to load from Hugging Face Hub
        logger.info(f"Loading model from Hugging Face Hub: {model_name}")
        return self._load_from_hub(model_name)
    
    def _find_local_model(self, model_name: str) -> Optional[str]:
        """Find if model exists locally."""
        # Check in optimized_models directory
        models_dir = Path("optimized_models")
        if models_dir.exists():
            model_path = models_dir / model_name
            if model_path.exists() and model_path.is_dir():
                return str(model_path)
        
        # Check if it's already a local path
        if os.path.exists(model_name) and os.path.isdir(model_name):
            return model_name
        
        return None
    
    def _load_local_model(self, model_path: str) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
        """Load model from local path."""
        try:
            logger.info(f"Loading local model from: {model_path}")
            
            # Load tokenizer
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            
            # Load model with memory optimizations
            model = self._load_model_with_optimizations(model_path)
            
            return model, tokenizer
            
        except Exception as e:
            logger.error(f"Failed to load local model from {model_path}: {e}")
            raise
    
    def _load_from_hub(self, model_name: str) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
        """Load model from Hugging Face Hub."""
        try:
            logger.info(f"Loading model from Hub: {model_name}")
            
            # Load tokenizer
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            
            # Load model with memory optimizations
            model = self._load_model_with_optimizations(model_name)
            
            return model, tokenizer
            
        except Exception as e:
            logger.error(f"Failed to load model from Hub {model_name}: {e}")
            raise
    
    def _load_model_with_optimizations(self, model_name: str) -> AutoModelForCausalLM:
        """Load model with memory optimizations."""
        # Get memory management settings
        max_memory_gb = self.memory_config.get('max_memory_gb', 2.0)
        enable_gradient_checkpointing = self.memory_config.get('enable_gradient_checkpointing', True)
        enable_memory_efficient_attention = self.memory_config.get('enable_memory_efficient_attention', True)
        
        # Calculate device map for memory optimization
        device_map = self._calculate_device_map(max_memory_gb)
        
        # Load model configuration
        config = AutoConfig.from_pretrained(model_name)
        
        # Apply memory optimizations
        if enable_gradient_checkpointing:
            config.gradient_checkpointing = True
            logger.info("Enabled gradient checkpointing")
        
        if enable_memory_efficient_attention:
            config.use_memory_efficient_attention = True
            logger.info("Enabled memory efficient attention")
        
        # Load model
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            config=config,
            device_map=device_map,
            torch_dtype=torch.float16,  # Use half precision to save memory
            low_cpu_mem_usage=True
        )
        
        # Set model to evaluation mode
        model.eval()
        
        logger.info(f"Model loaded successfully with device map: {device_map}")
        return model
    
    def _calculate_device_map(self, max_memory_gb: float) -> str:
        """Calculate device map for memory optimization."""
        if torch.cuda.is_available():
            # Check available GPU memory
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            
            if gpu_memory >= max_memory_gb:
                logger.info(f"Using GPU with {gpu_memory:.1f}GB memory")
                return "auto"
            else:
                logger.info(f"GPU memory ({gpu_memory:.1f}GB) insufficient, using CPU")
                return "cpu"
        else:
            logger.info("CUDA not available, using CPU")
            return "cpu"
    
    def save_model(self, model: AutoModelForCausalLM, tokenizer: AutoTokenizer, 
                   save_path: str) -> bool:
        """Save model and tokenizer to local path.
        
        Args:
            model: Model to save
            tokenizer: Tokenizer to save
            save_path: Path to save the model
            
        Returns:
            True if save successful, False otherwise
        """
        try:
            logger.info(f"Saving model to: {save_path}")
            
            # Create directory if it doesn't exist
            os.makedirs(save_path, exist_ok=True)
            
            # Save model and tokenizer
            model.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)
            
            logger.info(f"Model saved successfully to {save_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save model to {save_path}: {e}")
            return False
    
    def get_model_info(self, model_name: str) -> Dict[str, Any]:
        """Get information about a model.
        
        Args:
            model_name: Name or path of the model
            
        Returns:
            Dictionary with model information
        """
        try:
            config = AutoConfig.from_pretrained(model_name)
            
            info = {
                'model_name': model_name,
                'model_type': config.model_type,
                'vocab_size': config.vocab_size,
                'hidden_size': config.hidden_size,
                'num_attention_heads': config.num_attention_heads,
                'num_hidden_layers': config.num_hidden_layers,
                'max_position_embeddings': config.max_position_embeddings,
                'architectures': config.architectures
            }
            
            return info
            
        except Exception as e:
            logger.error(f"Failed to get model info for {model_name}: {e}")
            return {'error': str(e)}




