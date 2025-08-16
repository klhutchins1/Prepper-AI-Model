"""
Model Manager for Inference Engine.

This module provides high-level model management functionality including
model selection, loading, optimization, and lifecycle management.
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, Optional, Any, List
from dataclasses import dataclass

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from models.model_loader import ModelLoader
from models.model_optimizer import ModelOptimizer

logger = logging.getLogger(__name__)

@dataclass
class ModelInfo:
    """Information about a model."""
    name: str
    path: str
    size_gb: float
    quantization: str
    is_optimized: bool
    device: str
    memory_usage_gb: float

class ModelManager:
    """Manages model loading, optimization, and lifecycle."""
    
    def __init__(self, config_path: str):
        """Initialize the model manager."""
        self.config = self._load_config(config_path)
        self.model_loader = ModelLoader(self.config)
        self.model_optimizer = ModelOptimizer(self.config)
        
        self.current_model = None
        self.current_tokenizer = None
        self.model_info = None
        
        self._setup_logging()
        logger.info("ModelManager initialized")
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from file."""
        with open(config_path, 'r') as f:
            config = json.load(f)
        logger.info(f"Configuration loaded from {config_path}")
        return config
    
    def _setup_logging(self):
        """Setup logging configuration."""
        log_config = self.config.get('logging', {})
        log_level = getattr(logging, log_config.get('level', 'INFO'))
        log_file = log_config.get('log_file', 'logs/inference_engine.log')
        
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        
        logging.basicConfig(
            level=log_level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
    
    def load_model(self, model_name: Optional[str] = None, 
                   force_reload: bool = False) -> bool:
        """Load a model for inference."""
        if self.current_model is not None and not force_reload:
            logger.info("Model already loaded, skipping load")
            return True
        
        try:
            if model_name is None:
                model_name = self.config['model_selection']['base_model']
            
            logger.info(f"Loading model: {model_name}")
            
            self.current_model, self.current_tokenizer = self.model_loader.load_model(
                model_name, self.config
            )
            
            self.model_info = self._create_model_info(model_name)
            
            logger.info(f"Model {model_name} loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {e}")
            return False
    
    def _create_model_info(self, model_name: str) -> ModelInfo:
        """Create model info for the currently loaded model."""
        if self.current_model is None:
            return None
        
        device = next(self.current_model.parameters()).device
        memory_usage_gb = self._estimate_memory_usage()
        
        return ModelInfo(
            name=model_name,
            path=model_name,
            size_gb=0.0,
            quantization='none',
            is_optimized=False,
            device=str(device),
            memory_usage_gb=memory_usage_gb
        )
    
    def _estimate_memory_usage(self) -> float:
        """Estimate memory usage of current model in GB."""
        if self.current_model is None:
            return 0.0
        
        total_params = sum(p.numel() for p in self.current_model.parameters())
        memory_bytes = total_params * 4  # 4 bytes per parameter for float32
        return memory_bytes / (1024 ** 3)
    
    def optimize_model(self, optimization_type: str = 'all') -> bool:
        """Optimize the currently loaded model."""
        if self.current_model is None:
            logger.error("No model loaded for optimization")
            return False
        
        try:
            logger.info(f"Starting model optimization: {optimization_type}")
            
            if optimization_type in ['quantization', 'all']:
                self.current_model = self.model_optimizer.quantize_model(self.current_model)
            
            if optimization_type in ['pruning', 'all']:
                self.current_model = self.model_optimizer.prune_model(self.current_model)
            
            if self.model_info:
                self.model_info.is_optimized = True
                self.model_info.memory_usage_gb = self._estimate_memory_usage()
            
            logger.info("Model optimization completed successfully")
            return True
            
        except Exception as e:
            logger.error(f"Model optimization failed: {e}")
            return False
    
    def get_model_stats(self) -> Dict[str, Any]:
        """Get statistics about the current model."""
        if self.current_model is None:
            return {'status': 'no_model_loaded'}
        
        stats = {
            'model_name': self.model_info.name if self.model_info else 'unknown',
            'device': self.model_info.device if self.model_info else 'unknown',
            'memory_usage_gb': self.model_info.memory_usage_gb if self.model_info else 0.0,
            'is_optimized': self.model_info.is_optimized if self.model_info else False,
            'total_parameters': sum(p.numel() for p in self.current_model.parameters()),
            'trainable_parameters': sum(p.numel() for p in self.current_model.parameters() if p.requires_grad)
        }
        
        return stats
    
    def unload_model(self):
        """Unload the current model to free memory."""
        if self.current_model is not None:
            del self.current_model
            del self.current_tokenizer
            self.current_model = None
            self.current_tokenizer = None
            self.model_info = None
            
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            logger.info("Model unloaded successfully")
    
    def __del__(self):
        """Cleanup when object is destroyed."""
        self.unload_model()
