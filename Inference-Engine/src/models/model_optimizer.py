"""
Model Optimizer for Inference Engine.

This module provides functionality for optimizing models through quantization,
pruning, and other techniques to reduce memory usage and improve inference speed.
"""

import logging
from typing import Dict, Any, Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

logger = logging.getLogger(__name__)

class ModelOptimizer:
    """Handles model optimization techniques."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize the model optimizer.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.optimization_config = config.get('optimization', {})
        
    def quantize_model(self, model: AutoModelForCausalLM) -> AutoModelForCausalLM:
        """Quantize the model to reduce memory usage.
        
        Args:
            model: Model to quantize
            
        Returns:
            Quantized model
        """
        quantization_config = self.optimization_config.get('quantization', {})
        
        if not quantization_config.get('enabled', True):
            logger.info("Quantization disabled, skipping")
            return model
        
        try:
            logger.info("Starting model quantization...")
            
            # Get quantization settings
            dtype = quantization_config.get('dtype', 'int8')
            method = quantization_config.get('method', 'dynamic')
            
            if method == 'dynamic':
                logger.info(f"Applying dynamic quantization with {dtype}")
                
                if dtype == 'int8':
                    quantized_model = torch.quantization.quantize_dynamic(
                        model,
                        {nn.Linear},
                        dtype=torch.qint8
                    )
                elif dtype == 'int4':
                    # For int4, we'll use a simpler approach
                    logger.warning("INT4 quantization not fully implemented, using INT8")
                    quantized_model = torch.quantization.quantize_dynamic(
                        model,
                        {nn.Linear},
                        dtype=torch.qint8
                    )
                else:
                    logger.warning(f"Unsupported dtype {dtype}, using INT8")
                    quantized_model = torch.quantization.quantize_dynamic(
                        model,
                        {nn.Linear},
                        dtype=torch.qint8
                    )
                
                logger.info("Dynamic quantization completed successfully")
                return quantized_model
            
            else:
                logger.warning(f"Quantization method {method} not implemented, skipping")
                return model
                
        except Exception as e:
            logger.error(f"Quantization failed: {e}")
            return model
    
    def prune_model(self, model: AutoModelForCausalLM) -> AutoModelForCausalLM:
        """Prune the model to reduce size.
        
        Args:
            model: Model to prune
            
        Returns:
            Pruned model
        """
        pruning_config = self.optimization_config.get('pruning', {})
        
        if not pruning_config.get('enabled', True):
            logger.info("Pruning disabled, skipping")
            return model
        
        try:
            logger.info("Starting model pruning...")
            
            # Get pruning settings
            method = pruning_config.get('method', 'structured')
            sparsity = pruning_config.get('sparsity', 0.3)
            target_layers = pruning_config.get('target_layers', ['attention', 'ffn'])
            
            if method == 'structured':
                logger.info(f"Applying structured pruning with {sparsity*100}% sparsity")
                
                # Apply pruning to attention layers
                if 'attention' in target_layers:
                    self._prune_attention_layers(model, sparsity)
                
                # Apply pruning to feed-forward layers
                if 'ffn' in target_layers:
                    self._prune_ffn_layers(model, sparsity)
                
                logger.info("Structured pruning completed successfully")
                return model
            
            else:
                logger.warning(f"Pruning method {method} not implemented, skipping")
                return model
                
        except Exception as e:
            logger.error(f"Pruning failed: {e}")
            return model
    
    def _prune_attention_layers(self, model: AutoModelForCausalLM, sparsity: float):
        """Prune attention layers in the model."""
        for name, module in model.named_modules():
            if 'attention' in name.lower() and hasattr(module, 'weight'):
                if isinstance(module, nn.Linear):
                    # Apply L1 unstructured pruning
                    torch.nn.utils.prune.l1_unstructured(
                        module,
                        name='weight',
                        amount=sparsity
                    )
                    logger.debug(f"Pruned attention layer: {name}")
    
    def _prune_ffn_layers(self, model: AutoModelForCausalLM, sparsity: float):
        """Prune feed-forward layers in the model."""
        for name, module in model.named_modules():
            if any(ffn_name in name.lower() for ffn_name in ['mlp', 'ffn', 'feed_forward']):
                if isinstance(module, nn.Linear):
                    # Apply L1 unstructured pruning
                    torch.nn.utils.prune.l1_unstructured(
                        module,
                        name='weight',
                        amount=sparsity
                    )
                    logger.debug(f"Pruned FFN layer: {name}")
    
    def optimize_for_inference(self, model: AutoModelForCausalLM) -> AutoModelForCausalLM:
        """Apply general inference optimizations.
        
        Args:
            model: Model to optimize
            
        Returns:
            Optimized model
        """
        try:
            logger.info("Applying inference optimizations...")
            
            # Set model to evaluation mode
            model.eval()
            
            # Enable torch optimizations
            torch.backends.cudnn.benchmark = True
            
            # Fuse operations if possible
            if hasattr(model, 'fuse_layers'):
                model.fuse_layers()
                logger.info("Fused model layers")
            
            # Optimize memory usage
            if hasattr(model, 'half'):
                model = model.half()
                logger.info("Converted model to half precision")
            
            logger.info("Inference optimizations completed")
            return model
            
        except Exception as e:
            logger.error(f"Inference optimization failed: {e}")
            return model
    
    def get_optimization_stats(self, model: AutoModelForCausalLM) -> Dict[str, Any]:
        """Get statistics about model optimization.
        
        Args:
            model: Model to analyze
            
        Returns:
            Dictionary with optimization statistics
        """
        try:
            total_params = sum(p.numel() for p in model.parameters())
            zero_params = sum((p == 0).sum().item() for p in model.parameters())
            
            stats = {
                'total_parameters': total_params,
                'zero_parameters': zero_params,
                'sparsity': zero_params / total_params if total_params > 0 else 0,
                'model_size_mb': sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 * 1024)
            }
            
            return stats
            
        except Exception as e:
            logger.error(f"Failed to get optimization stats: {e}")
            return {'error': str(e)}
    
    def save_optimized_model(self, model: AutoModelForCausalLM, save_path: str) -> bool:
        """Save the optimized model.
        
        Args:
            model: Optimized model to save
            save_path: Path to save the model
            
        Returns:
            True if save successful, False otherwise
        """
        try:
            logger.info(f"Saving optimized model to {save_path}")
            
            # Save the model
            torch.save(model.state_dict(), save_path)
            
            logger.info(f"Optimized model saved to {save_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save optimized model: {e}")
            return False




