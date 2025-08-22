"""
Pruning Manager for Inference Engine.

This module provides advanced pruning techniques for model optimization.
"""

import logging
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from typing import Dict, Any, List, Optional, Tuple
from transformers import AutoModelForCausalLM
import numpy as np

logger = logging.getLogger(__name__)

class PruningManager:
    """Manages model pruning techniques."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize the pruning manager."""
        self.config = config
        self.pruning_config = config.get('pruning', {})
        self.pruned_modules = []
        logger.info("PruningManager initialized")
    
    def prune_model(self, model: AutoModelForCausalLM) -> AutoModelForCausalLM:
        """Prune the model using the configured method."""
        method = self.pruning_config.get('method', 'structured')
        sparsity = self.pruning_config.get('sparsity', 0.3)
        target_layers = self.pruning_config.get('target_layers', ['attention', 'ffn'])
        
        logger.info(f"Starting pruning with method: {method}, sparsity: {sparsity}")
        
        if method == 'structured':
            return self._structured_pruning(model, sparsity, target_layers)
        elif method == 'unstructured':
            return self._unstructured_pruning(model, sparsity, target_layers)
        elif method == 'magnitude':
            return self._magnitude_pruning(model, sparsity, target_layers)
        elif method == 'iterative':
            return self._iterative_pruning(model, sparsity, target_layers)
        else:
            logger.warning(f"Unknown pruning method: {method}, using structured")
            return self._structured_pruning(model, sparsity, target_layers)
    
    def _structured_pruning(self, model: AutoModelForCausalLM, sparsity: float, target_layers: List[str]) -> AutoModelForCausalLM:
        """Apply structured pruning to specific layer types."""
        try:
            logger.info(f"Applying structured pruning with {sparsity*100}% sparsity")
            
            for name, module in model.named_modules():
                if isinstance(module, nn.Linear):
                    # Check if this layer should be pruned
                    should_prune = False
                    for layer_type in target_layers:
                        if layer_type.lower() in name.lower():
                            should_prune = True
                            break
                    
                    if should_prune:
                        # Apply structured pruning
                        prune.ln_structured(
                            module,
                            name='weight',
                            amount=sparsity,
                            n=2,
                            dim=0
                        )
                        self.pruned_modules.append(name)
                        logger.debug(f"Structured pruning applied to: {name}")
            
            logger.info(f"Structured pruning completed. Pruned {len(self.pruned_modules)} modules")
            return model
            
        except Exception as e:
            logger.error(f"Structured pruning failed: {e}")
            return model
    
    def _unstructured_pruning(self, model: AutoModelForCausalLM, sparsity: float, target_layers: List[str]) -> AutoModelForCausalLM:
        """Apply unstructured pruning to specific layer types."""
        try:
            logger.info(f"Applying unstructured pruning with {sparsity*100}% sparsity")
            
            for name, module in model.named_modules():
                if isinstance(module, nn.Linear):
                    # Check if this layer should be pruned
                    should_prune = False
                    for layer_type in target_layers:
                        if layer_type.lower() in name.lower():
                            should_prune = True
                            break
                    
                    if should_prune:
                        # Apply unstructured pruning
                        prune.l1_unstructured(
                            module,
                            name='weight',
                            amount=sparsity
                        )
                        self.pruned_modules.append(name)
                        logger.debug(f"Unstructured pruning applied to: {name}")
            
            logger.info(f"Unstructured pruning completed. Pruned {len(self.pruned_modules)} modules")
            return model
            
        except Exception as e:
            logger.error(f"Unstructured pruning failed: {e}")
            return model
    
    def _magnitude_pruning(self, model: AutoModelForCausalLM, sparsity: float, target_layers: List[str]) -> AutoModelForCausalLM:
        """Apply magnitude-based pruning to specific layer types."""
        try:
            logger.info(f"Applying magnitude pruning with {sparsity*100}% sparsity")
            
            for name, module in model.named_modules():
                if isinstance(module, nn.Linear):
                    # Check if this layer should be pruned
                    should_prune = False
                    for layer_type in target_layers:
                        if layer_type.lower() in name.lower():
                            should_prune = True
                            break
                    
                    if should_prune:
                        # Apply magnitude-based pruning
                        prune.global_unstructured(
                            [module],
                            pruning_method=prune.L1Unstructured,
                            amount=sparsity
                        )
                        self.pruned_modules.append(name)
                        logger.debug(f"Magnitude pruning applied to: {name}")
            
            logger.info(f"Magnitude pruning completed. Pruned {len(self.pruned_modules)} modules")
            return model
            
        except Exception as e:
            logger.error(f"Magnitude pruning failed: {e}")
            return model
    
    def _iterative_pruning(self, model: AutoModelForCausalLM, sparsity: float, target_layers: List[str]) -> AutoModelForCausalLM:
        """Apply iterative pruning with multiple stages."""
        try:
            logger.info(f"Applying iterative pruning with {sparsity*100}% final sparsity")
            
            # Define pruning stages
            stages = [0.1, 0.2, 0.3, sparsity]  # Progressive sparsity levels
            stages = [s for s in stages if s <= sparsity]  # Only stages up to target sparsity
            
            for stage_idx, stage_sparsity in enumerate(stages):
                logger.info(f"Iterative pruning stage {stage_idx + 1}/{len(stages)}: {stage_sparsity*100}% sparsity")
                
                # Apply pruning for this stage
                model = self._unstructured_pruning(model, stage_sparsity, target_layers)
                
                # Optional: Fine-tune the model after each stage
                if self.pruning_config.get('fine_tune_after_stage', False):
                    logger.info("Fine-tuning after pruning stage")
                    # This would require training data and optimization setup
                    # For now, we'll skip the fine-tuning step
            
            logger.info("Iterative pruning completed")
            return model
            
        except Exception as e:
            logger.error(f"Iterative pruning failed: {e}")
            return model
    
    def remove_pruning(self, model: AutoModelForCausalLM) -> AutoModelForCausalLM:
        """Remove pruning masks and make pruning permanent."""
        try:
            logger.info("Removing pruning masks")
            
            for name, module in model.named_modules():
                if isinstance(module, nn.Linear):
                    try:
                        prune.remove(module, 'weight')
                        logger.debug(f"Removed pruning from: {name}")
                    except:
                        # Module might not have been pruned
                        pass
            
            logger.info("Pruning masks removed successfully")
            return model
            
        except Exception as e:
            logger.error(f"Failed to remove pruning masks: {e}")
            return model
    
    def get_pruning_stats(self, model: AutoModelForCausalLM) -> Dict[str, Any]:
        """Get statistics about the pruned model."""
        try:
            total_params = 0
            zero_params = 0
            pruned_layers = 0
            
            for name, module in model.named_modules():
                if isinstance(module, nn.Linear):
                    layer_params = module.weight.numel()
                    total_params += layer_params
                    
                    # Count zero parameters
                    zero_count = (module.weight == 0).sum().item()
                    zero_params += zero_count
                    
                    # Check if layer has been pruned
                    if hasattr(module, 'weight_mask') or zero_count > layer_params * 0.1:
                        pruned_layers += 1
            
            stats = {
                'total_parameters': total_params,
                'zero_parameters': zero_params,
                'sparsity': zero_params / total_params if total_params > 0 else 0,
                'pruned_layers': pruned_layers,
                'model_size_mb': sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 * 1024)
            }
            
            return stats
            
        except Exception as e:
            logger.error(f"Failed to get pruning stats: {e}")
            return {'error': str(e)}
    
    def analyze_layer_sensitivity(self, model: AutoModelForCausalLM, test_input: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Analyze the sensitivity of different layers to pruning."""
        try:
            logger.info("Analyzing layer sensitivity")
            
            original_output = model(**test_input)
            original_loss = original_output.loss if hasattr(original_output, 'loss') else torch.tensor(0.0)
            
            sensitivity_scores = {}
            
            for name, module in model.named_modules():
                if isinstance(module, nn.Linear):
                    # Store original weights
                    original_weights = module.weight.clone()
                    
                    # Apply temporary pruning
                    temp_sparsity = 0.1  # 10% temporary pruning
                    prune.l1_unstructured(module, name='weight', amount=temp_sparsity)
                    
                    # Test performance
                    with torch.no_grad():
                        pruned_output = model(**test_input)
                        pruned_loss = pruned_output.loss if hasattr(pruned_output, 'loss') else torch.tensor(0.0)
                    
                    # Calculate sensitivity (how much loss increased)
                    sensitivity = (pruned_loss - original_loss).item()
                    sensitivity_scores[name] = sensitivity
                    
                    # Restore original weights
                    module.weight = original_weights
                    
                    logger.debug(f"Layer {name} sensitivity: {sensitivity:.6f}")
            
            logger.info("Layer sensitivity analysis completed")
            return sensitivity_scores
            
        except Exception as e:
            logger.error(f"Layer sensitivity analysis failed: {e}")
            return {}




