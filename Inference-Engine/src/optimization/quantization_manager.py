"""
Quantization Manager for Inference Engine.

This module provides advanced quantization techniques for model optimization.
"""

import logging
import torch
import torch.nn as nn
from typing import Dict, Any, Optional, Union
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np

logger = logging.getLogger(__name__)

class QuantizationManager:
    """Manages model quantization techniques."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize the quantization manager."""
        self.config = config
        self.quantization_config = config.get('quantization', {})
        logger.info("QuantizationManager initialized")
    
    def quantize_model(self, model: AutoModelForCausalLM, tokenizer: Optional[AutoTokenizer] = None) -> AutoModelForCausalLM:
        """Quantize a model using the configured method."""
        method = self.quantization_config.get('method', 'dynamic')
        dtype = self.quantization_config.get('dtype', 'int8')
        
        logger.info(f"Starting quantization with method: {method}, dtype: {dtype}")
        
        if method == 'dynamic':
            return self._dynamic_quantization(model, dtype)
        elif method == 'static':
            return self._static_quantization(model, tokenizer)
        elif method == 'bitsandbytes':
            return self._bitsandbytes_quantization(model, dtype)
        else:
            logger.warning(f"Unknown quantization method: {method}, using dynamic")
            return self._dynamic_quantization(model, dtype)
    
    def _dynamic_quantization(self, model: AutoModelForCausalLM, dtype: str) -> AutoModelForCausalLM:
        """Apply dynamic quantization."""
        try:
            logger.info(f"Applying dynamic quantization with {dtype}")
            
            if dtype == 'int8':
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
            
        except Exception as e:
            logger.error(f"Dynamic quantization failed: {e}")
            return model
    
    def _static_quantization(self, model: AutoModelForCausalLM, tokenizer: Optional[AutoTokenizer]) -> AutoModelForCausalLM:
        """Apply static quantization with calibration."""
        try:
            logger.info("Applying static quantization")
            
            # Prepare calibration data
            calibration_samples = self.quantization_config.get('calibration_samples', 1000)
            calibration_data = self._prepare_calibration_data(tokenizer, calibration_samples)
            
            # Set model to evaluation mode
            model.eval()
            
            # Prepare the model for static quantization
            model_prepared = torch.quantization.prepare(model)
            
            # Calibrate the model
            with torch.no_grad():
                for i, batch in enumerate(calibration_data):
                    if i >= calibration_samples:
                        break
                    _ = model_prepared(**batch)
            
            # Convert to quantized model
            quantized_model = torch.quantization.convert(model_prepared)
            
            logger.info("Static quantization completed successfully")
            return quantized_model
            
        except Exception as e:
            logger.error(f"Static quantization failed: {e}")
            return model
    
    def _bitsandbytes_quantization(self, model: AutoModelForCausalLM, dtype: str) -> AutoModelForCausalLM:
        """Apply bitsandbytes quantization."""
        try:
            logger.info(f"Applying bitsandbytes quantization with {dtype}")
            
            # Try to import bitsandbytes
            try:
                import bitsandbytes as bnb
            except ImportError:
                logger.warning("bitsandbytes not available, falling back to dynamic quantization")
                return self._dynamic_quantization(model, dtype)
            
            if dtype == 'int4':
                # Load model in 4-bit
                model = bnb.nn.Linear4bit.from_pretrained(
                    model,
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16
                )
            elif dtype == 'int8':
                # Load model in 8-bit
                model = bnb.nn.Linear8bitLt.from_pretrained(
                    model,
                    load_in_8bit=True
                )
            else:
                logger.warning(f"Unsupported dtype {dtype}, using INT8")
                model = bnb.nn.Linear8bitLt.from_pretrained(
                    model,
                    load_in_8bit=True
                )
            
            logger.info("Bitsandbytes quantization completed successfully")
            return model
            
        except Exception as e:
            logger.error(f"Bitsandbytes quantization failed: {e}")
            return model
    
    def _prepare_calibration_data(self, tokenizer: Optional[AutoTokenizer], num_samples: int) -> list:
        """Prepare calibration data for quantization."""
        if tokenizer is None:
            logger.warning("No tokenizer provided, using dummy calibration data")
            return self._create_dummy_calibration_data(num_samples)
        
        # Create sample texts for calibration
        sample_texts = [
            "This is a sample text for calibration.",
            "The quick brown fox jumps over the lazy dog.",
            "Machine learning models require careful optimization.",
            "Quantization reduces model size and improves inference speed.",
            "Emergency preparedness is crucial for survival situations."
        ] * (num_samples // len(sample_texts) + 1)
        
        calibration_data = []
        for i in range(num_samples):
            text = sample_texts[i % len(sample_texts)]
            inputs = tokenizer(
                text,
                return_tensors="pt",
                max_length=512,
                truncation=True,
                padding=True
            )
            calibration_data.append(inputs)
        
        return calibration_data
    
    def _create_dummy_calibration_data(self, num_samples: int) -> list:
        """Create dummy calibration data when no tokenizer is available."""
        dummy_data = []
        for i in range(num_samples):
            # Create dummy input tensors
            inputs = {
                'input_ids': torch.randint(0, 1000, (1, 512)),
                'attention_mask': torch.ones(1, 512)
            }
            dummy_data.append(inputs)
        
        return dummy_data
    
    def get_quantization_stats(self, model: AutoModelForCausalLM) -> Dict[str, Any]:
        """Get statistics about the quantized model."""
        try:
            total_params = sum(p.numel() for p in model.parameters())
            quantized_params = 0
            
            for name, module in model.named_modules():
                if hasattr(module, 'weight') and hasattr(module.weight, 'dtype'):
                    if module.weight.dtype in [torch.qint8, torch.quint8]:
                        quantized_params += module.weight.numel()
            
            stats = {
                'total_parameters': total_params,
                'quantized_parameters': quantized_params,
                'quantization_ratio': quantized_params / total_params if total_params > 0 else 0,
                'model_size_mb': sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 * 1024)
            }
            
            return stats
            
        except Exception as e:
            logger.error(f"Failed to get quantization stats: {e}")
            return {'error': str(e)}




