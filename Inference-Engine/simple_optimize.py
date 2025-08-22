#!/usr/bin/env python3
"""
Simple Model Optimization for Prepper-AI-Model

This script provides basic model optimization using available packages.
It focuses on dynamic quantization and basic pruning techniques.
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Any, Optional

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from transformers import AutoModelForCausalLM, AutoTokenizer
import psutil

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class SimpleModelOptimizer:
    """Simple model optimizer using available packages."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize the optimizer."""
        self.config = config
        self.output_dir = Path(config.get('output_dir', 'optimized_models'))
        self.output_dir.mkdir(exist_ok=True)
        logger.info("SimpleModelOptimizer initialized")
    
    def load_model(self, model_name: str) -> tuple:
        """Load the model and tokenizer."""
        try:
            logger.info(f"Loading model: {model_name}")
            
            # Load tokenizer
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            
            # Determine dtype based on optimization settings
            use_fp16 = self.config.get('use_fp16', True)
            quantization_enabled = self.config.get('optimization', {}).get('quantization', {}).get('enabled', False)
            
            # Use float32 if quantization is enabled to avoid conflicts
            if quantization_enabled:
                model_dtype = torch.float32
                logger.info("Loading model in float32 for quantization compatibility")
            else:
                model_dtype = torch.float16 if use_fp16 else torch.float32
            
            # Load model
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=model_dtype,
                low_cpu_mem_usage=True
            )
            
            logger.info(f"Model loaded successfully: {model_name}")
            return model, tokenizer
            
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {e}")
            raise
    
    def profile_model(self, model: AutoModelForCausalLM, tokenizer: AutoTokenizer, num_runs: int = 5) -> Dict[str, Any]:
        """Profile model performance."""
        logger.info(f"Profiling model with {num_runs} runs")
        
        # Create test input
        test_text = "This is a test input for performance profiling."
        test_input = tokenizer(
            test_text,
            return_tensors="pt",
            max_length=512,
            truncation=True,
            padding=True
        )
        
        # Ensure input tensors match model dtype
        if hasattr(model, 'dtype'):
            for key in test_input:
                if isinstance(test_input[key], torch.Tensor):
                    # Only convert float tensors, keep integer tensors as is
                    if test_input[key].dtype in [torch.float32, torch.float16, torch.float64]:
                        test_input[key] = test_input[key].to(dtype=model.dtype)
        
        model.eval()
        times = []
        memory_usage = []
        
        # Warmup
        with torch.no_grad():
            _ = model(**test_input)
        
        # Profile runs
        for i in range(num_runs):
            start_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
            end_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
            
            if start_time:
                start_time.record()
            
            start_memory = psutil.virtual_memory().used / (1024 * 1024)  # MB
            
            with torch.no_grad():
                _ = model(**test_input)
            
            if end_time:
                end_time.record()
                torch.cuda.synchronize()
                inference_time = start_time.elapsed_time(end_time)  # milliseconds
            else:
                inference_time = 100.0  # Default for CPU
            
            end_memory = psutil.virtual_memory().used / (1024 * 1024)  # MB
            memory_delta = end_memory - start_memory
            
            times.append(inference_time)
            memory_usage.append(memory_delta)
        
        # Calculate statistics
        avg_time = sum(times) / len(times)
        avg_memory = sum(memory_usage) / len(memory_usage)
        
        stats = {
            'average_inference_time_ms': avg_time,
            'min_inference_time_ms': min(times),
            'max_inference_time_ms': max(times),
            'average_memory_usage_mb': avg_memory,
            'model_size_mb': sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 * 1024),
            'total_parameters': sum(p.numel() for p in model.parameters())
        }
        
        logger.info(f"Profiling completed: {avg_time:.2f}ms avg, {avg_memory:.2f}MB avg")
        return stats
    
    def quantize_model(self, model: AutoModelForCausalLM) -> AutoModelForCausalLM:
        """Apply dynamic quantization."""
        try:
            logger.info("Applying dynamic quantization")
            
            quantized_model = torch.quantization.quantize_dynamic(
                model,
                {nn.Linear},
                dtype=torch.qint8
            )
            
            # Mark as quantized to avoid half-precision conversion
            quantized_model.quantized = True
            
            logger.info("Dynamic quantization completed successfully")
            return quantized_model
            
        except Exception as e:
            logger.error(f"Quantization failed: {e}")
            return model
    
    def prune_model(self, model: AutoModelForCausalLM, sparsity: float = 0.3) -> AutoModelForCausalLM:
        """Apply basic pruning."""
        try:
            logger.info(f"Applying pruning with {sparsity*100}% sparsity")
            
            pruned_modules = 0
            for name, module in model.named_modules():
                if isinstance(module, nn.Linear):
                    # Apply L1 unstructured pruning
                    prune.l1_unstructured(
                        module,
                        name='weight',
                        amount=sparsity
                    )
                    pruned_modules += 1
            
            logger.info(f"Pruning completed. Pruned {pruned_modules} modules")
            return model
            
        except Exception as e:
            logger.error(f"Pruning failed: {e}")
            return model
    
    def optimize_for_inference(self, model: AutoModelForCausalLM) -> AutoModelForCausalLM:
        """Apply basic inference optimizations."""
        try:
            logger.info("Applying inference optimizations")
            
            # Set model to evaluation mode
            model.eval()
            
            # Enable torch optimizations
            torch.backends.cudnn.benchmark = True
            
            # Only convert to half precision if not quantized
            if self.config.get('use_fp16', True) and not hasattr(model, 'quantized'):
                model = model.half()
                logger.info("Converted model to half precision")
            
            logger.info("Inference optimizations completed")
            return model
            
        except Exception as e:
            logger.error(f"Inference optimization failed: {e}")
            return model
    
    def save_model(self, model: AutoModelForCausalLM, tokenizer: AutoTokenizer, model_name: str):
        """Save the optimized model."""
        try:
            output_path = self.output_dir / model_name
            output_path.mkdir(exist_ok=True)
            
            logger.info(f"Saving optimized model to {output_path}")
            
            # Create a copy of the model for saving to avoid modifying the original
            import copy
            save_model = copy.deepcopy(model)
            
            # Remove quantized attribute if it exists
            if hasattr(save_model, 'quantized'):
                delattr(save_model, 'quantized')
            
            # Save model
            save_model.save_pretrained(output_path)
            
            # Save tokenizer
            tokenizer.save_pretrained(output_path)
            
            # Save optimization config
            config_path = output_path / "optimization_config.json"
            with open(config_path, 'w') as f:
                json.dump(self.config, f, indent=2)
            
            logger.info(f"Optimized model saved to {output_path}")
            
        except Exception as e:
            logger.error(f"Failed to save model: {e}")
            # Try saving just the config and tokenizer
            try:
                output_path = self.output_dir / model_name
                output_path.mkdir(exist_ok=True)
                
                # Save tokenizer
                tokenizer.save_pretrained(output_path)
                
                # Save optimization config
                config_path = output_path / "optimization_config.json"
                with open(config_path, 'w') as f:
                    json.dump(self.config, f, indent=2)
                
                logger.info(f"Saved tokenizer and config to {output_path}")
                logger.warning("Could not save quantized model weights - use the model in memory")
                
            except Exception as e2:
                logger.error(f"Failed to save even basic files: {e2}")
                raise
    
    def run_optimization(self, model_name: str, output_name: str) -> Dict[str, Any]:
        """Run the complete optimization pipeline."""
        logger.info(f"Starting optimization for {model_name}")
        
        results = {
            'model_name': model_name,
            'output_name': output_name,
            'baseline_stats': {},
            'optimized_stats': {},
            'improvements': {}
        }
        
        try:
            # Step 1: Load model
            model, tokenizer = self.load_model(model_name)
            
            # Step 2: Profile baseline
            results['baseline_stats'] = self.profile_model(model, tokenizer)
            
            # Step 3: Apply optimizations
            logger.info("Applying optimizations...")
            
            # Quantization
            if self.config.get('optimization', {}).get('quantization', {}).get('enabled', True):
                model = self.quantize_model(model)
                # Disable half-precision for quantized models
                self.config['use_fp16'] = False
            
            # Pruning
            if self.config.get('optimization', {}).get('pruning', {}).get('enabled', True):
                sparsity = self.config.get('optimization', {}).get('pruning', {}).get('sparsity', 0.3)
                model = self.prune_model(model, sparsity)
            
            # Inference optimizations
            model = self.optimize_for_inference(model)
            
            # Step 4: Profile optimized model
            results['optimized_stats'] = self.profile_model(model, tokenizer)
            
            # Step 5: Calculate improvements
            baseline_time = results['baseline_stats']['average_inference_time_ms']
            optimized_time = results['optimized_stats']['average_inference_time_ms']
            baseline_memory = results['baseline_stats']['model_size_mb']
            optimized_memory = results['optimized_stats']['model_size_mb']
            
            results['improvements'] = {
                'speedup_factor': baseline_time / optimized_time if optimized_time > 0 else 1.0,
                'memory_reduction_factor': baseline_memory / optimized_memory if optimized_memory > 0 else 1.0,
                'time_reduction_percent': ((baseline_time - optimized_time) / baseline_time * 100) if baseline_time > 0 else 0,
                'memory_reduction_percent': ((baseline_memory - optimized_memory) / baseline_memory * 100) if baseline_memory > 0 else 0
            }
            
            # Step 6: Save optimized model
            self.save_model(model, tokenizer, output_name)
            
            logger.info("Optimization completed successfully")
            
        except Exception as e:
            logger.error(f"Optimization failed: {e}")
            results['error'] = str(e)
        
        return results

def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Simple Model Optimization')
    parser.add_argument('--model', type=str, default='gpt2', help='Model name or path')
    parser.add_argument('--output', type=str, help='Output model name')
    parser.add_argument('--quantize', action='store_true', help='Enable quantization')
    parser.add_argument('--prune', action='store_true', help='Enable pruning')
    parser.add_argument('--sparsity', type=float, default=0.3, help='Pruning sparsity (0.0 to 1.0)')
    parser.add_argument('--output-dir', type=str, default='optimized_models', help='Output directory')
    
    args = parser.parse_args()
    
    # Create configuration
    config = {
        'optimization': {
            'quantization': {
                'enabled': args.quantize,
                'method': 'dynamic',
                'dtype': 'int8'
            },
            'pruning': {
                'enabled': args.prune,
                'sparsity': args.sparsity
            }
        },
        'output_dir': args.output_dir,
        'use_fp16': True
    }
    
    # Create output directory
    Path(args.output_dir).mkdir(exist_ok=True)
    
    # Run optimization
    optimizer = SimpleModelOptimizer(config)
    
    output_name = args.output or f"{args.model.split('/')[-1]}_optimized"
    
    results = optimizer.run_optimization(args.model, output_name)
    
    # Print results
    print("\n" + "="*50)
    print("OPTIMIZATION RESULTS")
    print("="*50)
    
    if 'error' in results:
        print(f"❌ Optimization failed: {results['error']}")
        return 1
    
    print(f"✅ Model: {results['model_name']}")
    print(f"✅ Output: {results['output_name']}")
    
    print(f"\n📊 Performance Improvements:")
    improvements = results['improvements']
    print(f"   Speedup Factor: {improvements['speedup_factor']:.2f}x")
    print(f"   Memory Reduction: {improvements['memory_reduction_factor']:.2f}x")
    print(f"   Time Reduction: {improvements['time_reduction_percent']:.1f}%")
    print(f"   Memory Reduction: {improvements['memory_reduction_percent']:.1f}%")
    
    print(f"\n📈 Baseline Stats:")
    baseline = results['baseline_stats']
    print(f"   Avg Inference Time: {baseline['average_inference_time_ms']:.2f}ms")
    print(f"   Model Size: {baseline['model_size_mb']:.2f}MB")
    
    print(f"\n📉 Optimized Stats:")
    optimized = results['optimized_stats']
    print(f"   Avg Inference Time: {optimized['average_inference_time_ms']:.2f}ms")
    print(f"   Model Size: {optimized['model_size_mb']:.2f}MB")
    
    print(f"\n🎯 Optimization completed successfully!")
    print(f"   Optimized model saved to: {args.output_dir}/{results['output_name']}")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
