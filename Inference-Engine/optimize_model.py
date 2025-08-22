#!/usr/bin/env python3
"""
Model Optimization Pipeline for Prepper-AI-Model

This script provides a comprehensive model optimization pipeline that:
1. Profiles model performance
2. Applies quantization techniques
3. Applies pruning techniques
4. Measures optimization results
5. Saves optimized models

Usage:
    python optimize_model.py --model microsoft/DialoGPT-medium --output optimized_model
    python optimize_model.py --config custom_config.json
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Any, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.optimization import PerformanceProfiler, QuantizationManager, PruningManager
from src.models.model_optimizer import ModelOptimizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/optimization.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class ModelOptimizationPipeline:
    """Comprehensive model optimization pipeline."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize the optimization pipeline."""
        self.config = config
        self.performance_profiler = PerformanceProfiler(config)
        self.quantization_manager = QuantizationManager(config)
        self.pruning_manager = PruningManager(config)
        self.model_optimizer = ModelOptimizer(config)
        
        # Create output directory
        self.output_dir = Path(config.get('output_dir', 'optimized_models'))
        self.output_dir.mkdir(exist_ok=True)
        
        logger.info("Model optimization pipeline initialized")
    
    def load_model(self, model_name: str) -> tuple:
        """Load the model and tokenizer."""
        try:
            logger.info(f"Loading model: {model_name}")
            
            # Load tokenizer
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            
            # Load model
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if self.config.get('use_fp16', True) else torch.float32,
                low_cpu_mem_usage=True
            )
            
            logger.info(f"Model loaded successfully: {model_name}")
            return model, tokenizer
            
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {e}")
            raise
    
    def profile_baseline(self, model: AutoModelForCausalLM, tokenizer: AutoTokenizer) -> Dict[str, Any]:
        """Profile the baseline model performance."""
        logger.info("Profiling baseline model performance")
        
        # Create test input
        test_text = "This is a test input for performance profiling."
        test_input = tokenizer(
            test_text,
            return_tensors="pt",
            max_length=512,
            truncation=True,
            padding=True
        )
        
        # Profile the model
        baseline_stats = self.performance_profiler.profile_model(
            model, 
            test_input, 
            num_runs=10
        )
        
        # Get memory usage
        memory_stats = self.performance_profiler.get_memory_usage()
        baseline_stats.update(memory_stats)
        
        logger.info(f"Baseline profiling completed: {baseline_stats['average_inference_time_ms']:.2f}ms avg")
        return baseline_stats
    
    def optimize_model(self, model: AutoModelForCausalLM, tokenizer: AutoTokenizer) -> AutoModelForCausalLM:
        """Apply comprehensive optimization to the model."""
        logger.info("Starting comprehensive model optimization")
        
        # Step 1: Quantization
        if self.config.get('optimization', {}).get('quantization', {}).get('enabled', True):
            logger.info("Applying quantization")
            model = self.quantization_manager.quantize_model(model, tokenizer)
        
        # Step 2: Pruning
        if self.config.get('optimization', {}).get('pruning', {}).get('enabled', True):
            logger.info("Applying pruning")
            model = self.pruning_manager.prune_model(model)
        
        # Step 3: General inference optimizations
        logger.info("Applying general inference optimizations")
        model = self.model_optimizer.optimize_for_inference(model)
        
        logger.info("Model optimization completed")
        return model
    
    def profile_optimized(self, model: AutoModelForCausalLM, tokenizer: AutoTokenizer) -> Dict[str, Any]:
        """Profile the optimized model performance."""
        logger.info("Profiling optimized model performance")
        
        # Create test input
        test_text = "This is a test input for performance profiling."
        test_input = tokenizer(
            test_text,
            return_tensors="pt",
            max_length=512,
            truncation=True,
            padding=True
        )
        
        # Profile the model
        optimized_stats = self.performance_profiler.profile_model(
            model, 
            test_input, 
            num_runs=10
        )
        
        # Get memory usage
        memory_stats = self.performance_profiler.get_memory_usage()
        optimized_stats.update(memory_stats)
        
        logger.info(f"Optimized profiling completed: {optimized_stats['average_inference_time_ms']:.2f}ms avg")
        return optimized_stats
    
    def get_optimization_stats(self, model: AutoModelForCausalLM) -> Dict[str, Any]:
        """Get comprehensive optimization statistics."""
        stats = {}
        
        # Get quantization stats
        quant_stats = self.quantization_manager.get_quantization_stats(model)
        stats['quantization'] = quant_stats
        
        # Get pruning stats
        prune_stats = self.pruning_manager.get_pruning_stats(model)
        stats['pruning'] = prune_stats
        
        # Get general optimization stats
        opt_stats = self.model_optimizer.get_optimization_stats(model)
        stats['general'] = opt_stats
        
        return stats
    
    def save_optimized_model(self, model: AutoModelForCausalLM, tokenizer: AutoTokenizer, model_name: str):
        """Save the optimized model and tokenizer."""
        try:
            output_path = self.output_dir / model_name
            output_path.mkdir(exist_ok=True)
            
            logger.info(f"Saving optimized model to {output_path}")
            
            # Save model
            model.save_pretrained(output_path)
            
            # Save tokenizer
            tokenizer.save_pretrained(output_path)
            
            # Save optimization config
            config_path = output_path / "optimization_config.json"
            with open(config_path, 'w') as f:
                json.dump(self.config, f, indent=2)
            
            logger.info(f"Optimized model saved to {output_path}")
            
        except Exception as e:
            logger.error(f"Failed to save optimized model: {e}")
            raise
    
    def run_optimization_pipeline(self, model_name: str, output_name: str) -> Dict[str, Any]:
        """Run the complete optimization pipeline."""
        logger.info(f"Starting optimization pipeline for {model_name}")
        
        results = {
            'model_name': model_name,
            'output_name': output_name,
            'baseline_stats': {},
            'optimized_stats': {},
            'optimization_stats': {},
            'improvements': {}
        }
        
        try:
            # Step 1: Load model
            model, tokenizer = self.load_model(model_name)
            
            # Step 2: Profile baseline
            results['baseline_stats'] = self.profile_baseline(model, tokenizer)
            
            # Step 3: Optimize model
            optimized_model = self.optimize_model(model, tokenizer)
            
            # Step 4: Profile optimized model
            results['optimized_stats'] = self.profile_optimized(optimized_model, tokenizer)
            
            # Step 5: Get optimization statistics
            results['optimization_stats'] = self.get_optimization_stats(optimized_model)
            
            # Step 6: Calculate improvements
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
            
            # Step 7: Save optimized model
            self.save_optimized_model(optimized_model, tokenizer, output_name)
            
            logger.info("Optimization pipeline completed successfully")
            
        except Exception as e:
            logger.error(f"Optimization pipeline failed: {e}")
            results['error'] = str(e)
        
        return results

def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load configuration from file or use defaults."""
    if config_path and os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
    else:
        # Default configuration
        config = {
            'model_selection': {
                'base_model': 'microsoft/DialoGPT-medium',
                'max_model_size_gb': 2.0,
                'preferred_quantization': 'int8'
            },
            'optimization': {
                'quantization': {
                    'enabled': True,
                    'method': 'dynamic',
                    'dtype': 'int8',
                    'calibration_samples': 1000
                },
                'pruning': {
                    'enabled': True,
                    'method': 'structured',
                    'sparsity': 0.3,
                    'target_layers': ['attention', 'ffn']
                }
            },
            'output_dir': 'optimized_models',
            'use_fp16': True
        }
    
    return config

def main():
    """Main function for the optimization pipeline."""
    parser = argparse.ArgumentParser(description='Model Optimization Pipeline')
    parser.add_argument('--model', type=str, help='Model name or path')
    parser.add_argument('--output', type=str, help='Output model name')
    parser.add_argument('--config', type=str, help='Configuration file path')
    parser.add_argument('--output-dir', type=str, help='Output directory')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.model:
        config['model_selection']['base_model'] = args.model
    if args.output:
        config['output_name'] = args.output
    if args.output_dir:
        config['output_dir'] = args.output_dir
    
    # Create logs directory
    Path('logs').mkdir(exist_ok=True)
    
    # Run optimization pipeline
    pipeline = ModelOptimizationPipeline(config)
    
    model_name = config['model_selection']['base_model']
    output_name = config.get('output_name', f"{model_name.split('/')[-1]}_optimized")
    
    results = pipeline.run_optimization_pipeline(model_name, output_name)
    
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
    print(f"   Optimized model saved to: {config['output_dir']}/{results['output_name']}")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())





