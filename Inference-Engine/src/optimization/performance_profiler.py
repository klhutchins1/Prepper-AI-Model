"""
Performance Profiler for Inference Engine.

This module provides performance monitoring and profiling capabilities.
"""

import logging
import time
import psutil
import torch
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
from contextlib import contextmanager
import gc

logger = logging.getLogger(__name__)

@dataclass
class PerformanceMetrics:
    """Performance metrics for a model."""
    inference_time_ms: float
    memory_usage_mb: float
    throughput_samples_per_sec: float
    gpu_memory_mb: Optional[float] = None
    cpu_usage_percent: float = 0.0

class PerformanceProfiler:
    """Manages performance profiling and monitoring."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize the performance profiler."""
        self.config = config
        self.metrics_history: List[PerformanceMetrics] = []
        self.is_profiling = False
        logger.info("PerformanceProfiler initialized")
    
    @contextmanager
    def profile_inference(self, model_name: str = "unknown"):
        """Context manager for profiling inference."""
        if self.is_profiling:
            yield
            return
        
        self.is_profiling = True
        start_time = time.time()
        start_memory = psutil.virtual_memory().used / (1024 * 1024)  # MB
        
        # Get GPU memory if available
        gpu_memory_start = None
        if torch.cuda.is_available():
            gpu_memory_start = torch.cuda.memory_allocated() / (1024 * 1024)  # MB
        
        try:
            yield
        finally:
            end_time = time.time()
            end_memory = psutil.virtual_memory().used / (1024 * 1024)  # MB
            
            inference_time_ms = (end_time - start_time) * 1000
            memory_usage_mb = end_memory - start_memory
            
            gpu_memory_usage = None
            if torch.cuda.is_available():
                gpu_memory_end = torch.cuda.memory_allocated() / (1024 * 1024)
                gpu_memory_usage = gpu_memory_end - gpu_memory_start
            
            cpu_usage = psutil.cpu_percent(interval=0.1)
            
            metrics = PerformanceMetrics(
                inference_time_ms=inference_time_ms,
                memory_usage_mb=memory_usage_mb,
                throughput_samples_per_sec=1000.0 / inference_time_ms if inference_time_ms > 0 else 0,
                gpu_memory_mb=gpu_memory_usage,
                cpu_usage_percent=cpu_usage
            )
            
            self.metrics_history.append(metrics)
            self.is_profiling = False
            
            logger.info(f"Profiled {model_name}: {inference_time_ms:.2f}ms, {memory_usage_mb:.2f}MB")
    
    def profile_model(self, model, test_input, num_runs: int = 10) -> Dict[str, Any]:
        """Profile a model's performance with multiple runs."""
        logger.info(f"Starting performance profiling with {num_runs} runs")
        
        model.eval()
        times = []
        memory_usage = []
        
        # Warmup run
        with torch.no_grad():
            _ = model(**test_input)
        
        # Profile runs
        for i in range(num_runs):
            with self.profile_inference(f"run_{i}"):
                with torch.no_grad():
                    _ = model(**test_input)
            
            if self.metrics_history:
                latest = self.metrics_history[-1]
                times.append(latest.inference_time_ms)
                memory_usage.append(latest.memory_usage_mb)
        
        # Calculate statistics
        avg_time = sum(times) / len(times)
        avg_memory = sum(memory_usage) / len(memory_usage)
        min_time = min(times)
        max_time = max(times)
        
        stats = {
            'average_inference_time_ms': avg_time,
            'min_inference_time_ms': min_time,
            'max_inference_time_ms': max_time,
            'average_memory_usage_mb': avg_memory,
            'throughput_samples_per_sec': 1000.0 / avg_time if avg_time > 0 else 0,
            'num_runs': num_runs,
            'model_parameters': sum(p.numel() for p in model.parameters()),
            'model_size_mb': sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 * 1024)
        }
        
        logger.info(f"Performance profiling completed: {avg_time:.2f}ms avg, {avg_memory:.2f}MB avg")
        return stats
    
    def get_memory_usage(self) -> Dict[str, float]:
        """Get current memory usage statistics."""
        memory = psutil.virtual_memory()
        
        stats = {
            'total_memory_gb': memory.total / (1024 ** 3),
            'available_memory_gb': memory.available / (1024 ** 3),
            'used_memory_gb': memory.used / (1024 ** 3),
            'memory_percent': memory.percent
        }
        
        if torch.cuda.is_available():
            stats['gpu_memory_allocated_gb'] = torch.cuda.memory_allocated() / (1024 ** 3)
            stats['gpu_memory_reserved_gb'] = torch.cuda.memory_reserved() / (1024 ** 3)
        
        return stats
    
    def clear_history(self):
        """Clear the metrics history."""
        self.metrics_history.clear()
        logger.info("Performance metrics history cleared")
    
    def get_summary_stats(self) -> Dict[str, Any]:
        """Get summary statistics from all profiled runs."""
        if not self.metrics_history:
            return {'status': 'no_data'}
        
        times = [m.inference_time_ms for m in self.metrics_history]
        memory = [m.memory_usage_mb for m in self.metrics_history]
        
        return {
            'total_runs': len(self.metrics_history),
            'average_inference_time_ms': sum(times) / len(times),
            'min_inference_time_ms': min(times),
            'max_inference_time_ms': max(times),
            'average_memory_usage_mb': sum(memory) / len(memory),
            'min_memory_usage_mb': min(memory),
            'max_memory_usage_mb': max(memory)
        }




