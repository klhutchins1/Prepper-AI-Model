# Model Optimization Guide

This guide covers the comprehensive model optimization capabilities in the Prepper-AI-Model Inference Engine.

## 🎯 Overview

The model optimization system provides multiple techniques to reduce model size, improve inference speed, and optimize memory usage for deployment on low-resource devices.

## 🏗️ Architecture

The optimization system consists of several key components:

- **Performance Profiler**: Measures and tracks model performance metrics
- **Quantization Manager**: Applies various quantization techniques
- **Pruning Manager**: Implements pruning strategies to reduce model size
- **Model Optimizer**: General inference optimizations
- **Optimization Pipeline**: Orchestrates all optimization techniques

## 🚀 Quick Start

### Basic Optimization

```bash
# Optimize a model with default settings
python optimize_model.py --model microsoft/DialoGPT-medium --output optimized_model

# Use a custom configuration
python optimize_model.py --config custom_config.json
```

### Advanced Usage

```bash
# Optimize with specific settings
python optimize_model.py \
    --model microsoft/DialoGPT-medium \
    --output dialoGPT_optimized \
    --output-dir ./my_optimized_models
```

## 📊 Optimization Techniques

### 1. Quantization

Quantization reduces model precision to decrease memory usage and improve speed.

#### Supported Methods:

- **Dynamic Quantization**: Real-time quantization during inference
- **Static Quantization**: Pre-calibrated quantization with calibration data
- **GPTQ**: Advanced quantization with gradient-based optimization
- **AWQ**: Activation-aware quantization

#### Configuration:

```json
{
  "optimization": {
    "quantization": {
      "enabled": true,
      "method": "dynamic",
      "dtype": "int8",
      "calibration_samples": 1000,
      "calibration_method": "minmax"
    }
  }
}
```

#### Usage Examples:

```python
from src.optimization import QuantizationManager

# Initialize quantization manager
quantization_manager = QuantizationManager(config)

# Apply quantization
quantized_model = quantization_manager.quantize_model(model, tokenizer)

# Get quantization statistics
stats = quantization_manager.get_quantization_stats(quantized_model)
```

### 2. Pruning

Pruning removes unnecessary weights from the model to reduce size.

#### Supported Methods:

- **Structured Pruning**: Removes entire rows/columns of weights
- **Unstructured Pruning**: Removes individual weights
- **Magnitude Pruning**: Removes weights with smallest magnitudes
- **Iterative Pruning**: Progressive pruning with fine-tuning

#### Configuration:

```json
{
  "optimization": {
    "pruning": {
      "enabled": true,
      "method": "structured",
      "sparsity": 0.3,
      "target_layers": ["attention", "ffn"],
      "fine_tune_after_stage": false
    }
  }
}
```

#### Usage Examples:

```python
from src.optimization import PruningManager

# Initialize pruning manager
pruning_manager = PruningManager(config)

# Apply pruning
pruned_model = pruning_manager.prune_model(model)

# Analyze layer sensitivity
sensitivity = pruning_manager.analyze_layer_sensitivity(model, test_input)

# Get pruning statistics
stats = pruning_manager.get_pruning_stats(pruned_model)
```

### 3. Performance Profiling

The performance profiler measures and tracks model performance metrics.

#### Metrics Tracked:

- Inference time (average, min, max)
- Memory usage (CPU and GPU)
- Throughput (samples per second)
- Model size and parameter count

#### Usage Examples:

```python
from src.optimization import PerformanceProfiler

# Initialize profiler
profiler = PerformanceProfiler(config)

# Profile model performance
stats = profiler.profile_model(model, test_input, num_runs=10)

# Get memory usage
memory_stats = profiler.get_memory_usage()

# Get summary statistics
summary = profiler.get_summary_stats()
```

### 4. General Inference Optimizations

The model optimizer applies general optimizations for inference.

#### Optimizations Applied:

- Model evaluation mode
- Torch optimizations (cudnn benchmark)
- Layer fusion
- Half-precision conversion
- Memory-efficient attention

#### Usage Examples:

```python
from src.models.model_optimizer import ModelOptimizer

# Initialize optimizer
optimizer = ModelOptimizer(config)

# Apply optimizations
optimized_model = optimizer.optimize_for_inference(model)

# Get optimization statistics
stats = optimizer.get_optimization_stats(optimized_model)
```

## ⚙️ Configuration

### Complete Configuration Example

```json
{
  "model_selection": {
    "base_model": "microsoft/DialoGPT-medium",
    "max_model_size_gb": 2.0,
    "preferred_quantization": "int8"
  },
  "optimization": {
    "quantization": {
      "enabled": true,
      "method": "dynamic",
      "dtype": "int8",
      "calibration_samples": 1000,
      "calibration_method": "minmax"
    },
    "pruning": {
      "enabled": true,
      "method": "structured",
      "sparsity": 0.3,
      "target_layers": ["attention", "ffn"],
      "fine_tune_after_stage": false
    },
    "distillation": {
      "enabled": false,
      "teacher_model": "microsoft/DialoGPT-large",
      "temperature": 2.0,
      "alpha": 0.7
    }
  },
  "output_dir": "optimized_models",
  "use_fp16": true
}
```

### Configuration Options

#### Quantization Options:

- `method`: "dynamic", "static", "gptq", "awq"
- `dtype`: "int8", "int4"
- `calibration_samples`: Number of samples for calibration
- `calibration_method`: "minmax", "histogram"

#### Pruning Options:

- `method`: "structured", "unstructured", "magnitude", "iterative"
- `sparsity`: Fraction of weights to remove (0.0 to 1.0)
- `target_layers`: List of layer types to prune
- `fine_tune_after_stage`: Whether to fine-tune after each pruning stage

## 📈 Performance Benchmarks

### Expected Improvements

| Technique | Speedup | Memory Reduction | Accuracy Impact |
|-----------|---------|------------------|-----------------|
| Dynamic Quantization (INT8) | 1.5-2x | 2x | <1% |
| Static Quantization (INT8) | 2-3x | 2x | <2% |
| GPTQ (INT4) | 2-4x | 4x | <3% |
| Structured Pruning (30%) | 1.2-1.5x | 1.3x | <2% |
| Combined Optimization | 3-6x | 4-8x | <5% |

### Target Performance

For emergency preparedness scenarios:

- **Mobile Devices**: <2GB model size, <5s response time
- **Desktop**: <5GB model size, <2s response time
- **Raspberry Pi**: <1GB model size, <10s response time

## 🔧 Advanced Usage

### Custom Optimization Pipeline

```python
from src.optimization import ModelOptimizationPipeline

# Load configuration
with open('config.json', 'r') as f:
    config = json.load(f)

# Initialize pipeline
pipeline = ModelOptimizationPipeline(config)

# Run optimization
results = pipeline.run_optimization_pipeline(
    model_name="microsoft/DialoGPT-medium",
    output_name="my_optimized_model"
)

# Access results
print(f"Speedup: {results['improvements']['speedup_factor']:.2f}x")
print(f"Memory reduction: {results['improvements']['memory_reduction_factor']:.2f}x")
```

### Layer-Specific Optimization

```python
# Analyze layer sensitivity
sensitivity = pruning_manager.analyze_layer_sensitivity(model, test_input)

# Sort layers by sensitivity
sorted_layers = sorted(sensitivity.items(), key=lambda x: x[1], reverse=True)

# Apply targeted pruning to least sensitive layers
for layer_name, sensitivity_score in sorted_layers[:5]:
    print(f"Layer {layer_name}: {sensitivity_score:.6f}")
```

### Custom Calibration Data

```python
# Prepare custom calibration data
calibration_texts = [
    "Emergency preparedness requires careful planning.",
    "Survival skills are essential in crisis situations.",
    "Medical knowledge can save lives in emergencies."
]

calibration_data = []
for text in calibration_texts:
    inputs = tokenizer(text, return_tensors="pt", max_length=512)
    calibration_data.append(inputs)

# Use custom calibration data for static quantization
quantized_model = quantization_manager._static_quantization(
    model, tokenizer, calibration_data
)
```

## 🛠️ Troubleshooting

### Common Issues

#### 1. Memory Errors

**Problem**: Out of memory during optimization

**Solutions**:
- Reduce batch size or model size
- Use gradient checkpointing
- Enable memory-efficient attention
- Use CPU-only optimization

#### 2. Accuracy Degradation

**Problem**: Model accuracy drops significantly after optimization

**Solutions**:
- Reduce pruning sparsity
- Use more conservative quantization
- Apply distillation
- Fine-tune after optimization

#### 3. Slow Optimization

**Problem**: Optimization process takes too long

**Solutions**:
- Reduce calibration samples
- Use faster quantization methods
- Enable GPU acceleration
- Use smaller test datasets

### Debug Mode

Enable debug logging for detailed information:

```python
import logging
logging.getLogger('src.optimization').setLevel(logging.DEBUG)
```

## 📚 Best Practices

### 1. Optimization Order

1. **Profile baseline performance**
2. **Apply quantization** (least impact on accuracy)
3. **Apply pruning** (moderate impact)
4. **Apply distillation** (if needed, highest impact)
5. **Fine-tune** (if accuracy drops significantly)

### 2. Validation

- Always validate optimized models on test data
- Monitor accuracy metrics during optimization
- Test on target deployment hardware
- Benchmark against baseline performance

### 3. Deployment Considerations

- Test on actual target devices
- Consider hardware-specific optimizations
- Monitor real-world performance
- Plan for model updates and re-optimization

## 🔄 Model Updates

### Re-optimization Workflow

1. **Update base model**
2. **Re-run optimization pipeline**
3. **Compare performance metrics**
4. **Validate accuracy**
5. **Deploy updated model**

### Automated Optimization

```python
# Set up automated optimization pipeline
def auto_optimize_model(model_name: str, target_size_gb: float):
    config = create_optimization_config(target_size_gb)
    pipeline = ModelOptimizationPipeline(config)
    
    # Try different optimization levels
    for sparsity in [0.1, 0.2, 0.3, 0.4]:
        config['optimization']['pruning']['sparsity'] = sparsity
        results = pipeline.run_optimization_pipeline(model_name, f"{model_name}_opt_{sparsity}")
        
        if results['optimized_stats']['model_size_mb'] <= target_size_gb * 1024:
            return results
    
    return None
```

## 📞 Support

For questions and support:

1. Check the logs in `logs/optimization.log`
2. Review the configuration settings
3. Test with smaller models first
4. Open an issue with detailed error information

## 🎯 Next Steps

1. **Install dependencies**: `pip install -r requirements.txt`
2. **Test with a small model**: Start with GPT-2 or similar
3. **Profile your target hardware**: Understand baseline performance
4. **Optimize incrementally**: Apply techniques one at a time
5. **Validate thoroughly**: Test on real data and hardware
6. **Deploy and monitor**: Track performance in production





