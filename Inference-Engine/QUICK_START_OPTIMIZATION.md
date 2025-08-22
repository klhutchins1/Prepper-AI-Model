# Quick Start: Model Optimization

This guide shows you how to quickly optimize models using the available packages.

## 🚀 Quick Start

### 1. Install Dependencies

First, install the required packages:

```bash
cd Inference-Engine
pip install -r requirements.txt
```

### 2. Test with a Small Model

Start with GPT-2 to test the optimization:

```bash
# Basic optimization with quantization
python simple_optimize.py --model gpt2 --quantize

# Optimization with both quantization and pruning
python simple_optimize.py --model gpt2 --quantize --prune --sparsity 0.3
```

### 3. Optimize Your Target Model

Once you've tested with GPT-2, optimize your target model:

```bash
# Optimize DialoGPT-medium
python simple_optimize.py --model microsoft/DialoGPT-medium --quantize --prune

# Optimize with custom settings
python simple_optimize.py \
    --model microsoft/DialoGPT-medium \
    --output dialoGPT_optimized \
    --quantize \
    --prune \
    --sparsity 0.2 \
    --output-dir ./my_optimized_models
```

## 📊 Command Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `--model` | Model name or path | `gpt2` |
| `--output` | Output model name | `{model_name}_optimized` |
| `--quantize` | Enable quantization | `False` |
| `--prune` | Enable pruning | `False` |
| `--sparsity` | Pruning sparsity (0.0-1.0) | `0.3` |
| `--output-dir` | Output directory | `optimized_models` |

## 🎯 Expected Results

With the simplified optimization, you should see:

- **Quantization**: ~2x memory reduction, ~1.5x speedup
- **Pruning**: ~1.3x memory reduction, ~1.2x speedup
- **Combined**: ~2.5x memory reduction, ~2x speedup

## 📁 Output Structure

After optimization, you'll find:

```
optimized_models/
└── gpt2_optimized/
    ├── config.json
    ├── pytorch_model.bin
    ├── tokenizer.json
    ├── tokenizer_config.json
    └── optimization_config.json
```

## 🔧 Advanced Usage

### Custom Configuration

Create a custom configuration file:

```json
{
  "optimization": {
    "quantization": {
      "enabled": true,
      "method": "dynamic",
      "dtype": "int8"
    },
    "pruning": {
      "enabled": true,
      "sparsity": 0.3
    }
  },
  "output_dir": "optimized_models",
  "use_fp16": true
}
```

### Python API

Use the optimizer programmatically:

```python
from simple_optimize import SimpleModelOptimizer

config = {
    'optimization': {
        'quantization': {'enabled': True},
        'pruning': {'enabled': True, 'sparsity': 0.3}
    },
    'output_dir': 'optimized_models'
}

optimizer = SimpleModelOptimizer(config)
results = optimizer.run_optimization('gpt2', 'gpt2_optimized')

print(f"Speedup: {results['improvements']['speedup_factor']:.2f}x")
print(f"Memory reduction: {results['improvements']['memory_reduction_factor']:.2f}x")
```

## 🛠️ Troubleshooting

### Common Issues

1. **Out of Memory**: Use a smaller model or reduce batch size
2. **Slow Performance**: Enable GPU acceleration if available
3. **Import Errors**: Make sure all dependencies are installed

### Debug Mode

Enable debug logging:

```bash
python simple_optimize.py --model gpt2 --quantize --prune 2>&1 | tee optimization.log
```

## 📈 Performance Tips

1. **Start Small**: Test with GPT-2 before optimizing larger models
2. **Monitor Memory**: Watch memory usage during optimization
3. **Validate Results**: Test optimized models on your specific use case
4. **Iterate**: Try different sparsity levels and optimization combinations

## 🎯 Next Steps

1. **Test the optimization** with GPT-2
2. **Optimize your target model** (DialoGPT-medium, etc.)
3. **Validate performance** on your specific hardware
4. **Deploy optimized models** to your target devices

## 📞 Support

If you encounter issues:

1. Check the logs for error messages
2. Verify all dependencies are installed
3. Test with a smaller model first
4. Check available memory and disk space





