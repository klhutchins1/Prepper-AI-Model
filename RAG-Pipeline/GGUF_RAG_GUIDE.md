# GGUF + RAG Integration Guide

This guide shows you how to use your local GGUF model (`gpt-oss-20b-MXFP4.gguf`) with the RAG system for emergency preparedness queries.

## 🎯 Overview

The integration allows you to:
- Use your local GGUF model for text generation
- Combine it with RAG for context-aware responses
- Query your emergency preparedness documents
- Get AI-generated answers based on your knowledge base

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd RAG-Pipeline
pip install -r requirements.txt
```

### 2. Run Setup Script

```bash
python setup_gguf_rag.py
```

This will:
- ✅ Check all dependencies
- ✅ Verify your GGUF model file
- ✅ Test the RAG index
- ✅ Test the full integration

### 3. Start Interactive Query

```bash
python query_with_gguf.py
```

## 📁 File Structure

```
RAG-Pipeline/
├── src/
│   ├── gguf_integration.py      # GGUF model integration
│   └── rag_pipeline.py          # Existing RAG pipeline
├── config/
│   ├── gguf_config.json         # GGUF model configuration
│   └── rag_config.json          # RAG system configuration
├── query_with_gguf.py           # Interactive query interface
├── setup_gguf_rag.py            # Setup and testing script
└── GGUF_RAG_GUIDE.md            # This guide
```

## ⚙️ Configuration

### GGUF Model Configuration (`config/gguf_config.json`)

```json
{
  "model_path": "E:/Projects/AI/llm-models/lmstudio-community/gpt-oss-20b-MXFP4.gguf",
  "context_length": 8192,
  "max_tokens": 1024,
  "temperature": 0.7,
  "top_p": 0.9,
  "n_gpu_layers": 0,
  "n_ctx": 8192,
  "n_batch": 512
}
```

### Key Settings:

- **`model_path`**: Path to your GGUF model file
- **`context_length`**: Maximum context length for the model
- **`max_tokens`**: Maximum tokens to generate
- **`temperature`**: Controls randomness (0.0 = deterministic, 1.0 = very random)
- **`n_gpu_layers`**: Number of layers to offload to GPU (0 = CPU only)
- **`n_ctx`**: Context window size
- **`n_batch`**: Batch size for processing

## 🔧 Usage Examples

### Interactive Query Interface

```bash
python query_with_gguf.py
```

Example session:
```
🎯 RAG + GGUF Query Interface
Type 'quit' or 'exit' to stop
Type 'info' to see system information
Type 'config' to see current settings
============================================================

❓ Enter your question: How do I purify water in an emergency?

🔍 Searching and generating response...

===============================================================
QUESTION: How do I purify water in an emergency?
===============================================================

🤖 GENERATED RESPONSE:
----------------------------------------
Based on the emergency preparedness information, here are several methods to purify water in an emergency:

1. Boiling: Bring water to a rolling boil for at least 1 minute (3 minutes at high altitudes)
2. Chemical treatment: Use chlorine bleach (1/8 teaspoon per gallon)
3. Filtration: Use a portable water filter with 0.1 micron pores
4. UV treatment: Use a UV light purifier

The most reliable method is boiling, as it kills all pathogens...
----------------------------------------

📚 RETRIEVED DOCUMENTS (3):
----------------------------------------

1. Document: water_purification_guide.txt
   Score: 0.892
   Text: Emergency water purification methods include boiling, chemical treatment, and filtration...

2. Document: survival_manual.txt
   Score: 0.756
   Text: In emergency situations, clean water is essential for survival...
```

### Python API Usage

```python
from pathlib import Path
import json
from src.rag_pipeline import RAGPipeline
from src.gguf_integration import RAGWithGGUF

# Load configurations
with open('config/gguf_config.json', 'r') as f:
    gguf_config = json.load(f)

# Initialize RAG pipeline
rag_pipeline = RAGPipeline()
rag_pipeline.load_vector_store()

# Initialize RAG with GGUF
rag_with_gguf = RAGWithGGUF(rag_pipeline, gguf_config)
rag_with_gguf.load_model()

# Query with generation
results = rag_with_gguf.query_with_generation(
    question="What should I include in an emergency kit?",
    top_k=3,
    max_tokens=500,
    temperature=0.7
)

print(f"Response: {results['response']}")
print(f"Retrieved {results['total_retrieved']} documents")
```

## 🎛️ Performance Optimization

### CPU Optimization

For CPU-only usage:
```json
{
  "n_gpu_layers": 0,
  "n_ctx": 4096,
  "n_batch": 256,
  "threads": 4
}
```

### GPU Acceleration

For GPU acceleration:
```json
{
  "n_gpu_layers": 35,
  "n_ctx": 8192,
  "n_batch": 512,
  "use_gpu": true
}
```

### Memory Optimization

For limited memory:
```json
{
  "n_ctx": 2048,
  "n_batch": 128,
  "max_tokens": 256,
  "memory_optimization": true
}
```

## 🔍 Troubleshooting

### Common Issues

#### 1. Model Loading Errors

**Problem**: `Failed to load GGUF model`

**Solutions**:
- Check if the model file path is correct
- Verify the model file exists and is not corrupted
- Ensure you have enough RAM (20B model needs ~40GB RAM)
- Try reducing `n_ctx` or `n_batch` for memory constraints

#### 2. Slow Performance

**Problem**: Responses take too long

**Solutions**:
- Reduce `max_tokens` for shorter responses
- Lower `n_ctx` for smaller context window
- Use GPU acceleration if available
- Reduce `top_k` for fewer retrieved documents

#### 3. Out of Memory

**Problem**: `CUDA out of memory` or system crashes

**Solutions**:
- Reduce `n_gpu_layers` or set to 0 for CPU-only
- Lower `n_ctx` and `n_batch`
- Close other applications
- Use a smaller model variant

#### 4. Poor Response Quality

**Problem**: Responses are not relevant or accurate

**Solutions**:
- Adjust `temperature` (lower = more focused)
- Increase `top_k` for more context
- Check RAG index quality
- Verify document processing

### Debug Mode

Enable detailed logging:
```python
import logging
logging.getLogger().setLevel(logging.DEBUG)
```

## 📊 Performance Benchmarks

### Expected Performance (20B Model)

| Hardware | Context Length | Response Time | Memory Usage |
|----------|----------------|---------------|--------------|
| CPU (4 cores) | 4096 | 30-60s | 40GB RAM |
| CPU (8 cores) | 4096 | 20-40s | 40GB RAM |
| GPU (8GB VRAM) | 8192 | 10-20s | 8GB VRAM + 20GB RAM |
| GPU (24GB VRAM) | 8192 | 5-15s | 24GB VRAM + 10GB RAM |

### Optimization Tips

1. **Start with CPU**: Test with `n_gpu_layers: 0` first
2. **Gradual GPU**: Increase `n_gpu_layers` gradually
3. **Monitor memory**: Watch RAM/VRAM usage
4. **Adjust batch size**: Smaller batches use less memory
5. **Context length**: Balance between quality and speed

## 🎯 Use Cases

### Emergency Preparedness Queries

- **Medical procedures**: "How do I treat a burn?"
- **Survival skills**: "How do I start a fire without matches?"
- **Equipment usage**: "How do I use a water filter?"
- **Emergency planning**: "What should I pack in a bug-out bag?"

### Example Queries

```bash
# Medical emergency
"How do I perform CPR?"

# Survival situation  
"How do I build a shelter in the wilderness?"

# Equipment question
"How do I use a compass for navigation?"

# Emergency planning
"What food should I store for emergencies?"
```

## 🔄 Advanced Configuration

### Custom Prompt Templates

Modify the prompt template in `gguf_config.json`:

```json
{
  "prompt_template": {
    "rag_format": "You are an emergency preparedness expert. Based on the following information, answer the question accurately and safely:\n\nContext:\n{context}\n\nQuestion: {question}\n\nExpert Answer:"
  }
}
```

### Multiple Model Support

You can easily switch between different GGUF models by updating the config:

```json
{
  "model_path": "path/to/different-model.gguf",
  "context_length": 4096,
  "max_tokens": 512
}
```

## 📈 Monitoring and Logging

### System Information

Use the `info` command in the interactive interface to see:
- RAG system statistics
- Model information
- Memory usage
- Performance metrics

### Log Files

Check logs in `logs/` directory:
- `rag_pipeline.log`: RAG system logs
- Application logs for debugging

## 🎉 Success!

You now have a fully functional RAG + GGUF system that can:

- ✅ Load your local GGUF model
- ✅ Query your emergency preparedness documents
- ✅ Generate context-aware responses
- ✅ Work offline without internet
- ✅ Scale to your hardware capabilities

**Your emergency preparedness AI assistant is ready!** 🚀





