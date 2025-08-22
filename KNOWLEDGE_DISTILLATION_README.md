# Prepper AI Model - Main Entry Points

## Overview

This project provides two main ways to access survival and prepper knowledge:

1. **RAG System** - Full document querying with your processed books
2. **Knowledge Distillation** - Simplified knowledge access without full RAG

## Main Entry Points

### 1. RAG System (Primary) - `advanced_rag_cli.py`

**This is your main interface for querying your documents!**

```bash
# Interactive mode (recommended)
python advanced_rag_cli.py

# Command line mode
python advanced_rag_cli.py "How do I purify water in the wilderness?"
```

**What it does:**
- ✅ **Queries your full document collection** (69,295 documents)
- ✅ **Uses optimized RAG pipeline** with hybrid search
- ✅ **Provides comprehensive answers** from your books
- ✅ **Cached results** for faster responses
- ✅ **Best configuration** from tuning results

**This is what you should use for serious document querying!**

### 2. Knowledge Distillation - `knowledge_distillation.py`

**Simplified knowledge access without full RAG infrastructure.**

```bash
python knowledge_distillation.py
```

**What it does:**
- ✅ **Uses knowledge template** (50 Q&A pairs from RAG)
- ✅ **Works offline** with existing model
- ✅ **Faster responses** (no document search)
- ✅ **Good for quick questions**

## File Structure

### Core Files (Keep These)
- **`advanced_rag_cli.py`** - **MAIN RAG INTERFACE** (use this for document queries)
- **`knowledge_distillation.py`** - Simplified knowledge access
- **`tuning/gguf_model_integration.py`** - GGUF model integration
- **`RAG-Pipeline/src/rag_pipeline_updated.py`** - RAG pipeline implementation
- **`core/config/rag_config.json`** - RAG configuration

### Data Files
- **`data/knowledge_distillation/knowledge_prompt_template.txt`** - Knowledge template
- **`data/knowledge_distillation/rag_training_dataset.json`** - Training data

### Test Files (In tests/ directory)
- **`tests/test_distilled_knowledge.py`** - Test knowledge distillation
- **`tests/test_lmstudio_integration.py`** - Test LMStudio integration

## When to Use What

### Use `advanced_rag_cli.py` when:
- You want to query your full document collection
- You need comprehensive answers from your books
- You're doing serious research or preparation
- You want the most accurate and detailed responses

### Use `knowledge_distillation.py` when:
- You want quick answers without loading the full RAG system
- You're offline or want faster responses
- You need basic survival/prepper knowledge
- You're testing or prototyping

## Knowledge Areas Covered

Both systems cover:
- Water purification and finding water
- Fire starting and maintenance  
- Shelter building
- Navigation and orientation
- First aid and medical procedures
- Food foraging and preservation
- Emergency preparedness
- Security and self-defense
- Communication protocols
- Tool making and repair

## Performance

### RAG System (`advanced_rag_cli.py`)
- **Response Quality**: Excellent (from your full document collection)
- **Speed**: ~3-5 minutes per query (comprehensive search)
- **Accuracy**: High (direct from your books)
- **Coverage**: Full document collection (69,295 documents)

### Knowledge Distillation (`knowledge_distillation.py`)
- **Response Quality**: Good (from knowledge template)
- **Speed**: ~100 seconds per response
- **Accuracy**: Good (based on RAG extraction)
- **Coverage**: 50 key Q&A pairs

## Quick Start

1. **For serious document querying:**
   ```bash
   python advanced_rag_cli.py
   ```

2. **For quick knowledge access:**
   ```bash
   python knowledge_distillation.py
   ```

## Mission Accomplished! 🎉

You now have:
- ✅ **Full RAG system** for comprehensive document querying
- ✅ **Knowledge distillation** for simplified access
- ✅ **Optimized configurations** from tuning
- ✅ **Working interfaces** for both approaches

**Primary recommendation**: Use `python advanced_rag_cli.py` for your main document querying needs!
