# RAG-Pipeline

## ✅ Status: COMPLETE

This RAG system is **fully built and ready for use**. The search indices have been created and all query methods are functional.

## 🚀 Quick Start

### Prerequisites
- Virtual environment activated: `venv\Scripts\activate` (from Prepper-AI-Model directory)
- All dependencies installed

### Running Queries

**Basic RAG Query**:
```bash
cd RAG-Pipeline
python query_rag.py "your search query here"
```

**Hybrid Search** (recommended - combines dense and sparse retrieval):
```bash
python query_hybrid.py "your search query here"
```

**Cached Queries** (faster for repeated queries):
```bash
python query_with_cache.py "your search query here"
```

**Reranked Results** (best quality, slower):
```bash
python query_with_reranking.py "your search query here"
```

## 📊 What's Available

- **Vector Store**: FAISS index for semantic search
- **BM25 Index**: Traditional keyword search
- **Hybrid Search**: Combines both methods for better results
- **Query Caching**: Faster repeated queries
- **Reranking**: Improves result relevance

## 🔧 Advanced Usage

For end-to-end workflow (setup, processing, indexing, GGUF export), see the top-level `README.md` in the repository root.

- Core code lives in `src/` and is orchestrated by `Inference-Engine/master_pipeline.py`
- Use the top-level guide to build indices and run evaluation end-to-end

## 🎯 Main Entry Point

**For the best experience, use the main RAG CLI from the root directory:**

```bash
# From Prepper-AI-Model directory
python advanced_rag_cli.py
```

This provides:
- ✅ **Optimized configuration** from tuning results
- ✅ **Hybrid search** with FAISS + BM25
- ✅ **Cached results** for faster responses
- ✅ **Interactive mode** for easy querying
- ✅ **69,295 documents** indexed and ready

## 📁 System Architecture

### Core Components
- **`src/rag_pipeline_updated.py`** - Main RAG pipeline with core infrastructure integration
- **`src/vectorstore/`** - FAISS vector store implementation
- **`src/retrieval/`** - BM25 and hybrid retrieval methods
- **`src/caching/`** - Query and embedding caching system

### Data Integration
- **Vector Store**: 69,295 indexed chunks with FAISS + BM25
- **Cache**: Query and embedding caching for performance
- **Configuration**: Centralized config via `core/config/rag_config.json`

## 📊 Performance Metrics

### Search Performance
- **Query Speed**: ~0.6 seconds per query
- **Index Size**: 6.2GB (FAISS + BM25 + metadata)
- **Cache Hit Rate**: Improves with usage
- **Memory Usage**: Optimized with GPU memory management

### Quality Metrics
- **Hybrid Search**: Combines dense and sparse retrieval
- **Reranking**: Multi-stage result ranking
- **Caching**: Intelligent query caching
- **Fallback**: Multiple retrieval methods

## 🔧 Configuration

### RAG Configuration (`config/rag_config.json`)
```json
{
  "embedding": {
    "model_name": "all-MiniLM-L6-v2",
    "chunk_size": 1000,
    "chunk_overlap": 200
  },
  "retrieval": {
    "top_k": 12,
    "hybrid_weight": 0.5
  },
  "caching": {
    "enabled": true,
    "ttl": 3600
  }
}
```

## 🎯 Integration with Knowledge Distillation

The RAG system now supports **knowledge distillation**:

- **Training Data**: 139 Q&A pairs extracted from RAG system
- **Knowledge Template**: 50 key survival/prepper Q&A pairs
- **Simplified Access**: `python knowledge_distillation.py` for quick queries

## 📈 Current Status

### ✅ Completed Features
- **Vector Store**: FAISS index with 69,295 documents
- **BM25 Index**: Traditional keyword search
- **Hybrid Retrieval**: Combines dense and sparse methods
- **Query Caching**: Performance optimization
- **Reranking**: Multi-stage result ranking
- **Core Integration**: Uses centralized infrastructure

### 🎯 Ready for Production
The RAG system is **complete and optimized** for production use with:
- High-performance search capabilities
- Comprehensive document coverage
- Optimized configurations from tuning
- Integration with knowledge distillation

## 🔗 Integration

This component integrates with:
- **Process-Books**: Uses processed documents for indexing
- **Inference-Engine**: Provides enhanced query capabilities
- **Core Infrastructure**: Uses centralized configuration and logging
- **Knowledge Distillation**: Provides training data and templates

For the complete workflow, see the main `README.md` in the repository root.
