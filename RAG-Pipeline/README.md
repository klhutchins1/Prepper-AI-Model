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
