# Enhanced RAG Pipeline - Inference Engine

## 🚀 Overview

Note: This README covers the enhanced RAG/inference subsystem. For the full project workflow (from document processing through model export), see the repository root `README.md`.

This Enhanced RAG (Retrieval Augmented Generation) Pipeline provides advanced document processing, intelligent query optimization, and sophisticated retrieval capabilities. It's designed to significantly improve the quality and relevance of document retrieval through multiple optimization techniques.

## ✨ Key Features

- **Advanced Preprocessing**: Semantic chunking with content filtering and enrichment
- **Query Optimization**: Multi-query generation with expansion and reformulation
- **Enhanced Retrieval**: Ensemble search with intelligent result fusion
- **Performance Analysis**: Comprehensive testing and evaluation
- **Automated Pipeline**: Complete orchestration with proper error handling
- **Documentation Generation**: Automatic creation of comprehensive docs

## 📁 Project Structure

```
Inference-Engine/
├── master_pipeline.py          # 🎯 Main orchestration script
├── advanced_preprocessing.py   # 📚 Advanced document processing
├── enhanced_rag_pipeline.py    # 🔍 Enhanced RAG with query optimization
├── query_optimization.py       # 🎯 Query optimization module
├── test_query_optimization.py  # 🧪 Performance testing
├── file_inventory.py          # 📋 File management and cleanup
├── run_pipeline.bat           # 🪟 Windows batch runner
├── docs/                      # 📖 Generated documentation
└── README.md                  # 📄 This file
```

## 🚀 Quick Start

### Prerequisites Check

First, run the prerequisites checker to ensure everything is set up correctly:

```bash
python check_prerequisites.py
```

This will check:
- Process-Books directory and data
- RAG-Pipeline directory
- Virtual environment
- Required Python packages
- NLTK data

### Manual Prerequisites Setup

If the checker shows missing items, set them up manually:

1. **Virtual Environment**: Ensure the virtual environment is activated
   ```bash
   # From the Prepper-AI-Model directory
   venv\Scripts\activate
   ```

2. **Dependencies**: All required packages should be installed
   ```bash
   pip install -r requirements.txt
   ```

3. **NLTK Data**: Ensure NLTK data is downloaded
   ```bash
   python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet'); nltk.download('averaged_perceptron_tagger')"
   ```

4. **Process-Books Data**: Ensure Process-Books pipeline has been run to create `_RAG_READY.txt` files
   ```bash
   # From Process-Books directory
   python src/main.py
   ```

### Running the Enhanced RAG Pipeline

#### Option 1: Windows Batch Script (Recommended)
```bash
# From the Inference-Engine directory
run_pipeline.bat
```

#### Option 2: Python Script
```bash
# From the Inference-Engine directory
python master_pipeline.py
```

#### Option 3: Selective Execution
```bash
# Skip preprocessing (use existing enhanced data)
python master_pipeline.py --skip-preprocessing

# Skip indexing (use existing index)
python master_pipeline.py --skip-indexing

# Skip testing (build only)
python master_pipeline.py --skip-testing

# Clean up temporary files
python master_pipeline.py --cleanup

# Generate documentation (optional)
python master_pipeline.py --generate-docs
```

## 🔧 Pipeline Steps

### Step 1: Advanced Preprocessing
- **Purpose**: Process documents with semantic chunking and content filtering
- **Features**:
  - Semantic chunking that respects natural content boundaries
  - Content filtering to remove low-quality and repetitive content
  - Semantic enrichment (topics, entities, readability scoring)
  - Quality scoring and information density calculation
- **Output**: Enhanced JSON files with detailed metadata

### Step 2: RAG File Creation
- **Purpose**: Create optimized files for RAG indexing
- **Process**:
  - Load enhanced JSON data
  - Filter chunks by quality metrics (readability > 0.2, info density > 0.2)
  - Concatenate into RAG-compatible text
  - Save metadata for future reference
- **Output**: RAG-ready text files and metadata

### Step 3: Index Rebuild
- **Purpose**: Build vector store with enhanced content
- **Process**:
  - Clear existing vector store
  - Initialize RAG pipeline
  - Build index from RAG-ready files
  - Verify index statistics
- **Output**: Updated vector store with enhanced content

### Step 4: Query Optimization Testing
- **Purpose**: Evaluate performance improvements
- **Test Cases**:
  - Medical queries (wound healing phases)
  - Agricultural queries (beekeeping equipment)
  - Food storage queries (common mistakes)
  - Environmental queries (carbon emissions, renewable energy)
- **Metrics**: Relevance rate, average score, response time, improvement analysis

## 🎯 Query Optimization Features

### Multi-Query Generation
- **Query Expansion**: Adds synonyms and related terms
- **Query Reformulation**: Rewrites queries using templates
- **Domain Enhancement**: Adds domain-specific terms
- **Result Fusion**: Intelligently combines results from multiple queries

### Search Strategies
1. **Single Query**: Basic optimized query
2. **Multi-Query**: Multiple queries with fusion
3. **Ensemble**: Multiple retrieval methods (dense + BM25 + hybrid)

### Result Fusion
- **Deduplication**: Removes duplicate results
- **Score Weighting**: Combines scores from different methods
- **Metadata Enrichment**: Adds fusion information
- **Confidence Scoring**: Assigns confidence to fused results

## 📊 Performance Metrics

The system tracks comprehensive performance metrics:

- **Relevance Rate**: Percentage of relevant results
- **Average Score**: Mean relevance score
- **Response Time**: Query processing time
- **Improvement Analysis**: Comparison with baseline performance

## 🧹 File Management

### File Inventory System
```bash
# Scan directory and create inventory
python file_inventory.py --scan

# Print inventory report
python file_inventory.py --report

# Interactive cleanup
python file_inventory.py --cleanup

# Complete workflow
python file_inventory.py --all
```

### File Categories
- **Core Modules**: Essential pipeline components
- **Testing**: Test scripts for validation
- **Temporary**: Files that can be cleaned up
- **Utilities**: Helper scripts and configuration
- **Documentation**: Generated documentation
- **Logs**: Execution logs

## 📖 Documentation

The pipeline automatically generates comprehensive documentation:

- **README.md**: Overview and quick start guide
- **PIPELINE.md**: Detailed pipeline documentation
- **USAGE.md**: Usage guide and examples

## 🔍 Troubleshooting

### Common Issues

1. **Missing processed files**
   - Ensure Process-Books pipeline has run
   - Check `Process-Books/data/processed/` directory

2. **Index rebuild fails**
   - Check vector store permissions
   - Verify RAG-Pipeline directory exists

3. **Query optimization errors**
   - Verify NLTK data is downloaded
   - Check Python environment

4. **Cache errors**
   - Cache is automatically disabled
   - Check `RAG-Pipeline/config/rag_config.json`

### Logs
- **Pipeline Log**: `master_pipeline.log`
- **RAG Pipeline Log**: Check RAG-Pipeline logs
- **Error Details**: Check console output for specific errors

## 🎯 Configuration

### Chunking Parameters
```python
chunking_config = {
    'min_chunk_size': 150,      # Minimum characters per chunk
    'max_chunk_size': 800,      # Maximum characters per chunk
    'min_word_count': 30,       # Minimum words per chunk
    'min_sentence_count': 2     # Minimum sentences per chunk
}
```

### Quality Filters
- **Readability Score**: Flesch Reading Ease > 0.2
- **Information Density**: Information density ratio > 0.2

### Search Parameters
- **Top-k**: Number of results to retrieve (default: 5)
- **Strategy**: Search strategy ('single', 'multi_query', 'ensemble')

## 🔄 Workflow Integration

### With Process-Books Pipeline
1. Run Process-Books pipeline to create `_RAG_READY.txt` files
2. Run Enhanced RAG Pipeline to process and index
3. Use enhanced retrieval for queries

### With RAG-Pipeline
- Enhanced pipeline extends the base RAG-Pipeline
- Maintains compatibility with existing functionality
- Adds advanced features on top

## 🚀 Advanced Usage

### Custom Query Optimization
```python
from query_optimization import QueryOptimizer

optimizer = QueryOptimizer()
result = optimizer.optimize_query("Your query here")
print(f"Primary query: {result.primary_query}")
print(f"Fallback queries: {result.fallback_queries}")
```

### Enhanced RAG Pipeline
```python
from enhanced_rag_pipeline import EnhancedRAGPipeline

pipeline = EnhancedRAGPipeline()
results = pipeline.search_with_optimization(
    query="Your query here",
    top_k=5,
    strategy='multi_query'  # 'single', 'multi_query', 'ensemble'
)
```

### Advanced Preprocessing
```python
from advanced_preprocessing import AdvancedPreprocessor

preprocessor = AdvancedPreprocessor()
processed_data = preprocessor.process_document(
    document_id="example",
    text_content="Your text here...",
    chunking_config={...}
)
```

## 📈 Performance Tuning

### Optimizing for Your Content
1. **Adjust chunking parameters** based on your document structure
2. **Modify quality filters** based on your content requirements
3. **Experiment with search strategies** for your use case
4. **Fine-tune query optimization** parameters

### Monitoring Performance
- Use the test suite to evaluate improvements
- Monitor relevance rates and response times
- Adjust parameters based on performance metrics

## 🤝 Contributing

When adding new features or modifications:

1. **Update file inventory** with new files
2. **Add comprehensive tests** for new functionality
3. **Update documentation** to reflect changes
4. **Follow existing patterns** for consistency

## 📄 License

This project is part of the Prepper-AI-Model system. See the main project license for details.

---

## 🎉 Success Indicators

When the pipeline is working correctly, you should see:

- ✅ All pipeline steps complete successfully
- ✅ Enhanced documents created with rich metadata
- ✅ RAG index rebuilt with improved content
- ✅ Query optimization tests show improvements
- ✅ Comprehensive documentation generated
- ✅ Clean file organization maintained

The system is designed to be robust, well-documented, and easy to use while providing significant improvements in retrieval quality and relevance.
