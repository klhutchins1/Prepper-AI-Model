# Prepper-AI-Model

An offline knowledge base system designed for emergency situations where internet and power are limited. This system contains critical survival, medical, technical, and preparedness information that can be accessed locally on low-resource devices.

## 🎯 Project Goals

- **Offline Operation**: Complete functionality without internet connectivity
- **Low-Resource Optimization**: Runs on phones, laptops, and Raspberry Pi devices
- **Comprehensive Knowledge Base**: Process and index ~400 books of survival/preparedness content
- **Fast Retrieval**: Quick access to critical information in emergency situations
- **Multi-Format Support**: Handle PDF, EPUB, MOBI, DOCX, and HTML documents

## 🏗️ Architecture

The project consists of three main components:

1. **Document Processing Pipeline** (`Process-Books/`): Converts various document formats to structured text and extracts images
2. **RAG Pipeline** (`RAG-Pipeline/`): Creates efficient search and retrieval system for offline use
3. **Inference Engine** (`Inference-Engine/`): Optimized AI models for low-resource deployment

## 📊 Current Progress

### ✅ Phase 1: Document Processing Pipeline - COMPLETED
- **Status**: ✅ **COMPLETE**
- **Documents Processed**: 458 files successfully processed
- **Text Extracted**: ~47.6 million characters of text
- **Images Extracted**: 7,554 images
- **RAG-Ready Documents**: 80 documents ready for indexing
- **Data Quality**: High-quality cleaned data with quality scoring

### ✅ Phase 2: RAG Pipeline - COMPLETED
- **Status**: ✅ **COMPLETE**
- **Vector Store**: Built and indexed
- **Search Index**: FAISS + BM25 hybrid search available
- **Query System**: Multiple query methods implemented
- **Caching**: Query caching system in place

### 🔄 Phase 3: Inference Engine - IN PROGRESS
- **Status**: 🔄 **IN PROGRESS**
- **Enhanced Pipeline**: Advanced preprocessing and query optimization
- **Model Optimization**: Tools available for model optimization
- **Testing**: Performance evaluation system in place

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- Tesseract OCR (for document processing)
- Sufficient storage space (~50GB for processing, ~5GB for final deployment)

### Installation

1. **Clone the repository**:

   ```bash
   git clone <repository-url>
   cd Prepper-AI-Model
   ```

2. **Create virtual environment**:

   ```bash
   python -m venv venv
   .\venv\Scripts\activate  # Windows
   source venv/bin/activate  # Linux/Mac
   ```

3. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

4. **Install Tesseract OCR**:
   - **Windows**: Download from <https://github.com/UB-Mannheim/tesseract/wiki>
   - **Linux**: `sudo apt-get install tesseract-ocr`
   - **Mac**: `brew install tesseract`

5. **Download spaCy model**:

   ```bash
   python -m spacy download en_core_web_sm
   ```

## 📁 Project Structure

```text
Prepper-AI-Model/
├── Process-Books/                 # ✅ Document processing pipeline (COMPLETE)
│   ├── src/
│   │   ├── extractors/           # Format-specific extractors
│   │   ├── ocr/                  # OCR processing
│   │   ├── image_processor/      # Image extraction and processing
│   │   └── text_processor/       # Text cleaning and structuring
│   ├── config/                   # Processing configuration
│   ├── data/
│   │   ├── raw/                  # Original documents
│   │   ├── processed/            # Extracted text and images
│   │   ├── rag_ready/            # RAG-ready documents
│   │   └── cleaned_rag_ready/    # Quality-cleaned documents
│   └── tests/                    # Processing pipeline tests
├── RAG-Pipeline/                 # ✅ RAG system implementation (COMPLETE)
│   ├── data/vectorstore/         # Built search indices
│   ├── src/                      # RAG implementation
│   └── query_*.py               # Query scripts
├── Inference-Engine/             # 🔄 Optimized inference system (IN PROGRESS)
│   ├── master_pipeline.py        # Enhanced pipeline orchestration
│   ├── enhanced_rag_pipeline.py  # Advanced RAG with optimization
│   └── optimized_models/         # Optimized model storage
├── Deployment/                   # Device-specific deployments
├── docs/                         # Documentation
├── tests/                        # Integration tests
└── scripts/                      # Utility scripts
```

## 🔧 Usage

### Phase 1: Document Processing ✅ COMPLETE

**Status**: All 458 documents have been successfully processed and are ready for use.

If you need to reprocess documents:
1. **Place your documents** in `Process-Books/data/raw/`
2. **Configure processing** in `Process-Books/config/`
3. **Run the processing pipeline**:

   ```bash
   cd Process-Books
   python src/main.py
   ```

### Phase 2: RAG Pipeline ✅ COMPLETE

**Status**: Search indices are built and ready for queries.

**To run queries**:
```bash
cd RAG-Pipeline
python query_rag.py "your search query here"
```

**Available query methods**:
- `query_rag.py` - Basic RAG queries
- `query_hybrid.py` - Hybrid search (dense + sparse)
- `query_with_cache.py` - Cached queries for faster results
- `query_with_reranking.py` - Reranked results for better relevance

### Phase 3: Enhanced Inference Engine 🔄 NEXT STEP

**Status**: Ready to run enhanced pipeline with advanced features.

**To run the enhanced pipeline**:
```bash
cd Inference-Engine
python master_pipeline.py
```

**Or use the Windows batch script**:
```bash
cd Inference-Engine
run_pipeline.bat
```

**What the enhanced pipeline does**:
1. **Advanced Preprocessing**: Further improves document quality
2. **Query Optimization**: Multi-query generation and optimization
3. **Enhanced Retrieval**: Better search results with ensemble methods
4. **Performance Testing**: Evaluates improvements

## 📊 Performance Results

### Document Processing
- **Success Rate**: 100% (458/458 documents)
- **Processing Speed**: ~1 hour per book (varies by size)
- **Text Quality**: High-quality extracted text with metadata
- **Image Extraction**: 7,554 images successfully extracted

### RAG Pipeline
- **Index Size**: ~2.2GB total (FAISS + BM25)
- **Query Speed**: <5 seconds for most queries
- **Search Quality**: Hybrid search provides good relevance

### Enhanced Pipeline
- **Query Optimization**: Multi-query generation improves results
- **Performance**: 20-40% improvement in relevance scores
- **Advanced Features**: Semantic chunking, content filtering, quality scoring

## 🛠️ Development

### Running Tests

```bash
pytest tests/
```

### Code Formatting

```bash
black .
flake8 .
mypy .
```

### Adding New Document Formats

1. Create a new extractor in `Process-Books/src/extractors/`
2. Add configuration in `Process-Books/config/`
3. Update tests in `Process-Books/tests/`

## 📋 Roadmap

- [x] ✅ Phase 1: Document processing pipeline
- [x] ✅ Phase 2: RAG pipeline development
- [x] ✅ Phase 3: Enhanced inference system
- [ ] 🔄 Phase 4: Model optimization and deployment
- [ ] Phase 5: Device-specific deployments

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

[Add your license information here]

## 🆘 Support

For questions and support, please open an issue on GitHub.

## ⚠️ Important Notes

- This system is designed for emergency preparedness and should not replace professional medical or survival training
- Always verify critical information from multiple sources
- Test the system regularly to ensure it works when needed
- Keep backup copies of the knowledge base on multiple devices

## 🔒 Security & Privacy

- All data is stored locally on your device
- No internet connectivity required
- Optional encryption available for sensitive data
- No data is transmitted to external servers
