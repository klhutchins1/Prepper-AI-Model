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
2. **RAG Pipeline**: Creates efficient search and retrieval system for offline use
3. **Inference Engine**: Optimized AI models for low-resource deployment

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
├── Process-Books/                 # Document processing pipeline
│   ├── src/
│   │   ├── extractors/           # Format-specific extractors
│   │   ├── ocr/                  # OCR processing
│   │   ├── image_processor/      # Image extraction and processing
│   │   └── text_processor/       # Text cleaning and structuring
│   ├── config/                   # Processing configuration
│   ├── data/
│   │   ├── raw/                  # Original documents
│   │   ├── processed/            # Extracted text and images
│   │   └── metadata/             # Document metadata
│   └── tests/                    # Processing pipeline tests
├── RAG-Pipeline/                 # RAG system implementation
├── Inference-Engine/             # Optimized inference system
├── Deployment/                   # Device-specific deployments
├── docs/                         # Documentation
├── tests/                        # Integration tests
└── scripts/                      # Utility scripts
```

## 🔧 Usage

### Phase 1: Document Processing

1. **Place your documents** in `Process-Books/data/raw/`
2. **Configure processing** in `Process-Books/config/`
3. **Run the processing pipeline**:

   ```bash
   cd Process-Books
   python src/main.py
   ```

#### Exit Handling

The document processing system includes comprehensive exit handling for clean termination:

- **Ctrl+C**: Graceful shutdown with cleanup
- **Automatic resume**: Processing can be resumed from where it left off
- **Timeout protection**: OCR operations have configurable timeouts
- **Resource cleanup**: All threads, files, and processes are properly cleaned up

For detailed information, see [EXIT_HANDLING.md](Process-Books/EXIT_HANDLING.md).

### Phase 2: RAG Pipeline

1. **Build the knowledge base**:

   ```bash
   cd RAG-Pipeline
   python src/build_knowledge_base.py
   ```

2. **Test retrieval**:

   ```bash
   python src/test_retrieval.py
   ```

### Phase 3: Inference Engine

1. **Optimize models** for your target devices
2. **Deploy** to mobile, desktop, or Raspberry Pi

## 📊 Performance Targets

- **Processing Speed**: <1 hour per book
- **Model Size**: <2GB for mobile, <5GB for desktop
- **Memory Usage**: <2GB RAM for mobile, <4GB for desktop
- **Response Time**: <5 seconds for queries
- **Accuracy**: >90% for factual information retrieval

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

- [x] Project structure and documentation
- [ ] Phase 1: Document processing pipeline
- [ ] Phase 2: RAG pipeline development
- [ ] Phase 3: Model optimization
- [ ] Phase 4: Device deployment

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
