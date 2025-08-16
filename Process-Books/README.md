# Prepper-AI-Model Document Processing

Note: This README focuses on the processing component only. For the full end-to-end workflow (setup, processing, indexing, GGUF export), see the top-level `README.md` in the repository root.

A comprehensive document processing pipeline that extracts text and images from PDF and EPUB files using OCR and intelligent text processing, with **Marker PDF extractor integration** for high-quality text extraction and **quorum-based accuracy validation**.

## 🆕 New: Marker PDF Extractor Integration

This project now includes integration with the [Marker PDF extractor](https://github.com/datalab-to/marker), providing:

- **95.67% accuracy** (vs 84.24% for LLaMAParse)
- **2.84 seconds** average processing time per page
- **Quorum-based validation** for improved accuracy
- **Automatic fallback** to other extractors
- **Quality assessment** and comparison

### Quick Marker Setup
```bash
# Install Marker
python install_marker.py

# Test integration
python test_marker_quorum_integration.py

# See full documentation
cat MARKER_INTEGRATION_GUIDE.md
```

## 🚀 Quick Start

### 1. Setup
```bash
cd Process-Books
python tests/test_setup.py  # Verify your setup
```

### 2. Configure Paths (Optional)
```bash
python setup_custom_path.py setup  # Set custom document directory
```

### 3. Process Documents
```bash
python src/main.py  # Start processing
```

## 📁 Directory Structure

```
Process-Books/
├── src/                    # Core processing modules
│   ├── main.py            # Entry point
│   ├── document_processor.py  # Main processing logic
│   ├── config_manager.py  # Configuration handling
│   ├── exit_manager.py    # Graceful shutdown
│   └── cli.py             # User interface
├── config/                # Configuration files
├── data/                  # Input/output data
│   ├── raw/              # Place your documents here
│   ├── processed/        # Processed output
│   └── metadata/         # Processing metadata
├── tests/
│   └── test_setup.py     # System verification
└── setup_custom_path.py  # Path configuration tool
```

## ⚙️ Configuration

### Default Settings
- **Input**: `data/raw/` (place your PDF/EPUB files here)
- **Output**: `data/processed/` (processed text and images)
- **Workers**: 4 parallel processing threads
- **Batch Size**: 10 documents per batch
- **OCR Timeout**: 30 seconds per image

### Custom Configuration
1. Copy the default config:
   ```bash
   cp config/default_config.json config/my_config.json
   ```

2. Edit `my_config.json` to adjust settings:
   ```json
   {
     "max_workers": 4,
     "batch_size": 10,
     "ocr": {
       "timeout_seconds": 30,
       "confidence_threshold": 60
     }
   }
   ```

3. Use your config:
   ```bash
   python src/main.py --config config/my_config.json
   ```

## 🎮 Usage

### Basic Processing
```bash
python src/main.py
```

### Advanced Options
```bash
# Custom input directory
python src/main.py --input-dir /path/to/documents

# Custom configuration
python src/main.py --config config/my_config.json

# Force reprocess all documents
python src/main.py --force-reprocess

# Adjust worker threads
python src/main.py --max-workers 8

# Debug logging
python src/main.py --log-level DEBUG
```

## 🛑 Exit Handling

The system supports graceful shutdown at any time:

- **Press `Ctrl+C`** to stop processing gracefully
- **Processing resumes** from where it left off
- **Resources are cleaned up** automatically
- **Partial results are saved** before exit

### Exit Points
- Before starting each document
- During extraction (if exit requested)
- Between OCR images (with timeout protection)
- Between document batches

## 📊 Output

### Processed Documents
Each document creates a directory in `data/processed/[document_name]/`:
- `[document_name]_text.txt` - Cleaned text content
- `page_1_img_1_abc123.png` - Extracted images
- `page_1_combined.png` - Combined page fragments
- `[document_name]_ocr_results.json` - OCR processing results

### Metadata
Processing metadata is saved to `data/metadata/[document_name]_metadata.json`:
```json
{
  "file_path": "path/to/document.pdf",
  "processing_time": 45.2,
  "text_length": 15420,
  "images_count": 15,
  "processing_steps": ["extraction", "text_cleaning", "ocr", "text_saving"]
}
```

### Summary
After processing, a summary is saved to `processing_summary.json`:
```json
{
  "total_documents": 25,
  "processed": 23,
  "failed": 2,
  "success_rate": 0.92,
  "total_time": 1200.5,
  "failed_files": ["problematic_doc1.pdf", "problematic_doc2.pdf"]
}
```

## 🔧 Troubleshooting

### Common Issues

1. **"Input directory does not exist"**
   ```bash
   python setup_custom_path.py setup  # Configure document path
   ```

2. **OCR timeout errors**
   - Increase `timeout_seconds` in config
   - Reduce `max_workers` to lower system load

3. **Memory issues**
   - Reduce `max_workers` in configuration
   - Process smaller batches
   - Close other applications

4. **Tesseract not found**
   - Install Tesseract OCR (optional)
   - EasyOCR will be used as fallback

5. **Too many warnings during processing**
   - Enable warning suppression in config:
   ```json
   {
     "ocr": {
       "suppress_warnings": true
     },
     "page_combination": {
       "suppress_warnings": true
     },
     "logging": {
       "suppress_warnings": true
     }
   }
   ```

### Debug Mode
```bash
python src/main.py --log-level DEBUG
```

Check `processing.log` for detailed error information.

## 📈 Performance

### Processing Times (approximate)
- **Small documents** (< 50 pages): 1-2 minutes each
- **Medium documents** (50-200 pages): 5-10 minutes each  
- **Large documents** (> 200 pages): 15-30 minutes each
- **400 books**: 20-40 hours total

### Optimization Tips
- **SSD storage** for faster I/O
- **16GB+ RAM** for large collections
- **More CPU cores** = faster parallel processing
- **Reduce workers** if memory is limited

## 🔄 Resume Capability

The system automatically detects and skips already processed documents:

- **Completed documents** are not reprocessed
- **Partial processing** can be resumed
- **Force reprocess** with `--force-reprocess` flag
- **Status tracking** via metadata files

## 🛡️ Security

- **Local processing only** - no data sent to external servers
- **No network access** required for processing
- **Consider encrypting** sensitive documents before processing
- **Review extracted content** for any sensitive information

## 📋 Requirements

### System Requirements
- Python 3.9+
- 8GB RAM minimum (16GB recommended)
- 50GB+ free disk space
- Windows 10/11, macOS, or Linux

### Python Dependencies
```bash
pip install -r requirements.txt
```

### Optional: Tesseract OCR
- **Windows**: Download from [UB-Mannheim](https://github.com/UB-Mannheim/tesseract/wiki)
- **Linux**: `sudo apt-get install tesseract-ocr`
- **macOS**: `brew install tesseract`

## 🆘 Getting Help

1. **Check the logs**: `processing.log` contains detailed information
2. **Verify setup**: `python tests/test_setup.py`
3. **Test path access**: `python setup_custom_path.py test`
4. **Review configuration**: Check `config/default_config.json`

## 📝 License

This project is part of the Prepper-AI-Model system. See the main project README for license information.
