# Quick Start Guide - Prepper-AI-Model

This guide will help you get started with the Prepper-AI-Model project quickly.

## Prerequisites

- Python 3.9 or higher
- At least 8GB RAM (16GB recommended for processing large documents)
- 50GB+ free disk space for processing ~400 books
- Windows 10/11, macOS, or Linux

## Installation

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd Prepper-AI-Model
```

### 2. Create Virtual Environment

**Windows:**

```bash
python -m venv venv
.\venv\Scripts\activate
```

**Linux/macOS:**

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Tesseract OCR

**Windows:**

- Download from: <https://github.com/UB-Mannheim/tesseract/wiki>
- Install and add to PATH

**Linux:**

```bash
sudo apt-get install tesseract-ocr
```

**macOS:**

```bash
brew install tesseract
```

### 5. Download spaCy Model

```bash
python -m spacy download en_core_web_sm
```

## Testing Your Setup

Run the setup test to verify everything is working:

```bash
python Process-Books/test_setup.py
```

You should see all tests pass. If any fail, follow the error messages to fix the issues.

## Quick Test with Sample Documents

### 1. Add Sample Documents

Place a few PDF or EPUB files in the `Process-Books/data/raw/` directory.

### 2. Run Processing

```bash
cd Process-Books
python src/main.py
```

**Exit Controls:**
- Press `Ctrl+C` to stop processing gracefully
- Processing will resume from where it left off
- All resources are cleaned up automatically

### 3. Check Results

- Processed text: `Process-Books/data/processed/[document_name]/[document_name]_text.txt`
- Extracted images: `Process-Books/data/processed/[document_name]/`
- Metadata: `Process-Books/data/metadata/[document_name]_metadata.json`

## Configuration

The system uses a default configuration, but you can customize it:

1. Copy the default config:

   ```bash
   cp Process-Books/config/default_config.json Process-Books/config/my_config.json
   ```

2. Edit `my_config.json` to adjust settings:
   - `max_workers`: Number of parallel processing threads
   - `batch_size`: Number of documents to process in each batch
   - OCR settings, text processing options, etc.

3. Use your custom config:

   ```bash
   python src/main.py --config config/my_config.json
   ```

## Processing Your Document Collection

### 1. Prepare Your Documents

- Place all your documents (PDF, EPUB, etc.) in `Process-Books/data/raw/`
- You can organize them in subdirectories
- Supported formats: PDF, EPUB, MOBI, DOCX, HTML, TXT

### 2. Estimate Processing Time

- Small documents (< 50 pages): ~1-2 minutes each
- Medium documents (50-200 pages): ~5-10 minutes each
- Large documents (> 200 pages): ~15-30 minutes each
- 400 books: ~20-40 hours total (depending on your hardware)

### 3. Start Processing

```bash
cd Process-Books
python src/main.py --max-workers 4
```

**Tips for large collections:**

- Use `--max-workers` to control parallel processing
- Monitor disk space during processing
- Check `processing.log` for detailed progress
- The system can be stopped and resumed

### 4. Monitor Progress

- Check `processing.log` for detailed logs
- Look for `processing_summary.json` for overall statistics
- Monitor the progress bar during processing

## Output Structure

After processing, you'll have:

   ```text
   Process-Books/data/
   ├── processed/
   │   ├── document1/
   │   │   ├── document1_text.txt          # Cleaned text content
   │   │   ├── page_1_img_1_abc123.png     # Extracted images
   │   │   └── page_2_img_1_def456.png
   │   └── document2/
   │       └── ...
   └── metadata/
      ├── document1_metadata.json         # Document metadata
      └── document2_metadata.json
   ```

## Troubleshooting

### Common Issues

1. **Tesseract not found**
   - Install Tesseract OCR (see installation section)
   - Add to PATH on Windows

2. **Out of memory errors**
   - Reduce `max_workers` in config
   - Process smaller batches
   - Close other applications

3. **Slow processing**
   - Increase `max_workers` (if you have more RAM)
   - Use SSD storage for better I/O performance
   - Disable image extraction if not needed

4. **OCR quality issues**
   - Adjust `confidence_threshold` in config
   - Enable `preprocess_image` for better results
   - Try different OCR engines

### Getting Help

- Check `processing.log` for detailed error messages
- Run `python Process-Books/test_setup.py` to verify setup
- Review the full documentation in `README.md` and `PROJECT_OUTLINE.md`

## Next Steps

Once document processing is complete:

1. **RAG Pipeline**: Build the knowledge base (Phase 2)
2. **Model Optimization**: Optimize for your target devices (Phase 3)
3. **Deployment**: Deploy to mobile, desktop, or Raspberry Pi (Phase 4)

See `PROJECT_OUTLINE.md` for detailed information about the complete project roadmap.

## Performance Tips

- **Storage**: Use SSD for faster I/O
- **RAM**: 16GB+ recommended for large collections
- **CPU**: More cores = faster parallel processing
- **Network**: If processing on cloud, ensure good bandwidth for large files

## Security Notes

- All processing is done locally
- No data is transmitted to external servers
- Consider encrypting sensitive documents before processing
- Review extracted content for any sensitive information
