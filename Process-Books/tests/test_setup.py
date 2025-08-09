#!/usr/bin/env python3
"""
Test script to verify Prepper-AI-Model document processing setup.
"""

import sys
import importlib
from pathlib import Path

def test_imports():
    """Test that all required modules can be imported."""
    print("Testing module imports...")
    
    required_modules = [
        'fitz',  # PyMuPDF
        'pdfplumber',
        'ebooklib',
        'pytesseract',
        'easyocr',
        'cv2',
        'PIL',
        'numpy',
        'pandas',
        'transformers',
        'torch',
        'sentence_transformers',
        'faiss',
        'chromadb'
    ]
    
    failed_imports = []
    
    for module in required_modules:
        try:
            importlib.import_module(module)
            print(f"✓ {module}")
        except ImportError as e:
            print(f"✗ {module}: {e}")
            failed_imports.append(module)
    
    if failed_imports:
        print(f"\nFailed to import {len(failed_imports)} modules:")
        for module in failed_imports:
            print(f"  - {module}")
        return False
    else:
        print("\nAll modules imported successfully!")
        return True

def test_tesseract():
    """Test Tesseract OCR installation."""
    print("\nTesting Tesseract OCR...")
    
    try:
        import pytesseract
        import platform
        
        # Set Tesseract path for Windows
        if platform.system() == 'Windows':
            tesseract_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
            if Path(tesseract_path).exists():
                pytesseract.pytesseract.tesseract_cmd = tesseract_path
                print(f"✓ Found Tesseract at: {tesseract_path}")
        
        version = pytesseract.get_tesseract_version()
        print(f"✓ Tesseract version: {version}")
        return True
    except Exception as e:
        print(f"⚠️  Tesseract not available: {e}")
        print("Note: Tesseract is optional. EasyOCR will be used instead.")
        print("To install Tesseract OCR (optional):")
        print("  Windows: Download from https://github.com/UB-Mannheim/tesseract/wiki")
        print("  Linux: sudo apt-get install tesseract-ocr")
        print("  Mac: brew install tesseract")
        return True  # Changed to True since it's optional

def test_easyocr():
    """Test EasyOCR installation."""
    print("\nTesting EasyOCR...")
    
    try:
        import easyocr
        reader = easyocr.Reader(['en'])
        print("✓ EasyOCR initialized successfully")
        return True
    except Exception as e:
        print(f"✗ EasyOCR not available: {e}")
        return False

def test_project_structure():
    """Test that project structure is set up correctly."""
    print("\nTesting project structure...")
    
    # Check if we're in Process-Books directory or project root
    current_dir = Path.cwd()
    if current_dir.name == 'Process-Books':
        # We're in Process-Books directory
        required_dirs = [
            'src',
            'src/extractors',
            'src/ocr',
            'src/text_processor',
            'config',
            'data/raw',
            'data/processed',
            'data/metadata'
        ]
    else:
        # We're in project root
        required_dirs = [
            'Process-Books/src',
            'Process-Books/src/extractors',
            'Process-Books/src/ocr',
            'Process-Books/src/text_processor',
            'Process-Books/config',
            'Process-Books/data/raw',
            'Process-Books/data/processed',
            'Process-Books/data/metadata',
            'RAG-Pipeline/src',
            'Inference-Engine/src'
        ]
    
    missing_dirs = []
    
    for dir_path in required_dirs:
        if Path(dir_path).exists():
            print(f"✓ {dir_path}")
        else:
            print(f"✗ {dir_path}")
            missing_dirs.append(dir_path)
    
    if missing_dirs:
        print(f"\nMissing directories: {len(missing_dirs)}")
        for dir_path in missing_dirs:
            print(f"  - {dir_path}")
        return False
    else:
        print("\nAll required directories exist!")
        return True

def test_config_files():
    """Test that configuration files exist."""
    print("\nTesting configuration files...")
    
    # Check if we're in Process-Books directory or project root
    current_dir = Path.cwd()
    if current_dir.name == 'Process-Books':
        # We're in Process-Books directory
        config_files = [
            'config/default_config.json',
            '../requirements.txt',
            '../README.md',
            '../PROJECT_OUTLINE.md'
        ]
    else:
        # We're in project root
        config_files = [
            'Process-Books/config/default_config.json',
            'requirements.txt',
            'README.md',
            'PROJECT_OUTLINE.md'
        ]
    
    missing_files = []
    
    for file_path in config_files:
        if Path(file_path).exists():
            print(f"✓ {file_path}")
        else:
            print(f"✗ {file_path}")
            missing_files.append(file_path)
    
    if missing_files:
        print(f"\nMissing files: {len(missing_files)}")
        for file_path in missing_files:
            print(f"  - {file_path}")
        return False
    else:
        print("\nAll configuration files exist!")
        return True

def main():
    """Run all tests."""
    print("Prepper-AI-Model Setup Test")
    print("=" * 40)
    
    tests = [
        ("Module Imports", test_imports),
        ("Tesseract OCR", test_tesseract),
        ("EasyOCR", test_easyocr),
        ("Project Structure", test_project_structure),
        ("Configuration Files", test_config_files)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"✗ {test_name} failed with error: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 40)
    print("TEST SUMMARY")
    print("=" * 40)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"{test_name}: {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Your setup is ready for document processing.")
        print("\nNext steps:")
        print("1. Place your documents in Process-Books/data/raw/")
        print("2. Run: cd Process-Books && python src/main.py")
        print("3. Check the processed output in Process-Books/data/processed/")
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please fix the issues above.")
        return 1
    
    return 0

if __name__ == '__main__':
    sys.exit(main())
