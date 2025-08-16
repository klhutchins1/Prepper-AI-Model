#!/usr/bin/env python3
"""
Prerequisites Checker for Enhanced RAG Pipeline

This script checks if all prerequisites are met before running the master pipeline.
"""

import sys
import os
from pathlib import Path

def check_prerequisites():
    """Check if all prerequisites are met."""
    print("🔍 Checking prerequisites for Enhanced RAG Pipeline...")
    print("=" * 60)
    
    # Get base directory
    base_dir = Path(__file__).parent
    process_books_dir = base_dir.parent / "Process-Books"
    rag_pipeline_dir = base_dir.parent / "RAG-Pipeline"
    
    all_good = True
    
    # Check 1: Process-Books directory
    print("📁 Checking Process-Books directory...")
    if process_books_dir.exists():
        print("   ✅ Process-Books directory found")
    else:
        print("   ❌ Process-Books directory not found")
        print(f"      Expected: {process_books_dir}")
        all_good = False
    
    # Check 2: RAG-Pipeline directory
    print("📁 Checking RAG-Pipeline directory...")
    if rag_pipeline_dir.exists():
        print("   ✅ RAG-Pipeline directory found")
    else:
        print("   ❌ RAG-Pipeline directory not found")
        print(f"      Expected: {rag_pipeline_dir}")
        all_good = False
    
    # Check 3: Processed data directory
    print("📁 Checking processed data directory...")
    processed_data_dir = process_books_dir / "data" / "processed"
    if processed_data_dir.exists():
        print("   ✅ Processed data directory found")
        
        # Check for processed text files (they may be in subdirectories)
        processed_files = []
        for subdir in processed_data_dir.iterdir():
            if subdir.is_dir():
                subdir_files = list(subdir.glob("*_processed.txt"))
                processed_files.extend(subdir_files)
        
        if processed_files:
            print(f"   ✅ Found {len(processed_files)} processed text files")
            for file_path in processed_files[:3]:  # Show first 3
                print(f"      - {file_path.name}")
            if len(processed_files) > 3:
                print(f"      ... and {len(processed_files) - 3} more")
        else:
            print("   ❌ No processed text files found")
            print("      You need to run the Process-Books pipeline first")
            all_good = False
    else:
        print("   ❌ Processed data directory not found")
        print(f"      Expected: {processed_data_dir}")
        all_good = False
    
    # Check 4: Virtual environment
    print("🐍 Checking virtual environment...")
    if hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix):
        print("   ✅ Virtual environment appears to be active")
    else:
        print("   ⚠️  Virtual environment may not be active")
        print("      Make sure to run: venv\\Scripts\\activate")
    
    # Check 5: Required Python packages
    print("📦 Checking required packages...")
    required_packages = [
        ('nltk', 'nltk'),
        ('transformers', 'transformers'), 
        ('torch', 'torch'), 
        ('faiss-cpu', 'faiss'), 
        ('sentence-transformers', 'sentence_transformers'), 
        ('scikit-learn', 'sklearn')
    ]
    
    missing_packages = []
    for package_name, import_name in required_packages:
        try:
            __import__(import_name)
            print(f"   ✅ {package_name}")
        except ImportError:
            print(f"   ❌ {package_name}")
            missing_packages.append(package_name)
    
    if missing_packages:
        print(f"   Missing packages: {', '.join(missing_packages)}")
        print("   Run: pip install -r requirements.txt")
        all_good = False
    
    # Check 6: NLTK data
    print("📚 Checking NLTK data...")
    try:
        import nltk
        nltk_data = nltk.data.find('tokenizers/punkt')
        print("   ✅ NLTK punkt tokenizer found")
    except LookupError:
        print("   ❌ NLTK punkt tokenizer not found")
        print("   Run: python -c \"import nltk; nltk.download('punkt')\"")
        all_good = False
    
    try:
        from nltk.corpus import wordnet
        # Test if wordnet is actually working
        synsets = wordnet.synsets('test')
        print("   ✅ NLTK wordnet found and working")
    except (LookupError, ImportError):
        print("   ❌ NLTK wordnet not found or not working")
        print("   Run: python -c \"import nltk; nltk.download('wordnet')\"")
        all_good = False
    
    # Summary
    print("\n" + "=" * 60)
    if all_good:
        print("🎉 All prerequisites are met!")
        print("✅ You can now run the Enhanced RAG Pipeline:")
        print("   python master_pipeline.py")
        print("   or")
        print("   run_pipeline.bat")
    else:
        print("❌ Some prerequisites are missing.")
        print("📋 Please fix the issues above before running the pipeline.")
        print("\n🔧 Common fixes:")
        print("1. Run Process-Books pipeline first:")
        print("   cd ../Process-Books")
        print("   python src/main.py")
        print("\n2. Activate virtual environment:")
        print("   venv\\Scripts\\activate")
        print("\n3. Install missing packages:")
        print("   pip install -r requirements.txt")
        print("\n4. Download NLTK data:")
        print("   python -c \"import nltk; nltk.download('punkt'); nltk.download('wordnet'); nltk.download('averaged_perceptron_tagger')\"")
    
    return all_good

if __name__ == "__main__":
    check_prerequisites()
