#!/usr/bin/env python3
"""
Apply Enhanced Preprocessing to Existing Processed Books

This script applies the enhanced preprocessing pipeline to the existing processed books
and rebuilds the RAG index with better quality content for improved retrieval.
"""

import sys
import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Any

# Add paths for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'RAG-Pipeline', 'src'))

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from enhanced_preprocessing import EnhancedPreprocessor


def load_processed_books(processed_dir: Path) -> List[Dict[str, Any]]:
    """Load all processed books from the processed directory."""
    books = []
    
    if not processed_dir.exists():
        logger.error(f"Processed directory does not exist: {processed_dir}")
        return books
    
    # Find all processed text files
    for book_dir in processed_dir.iterdir():
        if book_dir.is_dir():
            # Look for processed text files
            processed_files = list(book_dir.glob("*_RAG_READY.txt"))
            
            for processed_file in processed_files:
                try:
                    with open(processed_file, 'r', encoding='utf-8') as f:
                        text = f.read()
                    
                    book_info = {
                        'document_id': book_dir.name,
                        'file_path': processed_file,
                        'text': text,
                        'word_count': len(text.split())
                    }
                    books.append(book_info)
                    logger.info(f"Loaded {book_dir.name}: {book_info['word_count']} words")
                    
                except Exception as e:
                    logger.error(f"Failed to load {processed_file}: {e}")
    
    return books


def apply_enhanced_preprocessing(books: List[Dict[str, Any]], 
                               output_dir: Path,
                               config: Dict = None) -> List[Dict[str, Any]]:
    """Apply enhanced preprocessing to all books."""
    
    if config is None:
        config = {
            'chunking': {
                'min_chunk_size': 150,
                'max_chunk_size': 800,
                'target_chunk_size': 400,
                'overlap_size': 50,
                'preserve_sentences': True,
                'preserve_paragraphs': True,
                'detect_sections': True,
                'detect_lists': True
            }
        }
    
    # Initialize preprocessor
    preprocessor = EnhancedPreprocessor(config)
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    enhanced_books = []
    
    for book in books:
        try:
            logger.info(f"Processing {book['document_id']}...")
            
            # Apply enhanced preprocessing
            enhanced_result = preprocessor.process_document(
                book['text'], 
                book['document_id']
            )
            
            # Save enhanced document
            preprocessor.save_enhanced_document(enhanced_result, output_dir)
            
            # Add to results
            enhanced_books.append({
                'original_book': book,
                'enhanced_result': enhanced_result
            })
            
            logger.info(f"✓ Enhanced {book['document_id']}: "
                       f"{enhanced_result['statistics']['total_chunks']} chunks, "
                       f"avg score: {enhanced_result['statistics']['average_content_score']:.3f}")
            
        except Exception as e:
            logger.error(f"Failed to process {book['document_id']}: {e}")
    
    return enhanced_books


def create_rag_compatible_files(enhanced_books: List[Dict[str, Any]], 
                              output_dir: Path) -> None:
    """Create RAG-compatible files from enhanced preprocessing results."""
    
    rag_dir = output_dir / "rag_ready"
    rag_dir.mkdir(exist_ok=True)
    
    total_chunks = 0
    
    for book_data in enhanced_books:
        book_id = book_data['original_book']['document_id']
        enhanced_result = book_data['enhanced_result']
        
        # Create book directory
        book_dir = rag_dir / book_id
        book_dir.mkdir(exist_ok=True)
        
        # Save processed text file (compatible with existing RAG pipeline)
        processed_text = ""
        for chunk in enhanced_result['chunks']:
            processed_text += chunk['text'] + "\n\n"
        
        processed_file = book_dir / f"{book_id}_RAG_READY.txt"
        with open(processed_file, 'w', encoding='utf-8') as f:
            f.write(processed_text)
        
        # Save enhanced metadata
        metadata_file = book_dir / f"{book_id}_enhanced_metadata.json"
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(enhanced_result, f, indent=2, ensure_ascii=False)
        
        total_chunks += len(enhanced_result['chunks'])
        logger.info(f"✓ Created RAG files for {book_id}: {len(enhanced_result['chunks'])} chunks")
    
    logger.info(f"✓ Total chunks created: {total_chunks}")


def rebuild_rag_index(rag_ready_dir: Path) -> None:
    """Rebuild the RAG index with enhanced content."""
    
    try:
        from rag_pipeline import RAGPipeline
        
        logger.info("Initializing RAG pipeline...")
        pipeline = RAGPipeline()
        
        # Clear existing index
        logger.info("Clearing existing index...")
        import shutil
        vectorstore_dir = Path("../RAG-Pipeline/data/vectorstore")
        if vectorstore_dir.exists():
            shutil.rmtree(vectorstore_dir)
            vectorstore_dir.mkdir(parents=True)
        
        # Build new index
        logger.info("Building new RAG index with enhanced content...")
        pipeline.build_index(input_directory=rag_ready_dir)
        
        # Get statistics
        stats = pipeline.get_document_stats()
        logger.info(f"✓ RAG index rebuilt successfully: {stats.get('total_documents', 0)} documents")
        
    except Exception as e:
        logger.error(f"Failed to rebuild RAG index: {e}")


def main():
    """Main function to apply enhanced preprocessing and rebuild RAG index."""
    
    print("🚀 Enhanced Preprocessing Pipeline")
    print("=" * 50)
    
    # Paths
    processed_dir = Path("../Process-Books/data/processed")
    output_dir = Path("../Process-Books/data/enhanced")
    
    # Step 1: Load existing processed books
    print("\n📚 Step 1: Loading existing processed books...")
    books = load_processed_books(processed_dir)
    
    if not books:
        print("❌ No processed books found!")
        return
    
    print(f"✓ Loaded {len(books)} books")
    
    # Step 2: Apply enhanced preprocessing
    print("\n🔧 Step 2: Applying enhanced preprocessing...")
    enhanced_books = apply_enhanced_preprocessing(books, output_dir)
    
    if not enhanced_books:
        print("❌ No books were successfully processed!")
        return
    
    print(f"✓ Enhanced {len(enhanced_books)} books")
    
    # Step 3: Create RAG-compatible files
    print("\n📁 Step 3: Creating RAG-compatible files...")
    create_rag_compatible_files(enhanced_books, output_dir)
    
    # Step 4: Rebuild RAG index
    print("\n🔍 Step 4: Rebuilding RAG index...")
    rag_ready_dir = output_dir / "rag_ready"
    rebuild_rag_index(rag_ready_dir)
    
    # Summary
    print("\n🎉 Enhanced Preprocessing Complete!")
    print("=" * 50)
    
    total_original_words = sum(book['word_count'] for book in books)
    total_enhanced_chunks = sum(
        len(book_data['enhanced_result']['chunks']) 
        for book_data in enhanced_books
    )
    avg_content_score = sum(
        book_data['enhanced_result']['statistics']['average_content_score']
        for book_data in enhanced_books
    ) / len(enhanced_books) if enhanced_books else 0
    
    print(f"📊 Summary:")
    print(f"   • Original books: {len(books)}")
    print(f"   • Total words: {total_original_words:,}")
    print(f"   • Enhanced chunks: {total_enhanced_chunks}")
    print(f"   • Average content score: {avg_content_score:.3f}")
    print(f"   • Output directory: {output_dir}")
    print(f"   • RAG-ready files: {rag_ready_dir}")


if __name__ == "__main__":
    main()
