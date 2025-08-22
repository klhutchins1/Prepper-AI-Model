#!/usr/bin/env python3
"""
Build RAG Index from Cleaned RAG-ready documents.

This script builds the RAG index from the cleaned and optimized documents
created by the RAG data cleaner.
"""

import sys
import logging
import json
from pathlib import Path

# Add the src directory to the path
sys.path.append(str(Path(__file__).parent / 'src'))

from rag_pipeline import RAGPipeline

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def load_cleaned_documents(input_directory: Path) -> list:
    """
    Load cleaned RAG-ready documents from JSON files.
    
    Args:
        input_directory: Directory containing cleaned RAG-ready JSON files
        
    Returns:
        List of document dictionaries
    """
    documents = []
    
    # Find all RAG-ready JSON files
    rag_files = list(input_directory.glob("*_RAG_READY.json"))
    logger.info(f"Found {len(rag_files)} cleaned RAG-ready files")
    
    for file_path in rag_files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                rag_data = json.load(f)
            
            # Extract document name
            doc_name = file_path.stem.replace('_RAG_READY', '')
            
            # Create document entry
            document = {
                'id': doc_name,
                'text': rag_data.get('text', ''),
                'metadata': rag_data.get('metadata', {}),
                'chunks': rag_data.get('chunks', []),
                'source_file': str(file_path)
            }
            
            documents.append(document)
            logger.debug(f"Loaded document: {doc_name}")
            
        except Exception as e:
            logger.error(f"Failed to load document {file_path.name}: {e}")
            continue
    
    logger.info(f"Loaded {len(documents)} cleaned documents")
    return documents


def main():
    """Build the RAG index from cleaned RAG-ready documents."""
    try:
        print("🚀 Building RAG Index from Cleaned RAG-ready documents...")
        
        # Initialize RAG pipeline
        rag_pipeline = RAGPipeline()
        
        # Load documents from the cleaned RAG-ready directory
        input_directory = Path("../Process-Books/data/cleaned_rag_ready/")
        
        if not input_directory.exists():
            print(f"❌ Cleaned RAG-ready directory not found: {input_directory}")
            print("💡 Please run the RAG data cleaning process first:")
            print("   cd ../Process-Books")
            print("   python clean_rag_data.py")
            return
        
        print(f"📚 Loading cleaned documents from: {input_directory}")
        
        # Load cleaned documents
        documents = load_cleaned_documents(input_directory)
        
        if not documents:
            print("❌ No cleaned documents found in the directory")
            return
        
        print(f"✅ Loaded {len(documents)} cleaned documents")
        
        # Show document statistics
        total_chunks = sum(len(doc.get('chunks', [])) for doc in documents)
        avg_quality = sum(doc.get('metadata', {}).get('avg_quality_score', 0) for doc in documents) / len(documents)
        
        print(f"📊 Document Statistics:")
        print(f"   Total chunks: {total_chunks}")
        print(f"   Average quality score: {avg_quality:.3f}")
        
        # Build the index using the cleaned documents
        print("🔨 Building RAG index from cleaned documents...")
        
        # Process documents through the RAG pipeline
        rag_pipeline.process_documents(documents)
        
        # Save the index
        rag_pipeline.save_vector_store()
        rag_pipeline.save_bm25_index()
        
        # Get statistics
        stats = rag_pipeline.get_document_stats()
        
        print("\n🎉 RAG Index built successfully from cleaned data!")
        print(f"📊 Statistics:")
        print(f"   Total Documents: {stats.get('total_documents', 0)}")
        print(f"   Total Chunks: {stats.get('total_chunks', 0)}")
        print(f"   Index Size: {stats.get('index_size_mb', 0):.2f} MB")
        
        # Test a simple query
        print("\n🧪 Testing the index with a sample query...")
        test_results = rag_pipeline.query("emergency preparedness", top_k=3)
        
        if test_results.get('results'):
            print(f"✅ Test query successful! Found {len(test_results['results'])} results")
            print("   Sample result:")
            print(f"   - Document: {test_results['results'][0].get('document_id', 'Unknown')}")
            print(f"   - Score: {test_results['results'][0].get('score', 0):.3f}")
            print(f"   - Text preview: {test_results['results'][0].get('text', '')[:100]}...")
        else:
            print("⚠️ Test query returned no results")
        
        print("\n🎯 Your cleaned RAG index is ready!")
        print("You can now use it with your GGUF model:")
        print("   python query_with_gguf.py")
        
        # Show quality comparison
        print(f"\n📈 Quality Improvement:")
        print(f"   Original data: Raw extracted text with formatting issues")
        print(f"   Cleaned data: Optimized chunks with quality scoring")
        print(f"   Average quality score: {avg_quality:.3f}")
        
    except Exception as e:
        print(f"❌ Error building RAG index: {e}")
        logger.error(f"Error in main: {e}")


if __name__ == "__main__":
    main()


