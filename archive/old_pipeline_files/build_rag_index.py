#!/usr/bin/env python3
"""
Build RAG Index from RAG-ready documents.

This script builds the RAG index from the processed documents in the rag_ready directory.
It automatically uses cleaned data when available, falling back to original data if not.
"""

import sys
import logging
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


def load_documents_from_directory(input_directory: Path) -> list:
    """
    Load documents from a directory, automatically detecting the format.
    
    Args:
        input_directory: Directory containing documents
        
    Returns:
        List of document dictionaries
    """
    documents = []
    
    # First, try to find cleaned RAG-ready JSON files
    cleaned_files = list(input_directory.glob("*_RAG_READY.json"))
    
    if cleaned_files:
        logger.info(f"Found {len(cleaned_files)} cleaned RAG-ready JSON files")
        
        for file_path in cleaned_files:
            try:
                import json
                with open(file_path, 'r', encoding='utf-8') as f:
                    rag_data = json.load(f)
                
                # Extract document name
                doc_name = file_path.stem.replace('_RAG_READY', '')
                
                # Create document entry from cleaned data
                document = {
                    'id': doc_name,
                    'text': rag_data.get('text', ''),
                    'metadata': rag_data.get('metadata', {}),
                    'chunks': rag_data.get('chunks', []),
                    'source_file': str(file_path),
                    'data_type': 'cleaned'
                }
                
                documents.append(document)
                logger.debug(f"Loaded cleaned document: {doc_name}")
                
            except Exception as e:
                logger.error(f"Failed to load cleaned document {file_path.name}: {e}")
                continue
    
    # If no cleaned files found, fall back to original RAG-ready files
    if not documents:
        logger.info("No cleaned RAG-ready files found, falling back to original files")
        
        # Find all RAG-ready files (txt files)
        rag_files = list(input_directory.glob("*_RAG_READY.txt"))
        logger.info(f"Found {len(rag_files)} original RAG-ready files")
        
        for file_path in rag_files:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    text = f.read()
                
                # Extract document name
                doc_name = file_path.stem.replace('_RAG_READY', '')
                
                # Create document entry from original data
                document = {
                    'id': doc_name,
                    'text': text,
                    'metadata': {
                        'source_file': str(file_path),
                        'document_name': doc_name
                    },
                    'source_file': str(file_path),
                    'data_type': 'original'
                }
                
                documents.append(document)
                logger.debug(f"Loaded original document: {doc_name}")
                
            except Exception as e:
                logger.error(f"Failed to load original document {file_path.name}: {e}")
                continue
    
    logger.info(f"Loaded {len(documents)} documents total")
    return documents


def main():
    """Build the RAG index from RAG-ready documents."""
    try:
        print("🚀 Building RAG Index from RAG-ready documents...")
        
        # Initialize RAG pipeline
        rag_pipeline = RAGPipeline()
        
        # Try cleaned data first, then fall back to original data
        input_directories = [
            Path("../Process-Books/data/cleaned_rag_ready/"),
            Path("../Process-Books/data/rag_ready/")
        ]
        
        documents = []
        data_source = None
        
        for input_directory in input_directories:
            if input_directory.exists():
                print(f"📚 Loading documents from: {input_directory}")
                documents = load_documents_from_directory(input_directory)
                
                if documents:
                    data_source = input_directory
                    data_type = documents[0].get('data_type', 'unknown')
                    print(f"✅ Loaded {len(documents)} documents from {data_type} data")
                    break
                else:
                    print(f"⚠️ No documents found in {input_directory}")
            else:
                print(f"⚠️ Directory not found: {input_directory}")
        
        if not documents:
            print("❌ No documents found in any RAG-ready directory")
            print("💡 Please run the document processing pipeline first:")
            print("   cd ../Process-Books")
            print("   python src/main.py")
            return
        
        # Show document statistics
        total_chunks = sum(len(doc.get('chunks', [])) for doc in documents)
        data_type = documents[0].get('data_type', 'unknown')
        
        print(f"📊 Document Statistics:")
        print(f"   Data source: {data_source}")
        print(f"   Data type: {data_type}")
        print(f"   Total documents: {len(documents)}")
        print(f"   Total chunks: {total_chunks}")
        
        if data_type == 'cleaned':
            avg_quality = sum(doc.get('metadata', {}).get('avg_quality_score', 0) for doc in documents) / len(documents)
            print(f"   Average quality score: {avg_quality:.3f}")
        
        # Build the index
        print("🔨 Building RAG index...")
        
        # Process documents through the RAG pipeline
        rag_pipeline.process_documents(documents)
        
        # Save the index
        rag_pipeline.save_vector_store()
        rag_pipeline.save_bm25_index()
        
        # Get statistics
        stats = rag_pipeline.get_document_stats()
        
        print("\n🎉 RAG Index built successfully!")
        print(f"📊 Statistics:")
        print(f"   Total Documents: {stats.get('total_documents', 0)}")
        print(f"   Total Chunks: {stats.get('total_chunks', 0)}")
        print(f"   Index Size: {stats.get('index_size_mb', 0):.2f} MB")
        print(f"   Data Quality: {data_type.upper()}")
        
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
        
        print("\n🎯 Your RAG index is ready!")
        print("You can now use it with your GGUF model:")
        print("   python query_with_gguf.py")
        
        # Show data quality information
        if data_type == 'cleaned':
            print(f"\n📈 Using optimized data:")
            print(f"   ✅ Text cleaned and formatted")
            print(f"   ✅ Quality-scored chunks")
            print(f"   ✅ Metadata preserved")
            print(f"   ✅ Ready for optimal RAG performance")
        else:
            print(f"\n📈 Using original data:")
            print(f"   ⚠️ Consider running with RAG cleaning enabled for better quality")
            print(f"   💡 Use: python src/main.py (RAG cleaning is enabled by default)")
        
    except Exception as e:
        print(f"❌ Error building RAG index: {e}")
        logger.error(f"Error in main: {e}")


if __name__ == "__main__":
    main()
