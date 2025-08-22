#!/usr/bin/env python3
"""
Clean RAG Data Script

This script cleans and optimizes the enhanced chunks to create truly RAG-ready documents.
It addresses the issues with poor text quality, formatting artifacts, and creates optimized
chunks for better RAG performance.
"""

import sys
import logging
import argparse
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from rag_data_cleaner import RAGDataCleaner

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('rag_data_cleaning.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


def main():
    """Main function to clean RAG data."""
    parser = argparse.ArgumentParser(description="Clean and optimize RAG data")
    parser.add_argument("--enhanced-dir", type=str, 
                       default="../Process-Books/data/enhanced",
                       help="Directory containing enhanced documents")
    parser.add_argument("--output-dir", type=str,
                       default="../Process-Books/data/cleaned_rag_ready",
                       help="Output directory for cleaned RAG-ready documents")
    parser.add_argument("--min-chunk-length", type=int, default=50,
                       help="Minimum chunk length in characters")
    parser.add_argument("--max-chunk-length", type=int, default=2000,
                       help="Maximum chunk length in characters")
    parser.add_argument("--min-word-count", type=int, default=10,
                       help="Minimum word count per chunk")
    parser.add_argument("--min-quality-score", type=float, default=0.3,
                       help="Minimum quality score for chunks")
    
    args = parser.parse_args()
    
    # Convert to Path objects
    enhanced_dir = Path(args.enhanced_dir)
    output_dir = Path(args.output_dir)
    
    # Validate input directory
    if not enhanced_dir.exists():
        logger.error(f"Enhanced directory not found: {enhanced_dir}")
        return False
    
    # Create configuration
    config = {
        'min_chunk_length': args.min_chunk_length,
        'max_chunk_length': args.max_chunk_length,
        'min_word_count': args.min_word_count,
        'min_quality_score': args.min_quality_score
    }
    
    logger.info("🚀 Starting RAG Data Cleaning Process")
    logger.info("=" * 60)
    logger.info(f"Enhanced directory: {enhanced_dir}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Configuration: {config}")
    
    try:
        # Initialize cleaner
        cleaner = RAGDataCleaner(config)
        
        # Process all enhanced documents
        summary = cleaner.process_all_enhanced_documents(enhanced_dir, output_dir)
        
        # Print summary
        print("\n" + "=" * 60)
        print("🎉 RAG DATA CLEANING COMPLETE!")
        print("=" * 60)
        print(f"📊 Summary:")
        print(f"   Documents processed: {summary['total_documents_processed']}")
        print(f"   Total chunks processed: {summary['total_chunks_processed']}")
        print(f"   Cleaned chunks: {summary['total_cleaned_chunks']}")
        print(f"   Cleaning efficiency: {summary['cleaning_efficiency']:.2%}")
        print(f"   Output directory: {output_dir}")
        
        # Show top documents by quality
        print(f"\n🏆 Top 5 Documents by Average Quality Score:")
        documents = summary['documents']
        sorted_docs = sorted(documents.items(), 
                           key=lambda x: x[1]['avg_quality_score'], 
                           reverse=True)[:5]
        
        for i, (doc_name, stats) in enumerate(sorted_docs, 1):
            print(f"   {i}. {doc_name}: {stats['avg_quality_score']:.3f} "
                  f"({stats['cleaned_chunks']} chunks)")
        
        print(f"\n📁 Next steps:")
        print(f"   1. Review the cleaned documents in: {output_dir}")
        print(f"   2. Rebuild your RAG index with the cleaned data")
        print(f"   3. Test the improved RAG system")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Error during RAG data cleaning: {e}")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)


