"""
Interactive query interface for RAG system.

This script provides a simple command-line interface for querying the RAG system.
"""

import sys
import logging
from pathlib import Path

# Add the src directory to the path
sys.path.append(str(Path(__file__).parent / 'src'))

from rag_pipeline import RAGPipeline

# Setup logging
logging.basicConfig(
    level=logging.WARNING,  # Reduce logging noise for interactive use
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def print_results(results):
    """Print search results in a formatted way."""
    print(f"\nFound {results['total_results']} results for query: '{results['query']}'")
    print("=" * 80)
    
    for i, result in enumerate(results['results'], 1):
        print(f"\n{i}. Document: {result['document_id']}")
        print(f"   Score: {result['score']:.3f}")
        print(f"   Text: {result['text'][:200]}...")
        print("-" * 40)


def main():
    """Main interactive query function."""
    try:
        # Initialize RAG pipeline
        print("Loading RAG system...")
        rag_pipeline = RAGPipeline()
        
        # Try to load existing index
        try:
            rag_pipeline.load_vector_store()
            print("Loaded existing RAG index.")
        except Exception as e:
            print(f"Could not load existing index: {e}")
            print("Please run test_rag_build.py first to build the index.")
            return
        
        # Get statistics
        stats = rag_pipeline.get_document_stats()
        print(f"Index contains {stats.get('total_documents', 0)} documents")
        
        print("\nRAG Query Interface")
        print("Type 'quit' or 'exit' to stop")
        print("Type 'stats' to see index statistics")
        print("=" * 50)
        
        while True:
            try:
                # Get query from user
                query = input("\nEnter your query: ").strip()
                
                if query.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break
                
                if query.lower() == 'stats':
                    stats = rag_pipeline.get_document_stats()
                    print(f"\nIndex Statistics:")
                    for key, value in stats.items():
                        print(f"  {key}: {value}")
                    continue
                
                if not query:
                    print("Please enter a query.")
                    continue
                
                # Get number of results
                try:
                    top_k = input("Number of results (default 5): ").strip()
                    top_k = int(top_k) if top_k else 5
                except ValueError:
                    top_k = 5
                
                # Perform search
                print(f"\nSearching for: '{query}'...")
                results = rag_pipeline.query(query, top_k=top_k)
                
                # Display results
                print_results(results)
                
            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")
                continue
    
    except Exception as e:
        logger.error(f"Error initializing RAG system: {e}")
        print(f"Error: {e}")


if __name__ == "__main__":
    main()




