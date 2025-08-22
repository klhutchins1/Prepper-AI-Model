#!/usr/bin/env python3
"""
Interactive Hybrid Query Interface.

This script provides an interactive interface to test and compare
dense, BM25, and hybrid retrieval methods.
"""

import sys
from pathlib import Path

# Add the src directory to the path
sys.path.append(str(Path(__file__).parent / 'src'))

from rag_pipeline import RAGPipeline
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)

def print_header():
    """Print the application header."""
    print("=" * 80)
    print("           HYBRID RAG RETRIEVAL SYSTEM")
    print("=" * 80)
    print("This interface allows you to compare three retrieval methods:")
    print("1. Dense Retrieval (FAISS + Sentence Transformers)")
    print("2. Sparse Retrieval (BM25)")
    print("3. Hybrid Retrieval (Combined)")
    print("=" * 80)

def print_stats(rag):
    """Print system statistics."""
    stats = rag.get_document_stats()
    
    print("\n📊 SYSTEM STATISTICS:")
    print("-" * 40)
    print(f"Vector Store Documents: {stats.get('num_documents', 0)}")
    print(f"Embedding Dimension: {stats.get('embedding_dimension', 0)}")
    
    bm25_stats = stats.get('bm25', {})
    print(f"BM25 Documents: {bm25_stats.get('num_documents', 0)}")
    print(f"BM25 Vocabulary: {bm25_stats.get('vocabulary_size', 0)}")
    
    hybrid_config = stats.get('hybrid', {}).get('hybrid_config', {})
    print(f"Hybrid Weights: Dense={hybrid_config.get('dense_weight', 0)}, Sparse={hybrid_config.get('sparse_weight', 0)}")
    print(f"Fusion Method: {hybrid_config.get('fusion_method', 'unknown')}")

def print_results(method_name, results, max_text_length=150):
    """Print search results in a formatted way."""
    print(f"\n🔍 {method_name.upper()} RESULTS:")
    print("-" * 40)
    
    if not results:
        print("No results found.")
        return
    
    for i, result in enumerate(results, 1):
        # Extract score based on result type
        if hasattr(result, 'combined_score'):
            # Hybrid result
            score = result.combined_score
            dense_score = result.dense_score
            sparse_score = result.sparse_score
            method = result.retrieval_method
            print(f"{i}. Combined Score: {score:.3f} (Dense: {dense_score:.3f}, Sparse: {sparse_score:.3f})")
            print(f"   Method: {method.upper()}")
        else:
            # Dense or BM25 result
            score = result.score
            print(f"{i}. Score: {score:.3f}")
        
        # Get document info
        doc_id = result.metadata.get('document_id', 'unknown')
        text = result.text[:max_text_length] + "..." if len(result.text) > max_text_length else result.text
        
        print(f"   Document: {doc_id}")
        print(f"   Text: {text}")
        print()

def interactive_query():
    """Main interactive query loop."""
    print_header()
    
    # Initialize RAG pipeline
    print("\n🚀 Initializing RAG Pipeline...")
    try:
        rag = RAGPipeline()
        
        # Check if we have existing indices
        vector_store_path = Path(rag.config['vectorstore']['persist_directory'])
        bm25_path = vector_store_path / 'bm25_index.json'
        
        if vector_store_path.exists() and bm25_path.exists():
            print("📂 Loading existing indices...")
            rag.load_vector_store()
            rag.load_bm25_index()
        else:
            print("🔨 Building new indices from test documents...")
            rag.build_index()
        
        print("✅ RAG Pipeline ready!")
        
    except Exception as e:
        print(f"❌ Error initializing RAG pipeline: {e}")
        return
    
    # Print statistics
    print_stats(rag)
    
    # Main query loop
    while True:
        print("\n" + "=" * 80)
        print("QUERY OPTIONS:")
        print("1. Enter a search query")
        print("2. Show system statistics")
        print("3. Change hybrid weights")
        print("4. Change fusion method")
        print("5. Exit")
        print("=" * 80)
        
        choice = input("\nEnter your choice (1-5): ").strip()
        
        if choice == '1':
            # Search query
            query = input("\n🔍 Enter your search query: ").strip()
            if not query:
                print("❌ Query cannot be empty.")
                continue
            
            top_k = input("📊 Number of results (default 5): ").strip()
            top_k = int(top_k) if top_k.isdigit() else 5
            
            print(f"\n🔍 Searching for: '{query}' (top {top_k} results)")
            print("⏳ Please wait...")
            
            try:
                # Perform all three types of searches
                dense_results = rag.search(query, top_k=top_k)
                bm25_results = rag.search_bm25(query, top_k=top_k)
                hybrid_results = rag.search_hybrid(query, top_k=top_k)
                
                # Print results
                print_results("Dense Retrieval", dense_results)
                print_results("BM25 Sparse Retrieval", bm25_results)
                print_results("Hybrid Retrieval", hybrid_results)
                
            except Exception as e:
                print(f"❌ Error during search: {e}")
        
        elif choice == '2':
            # Show statistics
            print_stats(rag)
        
        elif choice == '3':
            # Change hybrid weights
            print("\n⚖️  HYBRID WEIGHTS CONFIGURATION:")
            print("Current weights:")
            hybrid_config = rag.config.get('hybrid', {})
            current_dense = hybrid_config.get('dense_weight', 0.7)
            current_sparse = hybrid_config.get('sparse_weight', 0.3)
            print(f"  Dense: {current_dense}")
            print(f"  Sparse: {current_sparse}")
            
            try:
                new_dense = float(input(f"\nEnter new dense weight (0.0-1.0, current: {current_dense}): "))
                new_sparse = float(input(f"Enter new sparse weight (0.0-1.0, current: {current_sparse}): "))
                
                if 0 <= new_dense <= 1 and 0 <= new_sparse <= 1:
                    rag.hybrid_retriever.update_weights(new_dense, new_sparse)
                    print("✅ Weights updated successfully!")
                else:
                    print("❌ Weights must be between 0.0 and 1.0.")
            except ValueError:
                print("❌ Invalid input. Please enter numeric values.")
        
        elif choice == '4':
            # Change fusion method
            print("\n🔄 FUSION METHOD CONFIGURATION:")
            print("Available methods:")
            print("1. weighted_sum - Weighted combination of normalized scores")
            print("2. reciprocal_rank - Reciprocal rank fusion")
            print("3. rrf - Reciprocal rank fusion (alias)")
            
            current_method = rag.config.get('hybrid', {}).get('fusion_method', 'weighted_sum')
            print(f"\nCurrent method: {current_method}")
            
            method_choice = input("Enter method number (1-3): ").strip()
            
            method_map = {
                '1': 'weighted_sum',
                '2': 'reciprocal_rank',
                '3': 'rrf'
            }
            
            if method_choice in method_map:
                new_method = method_map[method_choice]
                rag.hybrid_retriever.set_fusion_method(new_method)
                print(f"✅ Fusion method updated to: {new_method}")
            else:
                print("❌ Invalid choice.")
        
        elif choice == '5':
            # Exit
            print("\n👋 Goodbye!")
            break
        
        else:
            print("❌ Invalid choice. Please enter 1-5.")

if __name__ == "__main__":
    try:
        interactive_query()
    except KeyboardInterrupt:
        print("\n\n👋 Interrupted by user. Goodbye!")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()




