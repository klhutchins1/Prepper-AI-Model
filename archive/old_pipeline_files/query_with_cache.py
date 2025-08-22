#!/usr/bin/env python3
"""
Enhanced Query Interface with Cache Information.

This script provides an interactive interface for querying the RAG system
with detailed cache information and performance metrics.
"""

import sys
import time
import json
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from rag_pipeline import RAGPipeline


def print_cache_stats(pipeline):
    """Print current cache statistics."""
    stats = pipeline.get_cache_stats()
    
    if not stats.get('enabled', False):
        print("❌ Caching is disabled")
        return
    
    print("\n📊 Cache Statistics:")
    print(f"  Embeddings: {stats['embeddings_cache']['entries']} entries "
          f"({stats['embeddings_cache']['size_bytes']} bytes)")
    print(f"  Search Results: {stats['search_cache']['entries']} entries "
          f"({stats['search_cache']['size_bytes']} bytes)")
    print(f"  Hit Rate: {stats['performance']['hit_rate_percent']}%")
    print(f"  Total Hits: {stats['performance']['hits']}")
    print(f"  Total Misses: {stats['performance']['misses']}")
    print(f"  Evictions: {stats['performance']['evictions']}")
    print(f"  Compressions: {stats['performance']['compressions']}")


def search_with_timing(pipeline, query, method='dense', top_k=5):
    """Perform search with timing and cache information."""
    print(f"\n🔍 Searching with {method.upper()} method...")
    
    start_time = time.time()
    
    if method == 'dense':
        results = pipeline.search(query, top_k=top_k)
    elif method == 'bm25':
        results = pipeline.search_bm25(query, top_k=top_k)
    elif method == 'hybrid':
        results = pipeline.search_hybrid(query, top_k=top_k)
    else:
        print(f"❌ Unknown method: {method}")
        return None
    
    search_time = time.time() - start_time
    
    print(f"⏱️  Search completed in {search_time:.3f} seconds")
    print(f"📄 Found {len(results)} results")
    
    return results, search_time


def display_results(results, method):
    """Display search results in a formatted way."""
    if not results:
        print("❌ No results found")
        return
    
    print(f"\n📋 {method.upper()} Search Results:")
    print("-" * 60)
    
    for i, result in enumerate(results, 1):
        print(f"\n{i}. Score: {result.score:.4f}")
        print(f"   Document: {result.metadata.get('document_id', 'Unknown')}")
        print(f"   Chunk ID: {result.chunk_id}")
        
        # Truncate text for display
        text = result.text
        if len(text) > 200:
            text = text[:200] + "..."
        
        print(f"   Text: {text}")
        print("-" * 40)


def interactive_query():
    """Interactive query interface."""
    print("🚀 Enhanced RAG Query Interface with Cache Information")
    print("=" * 70)
    
    # Initialize pipeline
    print("📦 Initializing RAG Pipeline...")
    try:
        pipeline = RAGPipeline()
        print("✅ Pipeline initialized successfully")
    except Exception as e:
        print(f"❌ Failed to initialize pipeline: {e}")
        return
    
    # Show initial cache stats
    print_cache_stats(pipeline)
    
    # Show available methods
    methods = ['dense', 'bm25', 'hybrid']
    
    while True:
        print("\n" + "=" * 70)
        print("Options:")
        print("1. Search documents")
        print("2. Show cache statistics")
        print("3. Clear cache")
        print("4. Compare search methods")
        print("5. Show system statistics")
        print("6. Exit")
        
        choice = input("\nEnter your choice (1-6): ").strip()
        
        if choice == '1':
            # Search documents
            query = input("\nEnter your search query: ").strip()
            if not query:
                print("❌ Query cannot be empty")
                continue
            
            print(f"\nAvailable methods: {', '.join(methods)}")
            method = input("Enter search method (default: dense): ").strip().lower()
            if not method or method not in methods:
                method = 'dense'
            
            try:
                top_k = int(input("Enter number of results (default: 5): ").strip() or "5")
            except ValueError:
                top_k = 5
            
            # Perform search
            result_data = search_with_timing(pipeline, query, method, top_k)
            if result_data:
                results, search_time = result_data
                display_results(results, method)
                
                # Show updated cache stats
                print_cache_stats(pipeline)
        
        elif choice == '2':
            # Show cache statistics
            print_cache_stats(pipeline)
        
        elif choice == '3':
            # Clear cache
            print("\n🧹 Cache Clearing Options:")
            print("1. Clear all caches")
            print("2. Clear embeddings cache only")
            print("3. Clear search cache only")
            print("4. Clear specific method cache")
            
            clear_choice = input("Enter choice (1-4): ").strip()
            
            if clear_choice == '1':
                pipeline.clear_cache()
                print("✅ All caches cleared")
            elif clear_choice == '2':
                pipeline.clear_cache('embeddings')
                print("✅ Embeddings cache cleared")
            elif clear_choice == '3':
                pipeline.clear_cache('search')
                print("✅ Search cache cleared")
            elif clear_choice == '4':
                method = input("Enter method to clear (dense/bm25/hybrid): ").strip().lower()
                if method in methods:
                    pipeline.clear_query_cache(method)
                    print(f"✅ {method} cache cleared")
                else:
                    print("❌ Invalid method")
            else:
                print("❌ Invalid choice")
        
        elif choice == '4':
            # Compare search methods
            query = input("\nEnter query for method comparison: ").strip()
            if not query:
                print("❌ Query cannot be empty")
                continue
            
            print(f"\n🔬 Comparing search methods for: '{query}'")
            print("-" * 60)
            
            comparison_results = {}
            
            for method in methods:
                print(f"\nTesting {method.upper()} method...")
                result_data = search_with_timing(pipeline, query, method, 5)
                if result_data:
                    results, search_time = result_data
                    comparison_results[method] = {
                        'results': len(results),
                        'time': search_time,
                        'avg_score': sum(r.score for r in results) / len(results) if results else 0
                    }
            
            # Display comparison
            print(f"\n📊 Method Comparison Results:")
            print("-" * 60)
            print(f"{'Method':<10} {'Results':<8} {'Time (s)':<10} {'Avg Score':<10}")
            print("-" * 60)
            
            for method, data in comparison_results.items():
                print(f"{method.upper():<10} {data['results']:<8} {data['time']:<10.3f} {data['avg_score']:<10.4f}")
        
        elif choice == '5':
            # Show system statistics
            print("\n📈 System Statistics:")
            print("-" * 40)
            
            stats = pipeline.get_document_stats()
            
            print(f"Vector Store:")
            print(f"  Documents: {stats.get('vectorstore', {}).get('num_documents', 0)}")
            print(f"  Embedding Dimension: {stats.get('embedding_dimension', 'Unknown')}")
            
            print(f"\nBM25 Index:")
            bm25_stats = stats.get('bm25', {})
            print(f"  Documents: {bm25_stats.get('num_documents', 0)}")
            print(f"  Vocabulary Size: {bm25_stats.get('vocabulary_size', 0)}")
            
            print(f"\nHybrid System:")
            hybrid_stats = stats.get('hybrid', {})
            print(f"  Dense Weight: {hybrid_stats.get('dense_weight', 0.7)}")
            print(f"  Sparse Weight: {hybrid_stats.get('sparse_weight', 0.3)}")
            print(f"  Fusion Method: {hybrid_stats.get('fusion_method', 'weighted_sum')}")
            
            print_cache_stats(pipeline)
        
        elif choice == '6':
            print("👋 Goodbye!")
            break
        
        else:
            print("❌ Invalid choice. Please enter 1-6.")


if __name__ == "__main__":
    try:
        interactive_query()
    except KeyboardInterrupt:
        print("\n\n👋 Interrupted by user. Goodbye!")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()




