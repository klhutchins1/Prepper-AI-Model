#!/usr/bin/env python3
"""
Interactive Query Interface with Re-ranking for RAG Pipeline.

This script provides an interactive command-line interface for querying the RAG system
with support for dense, BM25, hybrid, and re-ranked retrieval methods.
"""

import sys
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from rag_pipeline import RAGPipeline
from reranking import RerankResult

def print_header():
    """Print the application header."""
    print("🔍 RAG Pipeline Interactive Query Interface with Re-ranking")
    print("=" * 65)
    print("Available retrieval methods:")
    print("  • dense   - Dense retrieval using FAISS + sentence transformers")
    print("  • bm25    - Sparse retrieval using BM25")
    print("  • hybrid  - Combined dense + sparse retrieval")
    print("  • rerank  - Re-ranked results using cross-encoder")
    print("=" * 65)

def print_result(result, method_name, show_content=True):
    """Print a search result in a formatted way."""
    if hasattr(result, 'rerank_score'):
        # Re-ranked result
        print(f"  🏆 Score: {result.rerank_score:.4f} (Original: {result.original_score:.4f})")
        print(f"  📄 Rank: {result.rank}")
        print(f"  🆔 Document ID: {result.document_id}")
        if show_content:
            content = result.content[:200] + "..." if len(result.content) > 200 else result.content
            print(f"  📝 Content: {content}")
    else:
        # Regular search result
        score = getattr(result, 'score', getattr(result, 'similarity', 0.0))
        print(f"  🏆 Score: {score:.4f}")
        print(f"  📄 Rank: {getattr(result, 'rank', 'N/A')}")
        print(f"  🆔 Document ID: {getattr(result, 'document_id', getattr(result, 'id', 'N/A'))}")
        if show_content:
            content = getattr(result, 'content', getattr(result, 'text', ''))
            content = content[:200] + "..." if len(content) > 200 else content
            print(f"  📝 Content: {content}")
    print()

def search_with_method(rag, query, method, top_k=5):
    """Perform search with the specified method."""
    start_time = time.time()
    
    if method == 'dense':
        results = rag.search(query, top_k=top_k)
    elif method == 'bm25':
        results = rag.search_bm25(query, top_k=top_k)
    elif method == 'hybrid':
        results = rag.search_hybrid(query, top_k=top_k)
    elif method == 'rerank':
        results = rag.search_rerank(query, top_k=top_k, base_method='hybrid')
    else:
        print(f"❌ Unknown method: {method}")
        return None
    
    search_time = time.time() - start_time
    
    return results, search_time

def compare_methods(rag, query, top_k=5):
    """Compare all retrieval methods for a given query."""
    print(f"\n🔍 Comparing all methods for query: '{query}'")
    print("=" * 60)
    
    methods = ['dense', 'bm25', 'hybrid', 'rerank']
    results_dict = {}
    
    for method in methods:
        print(f"\n📍 {method.upper()} Retrieval:")
        print("-" * 30)
        
        results, search_time = search_with_method(rag, query, method, top_k)
        
        if results:
            results_dict[method] = results
            print(f"  ⏱️  Time: {search_time:.3f}s")
            print(f"  📄 Results: {len(results)}")
            
            # Show top result
            if hasattr(results[0], 'rerank_score'):
                print(f"  🏆 Top Score: {results[0].rerank_score:.4f}")
                print(f"  📈 Original Score: {results[0].original_score:.4f}")
            else:
                score = getattr(results[0], 'score', getattr(results[0], 'similarity', 0.0))
                print(f"  🏆 Top Score: {score:.4f}")
            
            # Show top result content
            if hasattr(results[0], 'content'):
                content = results[0].content
            else:
                content = getattr(results[0], 'text', '')
            
            content_preview = content[:100] + "..." if len(content) > 100 else content
            print(f"  📝 Top Result: {content_preview}")
        else:
            print(f"  ❌ No results")
    
    # Summary comparison
    if results_dict:
        print(f"\n📊 Summary Comparison:")
        print(f"  {'Method':<10} {'Top Score':<12} {'Results':<10} {'Time':<8}")
        print(f"  {'-' * 45}")
        
        for method in methods:
            if method in results_dict:
                results = results_dict[method]
                if hasattr(results[0], 'rerank_score'):
                    top_score = results[0].rerank_score
                else:
                    top_score = getattr(results[0], 'score', getattr(results[0], 'similarity', 0.0))
                
                # Re-calculate time for comparison
                _, search_time = search_with_method(rag, query, method, top_k)
                print(f"  {method.upper():<10} {top_score:<12.4f} {len(results):<10} {search_time:<8.3f}s")

def show_system_stats(rag):
    """Display system statistics."""
    print("\n📊 System Statistics:")
    print("=" * 30)
    
    stats = rag.get_document_stats()
    
    print(f"  📄 Documents: {stats.get('num_documents', 'N/A')}")
    print(f"  📏 Embedding Dimension: {stats.get('embedding_dimension', 'N/A')}")
    
    # BM25 stats
    bm25_stats = stats.get('bm25', {})
    print(f"  🔍 BM25 Vocabulary: {bm25_stats.get('vocabulary_size', 'N/A')}")
    print(f"  📊 BM25 Documents: {bm25_stats.get('num_documents', 'N/A')}")
    
    # Hybrid stats
    hybrid_stats = stats.get('hybrid', {})
    print(f"  🔗 Hybrid Fusion Method: {hybrid_stats.get('fusion_method', 'N/A')}")
    print(f"  ⚖️  Dense Weight: {hybrid_stats.get('dense_weight', 'N/A')}")
    print(f"  ⚖️  Sparse Weight: {hybrid_stats.get('sparse_weight', 'N/A')}")
    
    # Re-ranking stats
    rerank_stats = stats.get('reranking', {})
    print(f"  🎯 Re-ranking Enabled: {rerank_stats.get('enabled', 'N/A')}")
    print(f"  🧠 Re-ranking Model: {rerank_stats.get('model_name', 'N/A')}")
    print(f"  📊 Top-k Before Re-rank: {rerank_stats.get('top_k_before_rerank', 'N/A')}")
    print(f"  📊 Top-k After Re-rank: {rerank_stats.get('top_k_after_rerank', 'N/A')}")
    
    # Cache stats
    cache_stats = stats.get('caching', {})
    print(f"  💾 Cache Enabled: {cache_stats.get('enabled', 'N/A')}")
    print(f"  📊 Cache Hits: {cache_stats.get('hits', 0)}")
    print(f"  📊 Cache Misses: {cache_stats.get('misses', 0)}")
    print(f"  📊 Cache Size: {cache_stats.get('size', 0)}")
    
    if cache_stats.get('hits', 0) > 0:
        hit_rate = cache_stats['hits'] / (cache_stats['hits'] + cache_stats['misses']) * 100
        print(f"  📈 Cache Hit Rate: {hit_rate:.1f}%")

def show_menu():
    """Show the main menu options."""
    print("\n📋 Available Commands:")
    print("  1. Search with specific method")
    print("  2. Compare all methods")
    print("  3. Show system statistics")
    print("  4. Clear cache")
    print("  5. Exit")
    print()

def main():
    """Main interactive loop."""
    print_header()
    
    # Initialize RAG pipeline
    print("\n🚀 Initializing RAG Pipeline...")
    try:
        rag = RAGPipeline()
        print("✅ RAG Pipeline initialized successfully")
    except Exception as e:
        print(f"❌ Failed to initialize RAG Pipeline: {e}")
        return
    
    # Load existing indices
    print("\n📂 Loading existing indices...")
    try:
        rag.load_vector_store()
        rag.load_bm25_index()
        print("✅ Indices loaded successfully")
    except Exception as e:
        print(f"❌ Failed to load indices: {e}")
        print("   Please run test_rag_build.py first to build the indices")
        return
    
    print("\n🎉 Ready for queries!")
    
    while True:
        show_menu()
        
        try:
            choice = input("Enter your choice (1-5): ").strip()
            
            if choice == '1':
                # Search with specific method
                print("\n🔍 Search with Specific Method")
                print("-" * 35)
                
                query = input("Enter your query: ").strip()
                if not query:
                    print("❌ Query cannot be empty")
                    continue
                
                print("\nAvailable methods: dense, bm25, hybrid, rerank")
                method = input("Enter method: ").strip().lower()
                if method not in ['dense', 'bm25', 'hybrid', 'rerank']:
                    print("❌ Invalid method. Using 'hybrid'")
                    method = 'hybrid'
                
                try:
                    top_k = int(input("Enter number of results (default 5): ").strip() or "5")
                except ValueError:
                    top_k = 5
                
                print(f"\n🔍 Searching with {method.upper()} method...")
                results, search_time = search_with_method(rag, query, method, top_k)
                
                if results:
                    print(f"\n✅ Found {len(results)} results in {search_time:.3f}s")
                    print("=" * 50)
                    
                    for i, result in enumerate(results, 1):
                        print(f"\n📄 Result {i}:")
                        print_result(result, method, show_content=True)
                else:
                    print("❌ No results found")
            
            elif choice == '2':
                # Compare all methods
                print("\n🔍 Compare All Methods")
                print("-" * 25)
                
                query = input("Enter your query: ").strip()
                if not query:
                    print("❌ Query cannot be empty")
                    continue
                
                try:
                    top_k = int(input("Enter number of results (default 5): ").strip() or "5")
                except ValueError:
                    top_k = 5
                
                compare_methods(rag, query, top_k)
            
            elif choice == '3':
                # Show system statistics
                show_system_stats(rag)
            
            elif choice == '4':
                # Clear cache
                print("\n🗑️  Cache Management")
                print("-" * 20)
                print("1. Clear all cache")
                print("2. Clear embeddings cache")
                print("3. Clear search results cache")
                print("4. Clear query cache")
                
                cache_choice = input("Enter choice (1-4): ").strip()
                
                if cache_choice == '1':
                    rag.clear_cache()
                    print("✅ All cache cleared")
                elif cache_choice == '2':
                    rag.clear_cache('embeddings')
                    print("✅ Embeddings cache cleared")
                elif cache_choice == '3':
                    rag.clear_cache('search_results')
                    print("✅ Search results cache cleared")
                elif cache_choice == '4':
                    rag.clear_query_cache()
                    print("✅ Query cache cleared")
                else:
                    print("❌ Invalid choice")
            
            elif choice == '5':
                # Exit
                print("\n👋 Goodbye!")
                break
            
            else:
                print("❌ Invalid choice. Please enter 1-5.")
        
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()




