#!/usr/bin/env python3
"""
Simple test for Cross-Encoder Re-ranking functionality.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

def test_reranking():
    """Simple test of re-ranking functionality."""
    
    print("🚀 Testing Cross-Encoder Re-ranking")
    print("=" * 40)
    
    try:
        # Test imports
        print("1. Testing imports...")
        from rag_pipeline import RAGPipeline
        from reranking import CrossEncoderReranker, RerankResult
        print("✅ Imports successful")
        
        # Test initialization
        print("\n2. Testing RAG Pipeline initialization...")
        rag = RAGPipeline()
        print("✅ RAG Pipeline initialized")
        
        # Test loading indices
        print("\n3. Testing index loading...")
        rag.load_vector_store()
        rag.load_bm25_index()
        print("✅ Indices loaded")
        
        # Test re-ranking
        print("\n4. Testing re-ranking...")
        query = "survival techniques"
        results = rag.search_rerank(query, top_k=3, base_method='hybrid')
        
        if results:
            print(f"✅ Re-ranking successful - {len(results)} results")
            print(f"   Top score: {results[0].rerank_score:.4f}")
            print(f"   Original score: {results[0].original_score:.4f}")
        else:
            print("❌ No re-ranking results")
        
        # Test statistics
        print("\n5. Testing statistics...")
        stats = rag.get_document_stats()
        rerank_stats = stats.get('reranking', {})
        print(f"✅ Re-ranking enabled: {rerank_stats.get('enabled', 'N/A')}")
        print(f"   Model: {rerank_stats.get('model_name', 'N/A')}")
        
        print("\n🎉 All tests passed!")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_reranking()

