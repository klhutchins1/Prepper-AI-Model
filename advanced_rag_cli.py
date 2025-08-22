#!/usr/bin/env python3
"""
Advanced Optimized RAG CLI
=========================

Main entry point for querying the RAG system with optimized configuration.
This is the primary interface for querying your documents.

Usage:
    python advanced_rag_cli.py "your question here"
"""

import sys
import json
from pathlib import Path

# Add core to path
sys.path.append(str(Path(__file__).parent))

from tuning.gguf_model_integration import GGUFModelManager

def advanced_optimized_rag_query(query: str):
    """Run an advanced optimized RAG query with the best configuration."""
    
    # Load the best model
    model_manager = GGUFModelManager()
    model_name = "magistral-small"  # Best model from comparison
    
    print(f"Loading best model: {model_name}")
    if not model_manager.load_model(model_name):
        print(f"Failed to load {model_name}")
        return None
    
    try:
        # Load RAG pipeline
        print(f"Loading RAG pipeline...")
        sys.path.append(str(Path(__file__).parent / "RAG-Pipeline" / "src"))
        from rag_pipeline_updated import RAGPipeline
        
        rag_pipeline = RAGPipeline()
        if not rag_pipeline.initialize():
            print("Failed to initialize RAG pipeline")
            return None
        
        print(f"RAG pipeline loaded successfully")
        
        # Get RAG results with advanced optimized settings
        rag_results = rag_pipeline.query(query, top_k=12)  # Using sparse-focused top_k
        formatted_results = rag_results.get('results', [])
        
        if formatted_results:
            # Load config to get the optimized prompt template
            config_path = Path("core/config/rag_config.json")
            with open(config_path, 'r') as f:
                config = json.load(f)
            
            # Use the optimized prompt template from config
            context = "\n\n".join([r.get('content', '') for r in formatted_results[:3]])
            prompt_template = config.get('generation', {}).get('prompt_template', 
                "Answer this question: {query}\n\nContext:\n{context}\n\nAnswer:")
            prompt = prompt_template.format(query=query, context=context)
            
            # Get generation parameters from config
            generation_config = config.get('generation', {})
            max_tokens = generation_config.get('max_tokens', 1024)
            temperature = generation_config.get('temperature', 0.7)
            top_p = generation_config.get('top_p', 0.9)
            
            # Generate response with optimized parameters
            response = model_manager.generate_text(prompt, max_tokens=max_tokens, temperature=temperature, top_p=top_p)
            
            print(f"\nADVANCED OPTIMIZED RAG RESPONSE")
            print("=" * 60)
            print(f"Configuration: semantic_chunking_sparse_focused_compressed_context")
            print(f"Query: {query}")
            print(f"\nResponse:")
            print(response['text'])
            print(f"\nRAG Results Used: {len(formatted_results)}")
            print(f"Configuration: semantic_chunking_sparse_focused_compressed_context")
            
            return {
                'query': query,
                'response': response['text'],
                'rag_results_count': len(formatted_results),
                'configuration': 'semantic_chunking_sparse_focused_compressed_context'
            }
        else:
            print("No RAG results found")
            return None
    
    finally:
        # Always unload the model
        print(f"\nUnloading model: {model_name}")
        model_manager.unload_model()

def interactive_mode():
    """Run the RAG CLI in interactive mode."""
    print("🧠 Advanced Optimized RAG CLI")
    print("=" * 50)
    print("🎯 Ready to query your documents!")
    print("=" * 50)
    
    while True:
        try:
            query = input("\n🔍 Enter your question (or 'quit' to exit): ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                break
            
            if not query:
                continue
            
            print(f"\n🔍 Querying: {query}")
            result = advanced_optimized_rag_query(query)
            
            if not result:
                print("❌ No response generated")
                
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Command line mode
        query = " ".join(sys.argv[1:])
        advanced_optimized_rag_query(query)
    else:
        # Interactive mode
        interactive_mode()
