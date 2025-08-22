#!/usr/bin/env python3
"""
Interactive RAG Query with GGUF Model Integration.

This script provides an interactive interface for querying the RAG system
with text generation using a GGUF model.
"""

import sys
import json
import logging
import time
from pathlib import Path

# Add the src directory to the path
sys.path.append(str(Path(__file__).parent / 'src'))

from rag_pipeline import RAGPipeline
from gguf_integration import RAGWithGGUF

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def print_system_info(system_info):
    """Print system information."""
    print("\n" + "="*60)
    print("SYSTEM INFORMATION")
    print("="*60)
    
    # RAG System Info
    rag_info = system_info.get('rag_system', {})
    print(f"📚 RAG System:")
    print(f"   Documents: {rag_info.get('total_documents', 0)}")
    print(f"   Chunks: {rag_info.get('total_chunks', 0)}")
    print(f"   Index Size: {rag_info.get('index_size_mb', 0):.2f} MB")
    
    # GGUF Model Info
    model_info = system_info.get('gguf_model', {})
    print(f"\n🤖 GGUF Model:")
    print(f"   Status: {model_info.get('status', 'unknown')}")
    if model_info.get('status') == 'loaded':
        print(f"   Model: {Path(model_info.get('model_path', '')).name}")
        print(f"   Context Length: {model_info.get('context_length', 0)}")
        print(f"   Max Tokens: {model_info.get('max_tokens', 0)}")
        print(f"   Temperature: {model_info.get('temperature', 0)}")
    
    print(f"\n🔄 System Status: {system_info.get('status', 'unknown')}")
    print("="*60)


def print_results(results):
    """Print query results in a formatted way."""
    print(f"\n" + "="*80)
    print(f"QUESTION: {results['question']}")
    print("="*80)
    
    # Print generated response
    print(f"\n🤖 GENERATED RESPONSE:")
    print("-" * 40)
    print(results['response'])
    print("-" * 40)
    
    # Print retrieved documents
    print(f"\n📚 RETRIEVED DOCUMENTS ({results['total_retrieved']}):")
    print("-" * 40)
    
    for i, doc in enumerate(results.get('retrieved_documents', []), 1):
        print(f"\n{i}. Document: {doc.get('document_id', f'Doc {i}')}")
        print(f"   Score: {doc.get('score', 0):.3f}")
        print(f"   Text: {doc.get('text', '')[:300]}...")
        if len(doc.get('text', '')) > 300:
            print(f"   [Text truncated - {len(doc.get('text', ''))} characters total]")
    
    # Print context summary
    context = results.get('context', '')
    if context:
        print(f"\n📖 CONTEXT SUMMARY:")
        print("-" * 40)
        print(f"Context length: {len(context)} characters")
        print(f"Context preview: {context[:200]}...")


def main():
    """Main interactive query function."""
    try:
        # Load configurations
        config_dir = Path(__file__).parent / 'config'
        rag_config_path = config_dir / 'rag_config.json'
        gguf_config_path = config_dir / 'gguf_config.json'
        
        # Load GGUF configuration
        with open(gguf_config_path, 'r') as f:
            gguf_config = json.load(f)
        
        print("🚀 Initializing RAG with GGUF Integration...")
        
        # Initialize RAG pipeline
        rag_pipeline = RAGPipeline(rag_config_path)
        
        # Try to load existing index
        try:
            rag_pipeline.load_vector_store()
            print("✅ Loaded existing RAG index.")
        except Exception as e:
            print(f"❌ Could not load existing index: {e}")
            print("Please run test_rag_build.py first to build the index.")
            return
        
        # Initialize RAG with GGUF
        rag_with_gguf = RAGWithGGUF(rag_pipeline, gguf_config)
        
        # Load GGUF model
        print("🤖 Loading GGUF model...")
        if not rag_with_gguf.load_model():
            print("❌ Failed to load GGUF model. Please check the configuration.")
            return
        
        print("✅ GGUF model loaded successfully!")
        
        # Get and display system information
        system_info = rag_with_gguf.get_system_info()
        print_system_info(system_info)
        
        if system_info.get('status') != 'ready':
            print("❌ System not ready. Please check the configuration.")
            return
        
        print("\n🎯 RAG + GGUF Query Interface")
        print("Type 'quit' or 'exit' to stop")
        print("Type 'info' to see system information")
        print("Type 'config' to see current settings")
        print("=" * 60)
        
        while True:
            try:
                # Get query from user
                question = input("\n❓ Enter your question: ").strip()
                
                if question.lower() in ['quit', 'exit', 'q']:
                    print("👋 Goodbye!")
                    break
                
                if question.lower() == 'info':
                    system_info = rag_with_gguf.get_system_info()
                    print_system_info(system_info)
                    continue
                
                if question.lower() == 'config':
                    print("\n⚙️ Current Configuration:")
                    print(f"   Model: {Path(gguf_config['model_path']).name}")
                    print(f"   Max Tokens: {gguf_config['max_tokens']}")
                    print(f"   Temperature: {gguf_config['temperature']}")
                    print(f"   Top-K Retrieval: {gguf_config['rag_settings']['top_k_retrieval']}")
                    continue
                
                if not question:
                    print("Please enter a question.")
                    continue
                
                # Get optional parameters
                try:
                    top_k_input = input("Number of documents to retrieve (default 3): ").strip()
                    top_k = int(top_k_input) if top_k_input else gguf_config['rag_settings']['top_k_retrieval']
                except ValueError:
                    top_k = gguf_config['rag_settings']['top_k_retrieval']
                
                try:
                    max_tokens_input = input("Max tokens to generate (default 1024): ").strip()
                    max_tokens = int(max_tokens_input) if max_tokens_input else gguf_config['max_tokens']
                except ValueError:
                    max_tokens = gguf_config['max_tokens']
                
                try:
                    temp_input = input("Temperature (0.0-1.0, default 0.7): ").strip()
                    temperature = float(temp_input) if temp_input else gguf_config['temperature']
                except ValueError:
                    temperature = gguf_config['temperature']
                
                # Perform query with generation
                print(f"\n🔍 Searching and generating response...")
                start_time = time.time()
                
                results = rag_with_gguf.query_with_generation(
                    question=question,
                    top_k=top_k,
                    max_tokens=max_tokens,
                    temperature=temperature
                )
                
                end_time = time.time()
                results['generation_time'] = end_time - start_time
                
                # Display results
                print_results(results)
                
                print(f"\n⏱️ Total time: {results['generation_time']:.2f} seconds")
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
                logger.error(f"Error in main loop: {e}")
    
    except Exception as e:
        print(f"❌ Failed to initialize system: {e}")
        logger.error(f"Initialization error: {e}")


if __name__ == "__main__":
    main()


