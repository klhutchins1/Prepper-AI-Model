#!/usr/bin/env python3
"""
Setup script for GGUF + RAG Integration.

This script helps you set up and test the integration between your GGUF model
and the RAG system.
"""

import sys
import json
import logging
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


def check_dependencies():
    """Check if all required dependencies are installed."""
    print("🔍 Checking dependencies...")
    
    missing_deps = []
    
    try:
        import llama_cpp
        print("✅ llama-cpp-python is installed")
    except ImportError:
        missing_deps.append("llama-cpp-python")
        print("❌ llama-cpp-python is not installed")
    
    try:
        import faiss
        print("✅ faiss-cpu is installed")
    except ImportError:
        missing_deps.append("faiss-cpu")
        print("❌ faiss-cpu is not installed")
    
    try:
        import sentence_transformers
        print("✅ sentence-transformers is installed")
    except ImportError:
        missing_deps.append("sentence-transformers")
        print("❌ sentence-transformers is not installed")
    
    if missing_deps:
        print(f"\n❌ Missing dependencies: {', '.join(missing_deps)}")
        print("Please install them with:")
        print(f"pip install {' '.join(missing_deps)}")
        return False
    
    print("✅ All dependencies are installed!")
    return True


def check_model_file(config_path):
    """Check if the GGUF model file exists."""
    print("\n🔍 Checking GGUF model file...")
    
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        model_path = Path(config['model_path'])
        
        if model_path.exists():
            print(f"✅ Model file found: {model_path}")
            print(f"   Size: {model_path.stat().st_size / (1024**3):.2f} GB")
            return True
        else:
            print(f"❌ Model file not found: {model_path}")
            print("Please update the model_path in config/gguf_config.json")
            return False
            
    except Exception as e:
        print(f"❌ Error checking model file: {e}")
        return False


def check_rag_index():
    """Check if RAG index exists."""
    print("\n🔍 Checking RAG index...")
    
    try:
        rag_pipeline = RAGPipeline()
        rag_pipeline.load_vector_store()
        
        stats = rag_pipeline.get_document_stats()
        print(f"✅ RAG index found!")
        print(f"   Documents: {stats.get('total_documents', 0)}")
        print(f"   Chunks: {stats.get('total_chunks', 0)}")
        print(f"   Index Size: {stats.get('index_size_mb', 0):.2f} MB")
        return True
        
    except Exception as e:
        print(f"❌ RAG index not found: {e}")
        print("Please run test_rag_build.py first to build the index")
        return False


def test_gguf_model(config_path):
    """Test loading the GGUF model."""
    print("\n🧪 Testing GGUF model loading...")
    
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        from gguf_integration import GGUFModelManager
        manager = GGUFModelManager(config)
        
        if manager.load_model():
            print("✅ GGUF model loaded successfully!")
            
            # Test basic generation
            print("🧪 Testing basic generation...")
            response = manager.generate_response("Hello, how are you?", max_tokens=50)
            print(f"   Test response: {response[:100]}...")
            
            return True
        else:
            print("❌ Failed to load GGUF model")
            return False
            
    except Exception as e:
        print(f"❌ Error testing GGUF model: {e}")
        return False


def test_full_integration(config_path):
    """Test the full RAG + GGUF integration."""
    print("\n🧪 Testing full RAG + GGUF integration...")
    
    try:
        # Load configurations
        with open(config_path, 'r') as f:
            gguf_config = json.load(f)
        
        # Initialize RAG pipeline
        rag_pipeline = RAGPipeline()
        rag_pipeline.load_vector_store()
        
        # Initialize RAG with GGUF
        rag_with_gguf = RAGWithGGUF(rag_pipeline, gguf_config)
        
        if not rag_with_gguf.load_model():
            print("❌ Failed to load GGUF model")
            return False
        
        # Test a simple query
        print("🧪 Testing RAG + GGUF query...")
        results = rag_with_gguf.query_with_generation(
            question="What is emergency preparedness?",
            top_k=2,
            max_tokens=100
        )
        
        if 'error' not in results:
            print("✅ Full integration test successful!")
            print(f"   Response: {results['response'][:100]}...")
            print(f"   Retrieved documents: {results['total_retrieved']}")
            return True
        else:
            print(f"❌ Integration test failed: {results.get('error', 'Unknown error')}")
            return False
            
    except Exception as e:
        print(f"❌ Error testing integration: {e}")
        return False


def main():
    """Main setup function."""
    print("🚀 GGUF + RAG Integration Setup")
    print("=" * 50)
    
    config_path = Path(__file__).parent / 'config' / 'gguf_config.json'
    
    # Step 1: Check dependencies
    if not check_dependencies():
        return
    
    # Step 2: Check model file
    if not check_model_file(config_path):
        return
    
    # Step 3: Check RAG index
    if not check_rag_index():
        return
    
    # Step 4: Test GGUF model
    if not test_gguf_model(config_path):
        return
    
    # Step 5: Test full integration
    if not test_full_integration(config_path):
        return
    
    print("\n🎉 Setup completed successfully!")
    print("\n📋 Next steps:")
    print("1. Run the interactive query interface:")
    print("   python query_with_gguf.py")
    print("\n2. Or use the Python API in your own scripts:")
    print("   from gguf_integration import RAGWithGGUF")
    print("\n3. Customize the configuration in config/gguf_config.json")
    print("\n4. For better performance, consider:")
    print("   - Using GPU acceleration (set n_gpu_layers > 0)")
    print("   - Adjusting context length and batch size")
    print("   - Optimizing the model for your hardware")


if __name__ == "__main__":
    main()


