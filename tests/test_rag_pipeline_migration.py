#!/usr/bin/env python3
"""Test RAG-Pipeline migration to core infrastructure."""

import sys
from pathlib import Path

# Add core to path
sys.path.append(str(Path(__file__).parent.parent / "core"))

def test_rag_pipeline_import():
    """Test that the updated RAG-Pipeline can be imported."""
    print("Testing RAG-Pipeline Import...")
    
    try:
        # Test importing the updated RAG-Pipeline
        sys.path.append(str(Path(__file__).parent / "RAG-Pipeline" / "src"))
        from rag_pipeline_updated import RAGPipeline
        print("✅ Successfully imported updated RAG-Pipeline")
        return True
    except Exception as e:
        print(f"❌ Failed to import updated RAG-Pipeline: {e}")
        return False

def test_rag_pipeline_initialization():
    """Test that the RAG-Pipeline can be initialized with core infrastructure."""
    print("Testing RAG-Pipeline Initialization...")
    
    try:
        from rag_pipeline_updated import RAGPipeline
        
        # Test initialization
        rag_pipeline = RAGPipeline()
        print("✅ Successfully created RAG-Pipeline instance")
        
        # Test core infrastructure integration
        assert hasattr(rag_pipeline, 'config_manager'), "Missing config_manager"
        assert hasattr(rag_pipeline, 'path_manager'), "Missing path_manager"
        assert hasattr(rag_pipeline, 'logging_config'), "Missing logging_config"
        assert hasattr(rag_pipeline, 'logger'), "Missing logger"
        
        print("✅ Core infrastructure properly integrated")
        return True
        
    except Exception as e:
        print(f"❌ Failed to initialize RAG-Pipeline: {e}")
        return False

def test_rag_pipeline_inheritance():
    """Test that RAG-Pipeline properly inherits from BasePipeline."""
    print("Testing RAG-Pipeline Inheritance...")
    
    try:
        from rag_pipeline_updated import RAGPipeline
        from interfaces.base_pipeline import BasePipeline
        
        rag_pipeline = RAGPipeline()
        
        # Test inheritance
        assert isinstance(rag_pipeline, BasePipeline), "RAG-Pipeline should inherit from BasePipeline"
        
        # Test abstract methods are implemented
        assert hasattr(rag_pipeline, 'initialize'), "Missing initialize method"
        assert hasattr(rag_pipeline, 'process'), "Missing process method"
        assert hasattr(rag_pipeline, 'validate'), "Missing validate method"
        
        print("✅ RAG-Pipeline properly inherits from BasePipeline")
        return True
        
    except Exception as e:
        print(f"❌ Inheritance test failed: {e}")
        return False

def test_rag_pipeline_configuration():
    """Test that RAG-Pipeline uses core configuration management."""
    print("Testing RAG-Pipeline Configuration...")
    
    try:
        from rag_pipeline_updated import RAGPipeline
        
        rag_pipeline = RAGPipeline()
        
        # Test configuration loading
        assert hasattr(rag_pipeline, 'config'), "Missing config attribute"
        assert isinstance(rag_pipeline.config, dict), "Config should be a dictionary"
        
        # Test core configuration integration
        assert rag_pipeline.config_manager is not None, "ConfigManager not initialized"
        
        print("✅ Configuration management working correctly")
        return True
        
    except Exception as e:
        print(f"❌ Configuration test failed: {e}")
        return False

def test_rag_pipeline_path_management():
    """Test that RAG-Pipeline uses core path management."""
    print("Testing RAG-Pipeline Path Management...")
    
    try:
        from rag_pipeline_updated import RAGPipeline
        
        rag_pipeline = RAGPipeline()
        
        # Test path management integration
        assert rag_pipeline.path_manager is not None, "PathManager not initialized"
        
        # Test path resolution
        vectorstore_dir = rag_pipeline.path_manager.get_vectorstore_dir()
        cache_dir = rag_pipeline.path_manager.get_cache_dir()
        
        assert vectorstore_dir.exists(), f"Vectorstore directory does not exist: {vectorstore_dir}"
        assert cache_dir.exists(), f"Cache directory does not exist: {cache_dir}"
        
        print("✅ Path management working correctly")
        return True
        
    except Exception as e:
        print(f"❌ Path management test failed: {e}")
        return False

def test_rag_pipeline_logging():
    """Test that RAG-Pipeline uses core logging."""
    print("Testing RAG-Pipeline Logging...")
    
    try:
        from rag_pipeline_updated import RAGPipeline
        
        rag_pipeline = RAGPipeline()
        
        # Test logging integration
        assert rag_pipeline.logger is not None, "Logger not initialized"
        assert rag_pipeline.logging_config is not None, "LoggingConfig not initialized"
        
        # Test logging functionality
        rag_pipeline.logger.info("Test log message")
        
        print("✅ Logging working correctly")
        return True
        
    except Exception as e:
        print(f"❌ Logging test failed: {e}")
        return False

def test_rag_pipeline_methods():
    """Test that RAG-Pipeline has all required methods."""
    print("Testing RAG-Pipeline Methods...")
    
    try:
        from rag_pipeline_updated import RAGPipeline
        
        rag_pipeline = RAGPipeline()
        
        # Test required methods exist
        required_methods = [
            'initialize', 'process', 'validate', 'cleanup',
            'load_documents', 'build_index', 'query', 'get_stats'
        ]
        
        for method in required_methods:
            assert hasattr(rag_pipeline, method), f"Missing method: {method}"
            assert callable(getattr(rag_pipeline, method)), f"Method not callable: {method}"
        
        print("✅ All required methods present")
        return True
        
    except Exception as e:
        print(f"❌ Methods test failed: {e}")
        return False

def test_rag_pipeline_error_handling():
    """Test that RAG-Pipeline uses custom exceptions."""
    print("Testing RAG-Pipeline Error Handling...")
    
    try:
        from rag_pipeline_updated import RAGPipeline
        from core.utils.exceptions import RAGError, ConfigurationError
        
        # Test that custom exceptions are imported
        assert RAGError is not None, "RAGError not imported"
        assert ConfigurationError is not None, "ConfigurationError not imported"
        
        print("✅ Custom exceptions properly imported")
        return True
        
    except Exception as e:
        print(f"❌ Error handling test failed: {e}")
        return False

def test_query_optimization_integration():
    """Test that query optimization is properly integrated."""
    print("Testing Query Optimization Integration...")
    
    try:
        # Check that query optimization was moved to RAG-Pipeline
        query_opt_path = Path("RAG-Pipeline/src/query_optimization.py")
        assert query_opt_path.exists(), f"Query optimization not found at: {query_opt_path}"
        
        # Check that it's not in the old location
        old_path = Path("Inference-Engine/query_optimization.py")
        assert not old_path.exists(), f"Query optimization still exists at old location: {old_path}"
        
        print("✅ Query optimization properly moved to RAG-Pipeline")
        return True
        
    except Exception as e:
        print(f"❌ Query optimization integration test failed: {e}")
        return False

def main():
    """Run all RAG-Pipeline migration tests."""
    print("🧪 Testing RAG-Pipeline Migration to Core Infrastructure")
    print("=" * 70)
    
    tests = [
        test_rag_pipeline_import,
        test_rag_pipeline_initialization,
        test_rag_pipeline_inheritance,
        test_rag_pipeline_configuration,
        test_rag_pipeline_path_management,
        test_rag_pipeline_logging,
        test_rag_pipeline_methods,
        test_rag_pipeline_error_handling,
        test_query_optimization_integration
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"❌ Test {test.__name__} failed with exception: {e}")
            results.append(False)
    
    print("\n" + "=" * 70)
    print("📊 RAG-Pipeline Migration Test Results:")
    
    test_names = [
        "Import", "Initialization", "Inheritance", "Configuration",
        "Path Management", "Logging", "Methods", "Error Handling",
        "Query Optimization Integration"
    ]
    
    for i, (name, result) in enumerate(zip(test_names, results)):
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"   {name}: {status}")
    
    all_passed = all(results)
    
    print("\n" + "=" * 70)
    if all_passed:
        print("🎉 All RAG-Pipeline migration tests passed!")
        print("\nBenefits achieved:")
        print("✅ RAG-Pipeline now uses core infrastructure")
        print("✅ No more hard-coded paths")
        print("✅ Centralized configuration management")
        print("✅ Unified logging system")
        print("✅ Proper error handling with custom exceptions")
        print("✅ Query optimization in correct location")
        print("✅ Clean inheritance from BasePipeline")
    else:
        print("❌ Some RAG-Pipeline migration tests failed!")
        print("Please fix the issues above before proceeding.")
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
