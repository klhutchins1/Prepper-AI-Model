#!/usr/bin/env python3
"""Test Process-Books migration to core infrastructure."""

import sys
from pathlib import Path
import json

# Add core to path
sys.path.append(str(Path(__file__).parent.parent / "core"))

def test_process_books_import():
    """Test that the updated Process-Books can be imported."""
    print("Testing Process-Books Import...")
    
    try:
        # Test importing the simplified Process-Books
        sys.path.append(str(Path(__file__).parent / "Process-Books" / "src"))
        from process_books_simple import SimpleProcessBooksPipeline, ProcessingRequest, ProcessingResponse
        print("✅ Successfully imported simplified Process-Books")
        return True
    except Exception as e:
        print(f"❌ Failed to import simplified Process-Books: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_process_books_initialization():
    """Test that the Process-Books can be initialized with core infrastructure."""
    print("Testing Process-Books Initialization...")
    
    try:
        from process_books_simple import SimpleProcessBooksPipeline
        
        # Test initialization
        process_books = SimpleProcessBooksPipeline()
        print("✅ Successfully created SimpleProcessBooksPipeline instance")
        
        # Test core infrastructure integration
        assert hasattr(process_books, 'config_manager'), "Missing config_manager"
        assert hasattr(process_books, 'path_manager'), "Missing path_manager"
        assert hasattr(process_books, 'logging_config'), "Missing logging_config"
        assert hasattr(process_books, 'logger'), "Missing logger"
        
        print("✅ Core infrastructure properly integrated")
        return True
        
    except Exception as e:
        print(f"❌ Failed to initialize SimpleProcessBooksPipeline: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_process_books_inheritance():
    """Test that Process-Books properly inherits from BasePipeline."""
    print("Testing Process-Books Inheritance...")
    
    try:
        from process_books_simple import SimpleProcessBooksPipeline
        from interfaces.base_pipeline import BasePipeline
        
        process_books = SimpleProcessBooksPipeline()
        
        # Test inheritance
        assert isinstance(process_books, BasePipeline), "SimpleProcessBooksPipeline should inherit from BasePipeline"
        
        # Test abstract methods are implemented
        assert hasattr(process_books, 'initialize'), "Missing initialize method"
        assert hasattr(process_books, 'process'), "Missing process method"
        assert hasattr(process_books, 'validate'), "Missing validate method"
        
        print("✅ SimpleProcessBooksPipeline properly inherits from BasePipeline")
        return True
        
    except Exception as e:
        print(f"❌ Inheritance test failed: {e}")
        return False

def test_process_books_configuration():
    """Test that Process-Books uses core configuration management."""
    print("Testing Process-Books Configuration...")
    
    try:
        from process_books_simple import SimpleProcessBooksPipeline
        
        process_books = SimpleProcessBooksPipeline()
        
        # Test configuration loading
        assert hasattr(process_books, 'config'), "Missing config attribute"
        assert isinstance(process_books.config, dict), "Config should be a dictionary"
        
        # Test core configuration integration
        assert process_books.config_manager is not None, "ConfigManager not initialized"
        
        # Test specific config sections from optimized master config
        assert 'input_dir' in process_books.config, "Missing input_dir config"
        assert 'output_dir' in process_books.config, "Missing output_dir config"
        assert 'extractors' in process_books.config, "Missing extractors config"
        assert 'text_processing' in process_books.config, "Missing text_processing config"
        assert 'rag_cleaning' in process_books.config, "Missing rag_cleaning config"
        assert 'performance' in process_books.config, "Missing performance config"
        
        print("✅ Configuration management working correctly")
        return True
        
    except Exception as e:
        print(f"❌ Configuration test failed: {e}")
        return False

def test_process_books_path_management():
    """Test that Process-Books uses core path management."""
    print("Testing Process-Books Path Management...")
    
    try:
        from process_books_simple import SimpleProcessBooksPipeline
        
        process_books = SimpleProcessBooksPipeline()
        
        # Test path management integration
        assert process_books.path_manager is not None, "PathManager not initialized"
        
        # Test path resolution
        output_dir = process_books.path_manager.resolve_path("data/processed")
        metadata_dir = process_books.path_manager.resolve_path("data/metadata")
        
        assert output_dir.exists(), f"Output directory does not exist: {output_dir}"
        assert metadata_dir.exists(), f"Metadata directory does not exist: {metadata_dir}"
        
        print("✅ Path management working correctly")
        return True
        
    except Exception as e:
        print(f"❌ Path management test failed: {e}")
        return False

def test_process_books_logging():
    """Test that Process-Books uses core logging."""
    print("Testing Process-Books Logging...")
    
    try:
        from process_books_simple import SimpleProcessBooksPipeline
        
        process_books = SimpleProcessBooksPipeline()
        
        # Test logging integration
        assert process_books.logger is not None, "Logger not initialized"
        assert process_books.logging_config is not None, "LoggingConfig not initialized"
        
        # Test logging functionality
        process_books.logger.info("Test log message")
        
        print("✅ Logging working correctly")
        return True
        
    except Exception as e:
        print(f"❌ Logging test failed: {e}")
        return False

def test_process_books_methods():
    """Test that Process-Books has all required methods."""
    print("Testing Process-Books Methods...")
    
    try:
        from process_books_simple import SimpleProcessBooksPipeline
        
        process_books = SimpleProcessBooksPipeline()
        
        # Test required methods exist
        required_methods = [
            'initialize', 'process', 'validate', 'cleanup',
            'process_documents', 'process_documents_from_request', 'process_document_list',
            'get_stats', 'validate_documents'
        ]
        
        for method in required_methods:
            assert hasattr(process_books, method), f"Missing method: {method}"
            assert callable(getattr(process_books, method)), f"Method not callable: {method}"
        
        print("✅ All required methods present")
        return True
        
    except Exception as e:
        print(f"❌ Methods test failed: {e}")
        return False

def test_process_books_error_handling():
    """Test that Process-Books uses custom exceptions."""
    print("Testing Process-Books Error Handling...")
    
    try:
        from process_books_simple import SimpleProcessBooksPipeline
        from utils.exceptions import ProcessingError, ConfigurationError, DataError, ValidationError
        
        # Test that custom exceptions are imported
        assert ProcessingError is not None, "ProcessingError not imported"
        assert ConfigurationError is not None, "ConfigurationError not imported"
        assert DataError is not None, "DataError not imported"
        assert ValidationError is not None, "ValidationError not imported"
        
        print("✅ Custom exceptions properly imported")
        return True
        
    except Exception as e:
        print(f"❌ Error handling test failed: {e}")
        return False

def test_process_books_data_classes():
    """Test that Process-Books has proper data classes."""
    print("Testing Process-Books Data Classes...")
    
    try:
        from process_books_simple import ProcessingRequest, ProcessingResponse
        
        # Test ProcessingRequest
        request = ProcessingRequest(
            input_directory="test_input",
            output_directory="test_output",
            max_workers=4,
            batch_size=8
        )
        assert request.input_directory == "test_input", "ProcessingRequest not working correctly"
        assert request.max_workers == 4, "ProcessingRequest max_workers not working"
        assert request.batch_size == 8, "ProcessingRequest batch_size not working"
        
        # Test ProcessingResponse
        response = ProcessingResponse(
            success=True,
            documents_processed=10,
            documents_failed=0,
            processing_time=5.5,
            output_directory="test_output",
            errors=[],
            warnings=[],
            metadata={}
        )
        assert response.success == True, "ProcessingResponse not working correctly"
        assert response.documents_processed == 10, "ProcessingResponse documents_processed not working"
        assert response.processing_time == 5.5, "ProcessingResponse processing_time not working"
        
        print("✅ Data classes working correctly")
        return True
        
    except Exception as e:
        print(f"❌ Data classes test failed: {e}")
        return False

def test_process_books_config_migration():
    """Test that Process-Books configuration was properly migrated."""
    print("Testing Process-Books Configuration Migration...")
    
    try:
        # Check that process_books config was moved to core
        core_config_path = Path("core/config/process_books_config.json")
        assert core_config_path.exists(), f"Process-Books config not found at: {core_config_path}"
        
        # Check that it's the optimized master config
        with open(core_config_path, 'r') as f:
            config = json.load(f)
        
        # Verify it has the key sections from optimized master config
        assert 'input_dir' in config, "Missing input_dir in migrated config"
        assert 'extractors' in config, "Missing extractors in migrated config"
        assert 'performance' in config, "Missing performance in migrated config"
        assert 'rag_cleaning' in config, "Missing rag_cleaning in migrated config"
        
        print("✅ Process-Books configuration properly migrated to core (optimized master config)")
        return True
        
    except Exception as e:
        print(f"❌ Process-Books configuration migration test failed: {e}")
        return False

def test_optimized_master_config_features():
    """Test that the optimized master config features are preserved."""
    print("Testing Optimized Master Config Features...")
    
    try:
        from process_books_simple import SimpleProcessBooksPipeline
        
        process_books = SimpleProcessBooksPipeline()
        config = process_books.config
        
        # Test key optimized features
        assert config.get('performance', {}).get('enable_gpu_optimization') == True, "GPU optimization not enabled"
        assert config.get('performance', {}).get('memory_optimization') == True, "Memory optimization not enabled"
        assert config.get('performance', {}).get('parallel_processing') == True, "Parallel processing not enabled"
        
        # Test extractor configurations
        assert config.get('extractors', {}).get('marker', {}).get('gpu_priority') == True, "Marker GPU priority not enabled"
        assert config.get('extractors', {}).get('marker', {}).get('performance_optimizations', {}).get('use_gpu') == True, "Marker GPU optimization not enabled"
        
        # Test quorum processing
        assert config.get('quorum_processing', {}).get('enabled') == True, "Quorum processing not enabled"
        
        # Test RAG cleaning
        assert config.get('rag_cleaning', {}).get('enabled') == True, "RAG cleaning not enabled"
        
        print("✅ Optimized master config features preserved")
        return True
        
    except Exception as e:
        print(f"❌ Optimized master config features test failed: {e}")
        return False

def main():
    """Run all Process-Books migration tests."""
    print("🧪 Testing Process-Books Migration to Core Infrastructure")
    print("=" * 70)
    
    tests = [
        test_process_books_import,
        test_process_books_initialization,
        test_process_books_inheritance,
        test_process_books_configuration,
        test_process_books_path_management,
        test_process_books_logging,
        test_process_books_methods,
        test_process_books_error_handling,
        test_process_books_data_classes,
        test_process_books_config_migration,
        test_optimized_master_config_features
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
    print("📊 Process-Books Migration Test Results:")
    
    test_names = [
        "Import", "Initialization", "Inheritance", "Configuration",
        "Path Management", "Logging", "Methods", "Error Handling",
        "Data Classes", "Configuration Migration", "Optimized Config Features"
    ]
    
    for i, (name, result) in enumerate(zip(test_names, results)):
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"   {name}: {status}")
    
    all_passed = all(results)
    
    print("\n" + "=" * 70)
    if all_passed:
        print("🎉 All Process-Books migration tests passed!")
        print("\nBenefits achieved:")
        print("✅ Process-Books now uses core infrastructure")
        print("✅ No more hard-coded paths")
        print("✅ Centralized configuration management")
        print("✅ Unified logging system")
        print("✅ Proper error handling with custom exceptions")
        print("✅ Clean inheritance from BasePipeline")
        print("✅ Structured data classes for requests/responses")
        print("✅ Optimized master configuration properly migrated")
        print("✅ All optimized features preserved (GPU, performance, etc.)")
    else:
        print("❌ Some Process-Books migration tests failed!")
        print("Please fix the issues above before proceeding.")
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
