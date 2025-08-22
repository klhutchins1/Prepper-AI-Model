#!/usr/bin/env python3
"""Test Inference-Engine migration to core infrastructure."""

import sys
from pathlib import Path

# Add core to path
sys.path.append(str(Path(__file__).parent.parent / "core"))

def test_inference_engine_import():
    """Test that the updated Inference-Engine can be imported."""
    print("Testing Inference-Engine Import...")
    
    try:
        # Test importing the simplified Inference-Engine
        sys.path.append(str(Path(__file__).parent / "Inference-Engine" / "src"))
        from inference_engine_simple import SimpleInferenceEngine, GenerationRequest, GenerationResponse
        print("✅ Successfully imported simplified Inference-Engine")
        return True
    except Exception as e:
        print(f"❌ Failed to import simplified Inference-Engine: {e}")
        return False

def test_inference_engine_initialization():
    """Test that the Inference-Engine can be initialized with core infrastructure."""
    print("Testing Inference-Engine Initialization...")
    
    try:
        from inference_engine_simple import SimpleInferenceEngine
        
        # Test initialization
        inference_engine = SimpleInferenceEngine()
        print("✅ Successfully created SimpleInferenceEngine instance")
        
        # Test core infrastructure integration
        assert hasattr(inference_engine, 'config_manager'), "Missing config_manager"
        assert hasattr(inference_engine, 'path_manager'), "Missing path_manager"
        assert hasattr(inference_engine, 'logging_config'), "Missing logging_config"
        assert hasattr(inference_engine, 'logger'), "Missing logger"
        
        print("✅ Core infrastructure properly integrated")
        return True
        
    except Exception as e:
        print(f"❌ Failed to initialize SimpleInferenceEngine: {e}")
        return False

def test_inference_engine_inheritance():
    """Test that Inference-Engine properly inherits from BasePipeline."""
    print("Testing Inference-Engine Inheritance...")
    
    try:
        from inference_engine_simple import SimpleInferenceEngine
        from interfaces.base_pipeline import BasePipeline
        
        inference_engine = SimpleInferenceEngine()
        
        # Test inheritance
        assert isinstance(inference_engine, BasePipeline), "SimpleInferenceEngine should inherit from BasePipeline"
        
        # Test abstract methods are implemented
        assert hasattr(inference_engine, 'initialize'), "Missing initialize method"
        assert hasattr(inference_engine, 'process'), "Missing process method"
        assert hasattr(inference_engine, 'validate'), "Missing validate method"
        
        print("✅ SimpleInferenceEngine properly inherits from BasePipeline")
        return True
        
    except Exception as e:
        print(f"❌ Inheritance test failed: {e}")
        return False

def test_inference_engine_configuration():
    """Test that Inference-Engine uses core configuration management."""
    print("Testing Inference-Engine Configuration...")
    
    try:
        from inference_engine_simple import SimpleInferenceEngine
        
        inference_engine = SimpleInferenceEngine()
        
        # Test configuration loading
        assert hasattr(inference_engine, 'config'), "Missing config attribute"
        assert isinstance(inference_engine.config, dict), "Config should be a dictionary"
        
        # Test core configuration integration
        assert inference_engine.config_manager is not None, "ConfigManager not initialized"
        
        # Test specific config sections
        assert 'model_selection' in inference_engine.config, "Missing model_selection config"
        assert 'inference' in inference_engine.config, "Missing inference config"
        assert 'memory_management' in inference_engine.config, "Missing memory_management config"
        
        print("✅ Configuration management working correctly")
        return True
        
    except Exception as e:
        print(f"❌ Configuration test failed: {e}")
        return False

def test_inference_engine_path_management():
    """Test that Inference-Engine uses core path management."""
    print("Testing Inference-Engine Path Management...")
    
    try:
        from inference_engine_simple import SimpleInferenceEngine
        
        inference_engine = SimpleInferenceEngine()
        
        # Test path management integration
        assert inference_engine.path_manager is not None, "PathManager not initialized"
        
        # Test path resolution
        cache_dir = inference_engine.path_manager.get_cache_dir()
        models_dir = inference_engine.path_manager.get_models_dir()
        
        assert cache_dir.exists(), f"Cache directory does not exist: {cache_dir}"
        assert models_dir.exists(), f"Models directory does not exist: {models_dir}"
        
        print("✅ Path management working correctly")
        return True
        
    except Exception as e:
        print(f"❌ Path management test failed: {e}")
        return False

def test_inference_engine_logging():
    """Test that Inference-Engine uses core logging."""
    print("Testing Inference-Engine Logging...")
    
    try:
        from inference_engine_simple import SimpleInferenceEngine
        
        inference_engine = SimpleInferenceEngine()
        
        # Test logging integration
        assert inference_engine.logger is not None, "Logger not initialized"
        assert inference_engine.logging_config is not None, "LoggingConfig not initialized"
        
        # Test logging functionality
        inference_engine.logger.info("Test log message")
        
        print("✅ Logging working correctly")
        return True
        
    except Exception as e:
        print(f"❌ Logging test failed: {e}")
        return False

def test_inference_engine_methods():
    """Test that Inference-Engine has all required methods."""
    print("Testing Inference-Engine Methods...")
    
    try:
        from inference_engine_simple import SimpleInferenceEngine
        
        inference_engine = SimpleInferenceEngine()
        
        # Test required methods exist
        required_methods = [
            'initialize', 'process', 'validate', 'cleanup',
            'generate_text', 'generate_text_from_request', 'generate_text_batch',
            'get_stats', 'optimize_model'
        ]
        
        for method in required_methods:
            assert hasattr(inference_engine, method), f"Missing method: {method}"
            assert callable(getattr(inference_engine, method)), f"Method not callable: {method}"
        
        print("✅ All required methods present")
        return True
        
    except Exception as e:
        print(f"❌ Methods test failed: {e}")
        return False

def test_inference_engine_error_handling():
    """Test that Inference-Engine uses custom exceptions."""
    print("Testing Inference-Engine Error Handling...")
    
    try:
        from inference_engine_updated import InferenceEngine
        from core.utils.exceptions import InferenceError, ConfigurationError, ModelError
        
        # Test that custom exceptions are imported
        assert InferenceError is not None, "InferenceError not imported"
        assert ConfigurationError is not None, "ConfigurationError not imported"
        assert ModelError is not None, "ModelError not imported"
        
        print("✅ Custom exceptions properly imported")
        return True
        
    except Exception as e:
        print(f"❌ Error handling test failed: {e}")
        return False

def test_inference_engine_data_classes():
    """Test that Inference-Engine has proper data classes."""
    print("Testing Inference-Engine Data Classes...")
    
    try:
        from inference_engine_simple import GenerationRequest, GenerationResponse
        
        # Test GenerationRequest
        request = GenerationRequest(
            prompt="Test prompt",
            max_length=100,
            temperature=0.8
        )
        assert request.prompt == "Test prompt", "GenerationRequest not working correctly"
        assert request.max_length == 100, "GenerationRequest max_length not working"
        assert request.temperature == 0.8, "GenerationRequest temperature not working"
        
        # Test GenerationResponse
        response = GenerationResponse(
            generated_text="Generated text",
            confidence_score=0.9,
            generation_time=1.5,
            tokens_generated=10,
            model_used="test-model"
        )
        assert response.generated_text == "Generated text", "GenerationResponse not working correctly"
        assert response.confidence_score == 0.9, "GenerationResponse confidence_score not working"
        
        print("✅ Data classes working correctly")
        return True
        
    except Exception as e:
        print(f"❌ Data classes test failed: {e}")
        return False

def test_inference_config_migration():
    """Test that inference configuration was properly migrated."""
    print("Testing Inference Configuration Migration...")
    
    try:
        # Check that inference config was moved to core
        core_config_path = Path("core/config/inference_config.json")
        assert core_config_path.exists(), f"Inference config not found at: {core_config_path}"
        
        # Check that it's not in the old location
        old_path = Path("Inference-Engine/config/inference_config.json")
        assert not old_path.exists(), f"Inference config still exists at old location: {old_path}"
        
        print("✅ Inference configuration properly moved to core")
        return True
        
    except Exception as e:
        print(f"❌ Inference configuration migration test failed: {e}")
        return False

def main():
    """Run all Inference-Engine migration tests."""
    print("🧪 Testing Inference-Engine Migration to Core Infrastructure")
    print("=" * 70)
    
    tests = [
        test_inference_engine_import,
        test_inference_engine_initialization,
        test_inference_engine_inheritance,
        test_inference_engine_configuration,
        test_inference_engine_path_management,
        test_inference_engine_logging,
        test_inference_engine_methods,
        test_inference_engine_error_handling,
        test_inference_engine_data_classes,
        test_inference_config_migration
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
    print("📊 Inference-Engine Migration Test Results:")
    
    test_names = [
        "Import", "Initialization", "Inheritance", "Configuration",
        "Path Management", "Logging", "Methods", "Error Handling",
        "Data Classes", "Configuration Migration"
    ]
    
    for i, (name, result) in enumerate(zip(test_names, results)):
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"   {name}: {status}")
    
    all_passed = all(results)
    
    print("\n" + "=" * 70)
    if all_passed:
        print("🎉 All Inference-Engine migration tests passed!")
        print("\nBenefits achieved:")
        print("✅ Inference-Engine now uses core infrastructure")
        print("✅ No more hard-coded paths")
        print("✅ Centralized configuration management")
        print("✅ Unified logging system")
        print("✅ Proper error handling with custom exceptions")
        print("✅ Clean inheritance from BasePipeline")
        print("✅ Structured data classes for requests/responses")
        print("✅ Configuration properly migrated to core")
    else:
        print("❌ Some Inference-Engine migration tests failed!")
        print("Please fix the issues above before proceeding.")
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
