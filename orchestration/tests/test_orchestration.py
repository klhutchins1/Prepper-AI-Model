#!/usr/bin/env python3
"""Test orchestration layer functionality."""

import sys
from pathlib import Path
import json

# Add orchestration to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

def test_orchestration_import():
    """Test that the orchestration engine can be imported."""
    print("Testing Orchestration Import...")
    
    try:
        from orchestration_engine import (
            OrchestrationEngine, OrchestrationRequest, OrchestrationResponse,
            WorkflowStatus, StepStatus, WorkflowStep, WorkflowExecution
        )
        print("✅ Successfully imported orchestration components")
        return True
    except Exception as e:
        print(f"❌ Failed to import orchestration components: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_orchestration_initialization():
    """Test that the orchestration engine can be initialized."""
    print("Testing Orchestration Initialization...")
    
    try:
        from orchestration_engine import OrchestrationEngine
        
        # Test initialization
        engine = OrchestrationEngine()
        print("✅ Successfully created OrchestrationEngine instance")
        
        # Test core infrastructure integration
        assert hasattr(engine, 'config_manager'), "Missing config_manager"
        assert hasattr(engine, 'path_manager'), "Missing path_manager"
        assert hasattr(engine, 'logging_config'), "Missing logging_config"
        assert hasattr(engine, 'logger'), "Missing logger"
        
        print("✅ Core infrastructure properly integrated")
        return True
        
    except Exception as e:
        print(f"❌ Failed to initialize OrchestrationEngine: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_orchestration_inheritance():
    """Test that orchestration engine properly inherits from BasePipeline."""
    print("Testing Orchestration Inheritance...")
    
    try:
        from orchestration_engine import OrchestrationEngine
        
        # Add core to path for this test
        sys.path.append(str(Path(__file__).parent.parent.parent / "core"))
        from interfaces.base_pipeline import BasePipeline
        
        engine = OrchestrationEngine()
        
        # Test inheritance
        assert isinstance(engine, BasePipeline), "OrchestrationEngine should inherit from BasePipeline"
        
        # Test abstract methods are implemented
        assert hasattr(engine, 'initialize'), "Missing initialize method"
        assert hasattr(engine, 'process'), "Missing process method"
        assert hasattr(engine, 'validate'), "Missing validate method"
        
        print("✅ OrchestrationEngine properly inherits from BasePipeline")
        return True
        
    except Exception as e:
        print(f"❌ Inheritance test failed: {e}")
        return False

def test_orchestration_configuration():
    """Test that orchestration uses core configuration management."""
    print("Testing Orchestration Configuration...")
    
    try:
        from orchestration_engine import OrchestrationEngine
        
        engine = OrchestrationEngine()
        
        # Test configuration loading
        assert hasattr(engine, 'config'), "Missing config attribute"
        assert isinstance(engine.config, dict), "Config should be a dictionary"
        
        # Test core configuration integration
        assert engine.config_manager is not None, "ConfigManager not initialized"
        
        # Test specific config sections
        assert 'orchestration' in engine.config, "Missing orchestration config"
        assert 'components' in engine.config, "Missing components config"
        assert 'workflows' in engine.config, "Missing workflows config"
        assert 'monitoring' in engine.config, "Missing monitoring config"
        
        print("✅ Configuration management working correctly")
        return True
        
    except Exception as e:
        print(f"❌ Configuration test failed: {e}")
        return False

def test_orchestration_workflows():
    """Test that orchestration can list and manage workflows."""
    print("Testing Orchestration Workflows...")
    
    try:
        from orchestration_engine import OrchestrationEngine
        
        engine = OrchestrationEngine()
        
        # Test workflow listing
        workflows = engine.list_workflows()
        assert isinstance(workflows, list), "Workflows should be a list"
        assert len(workflows) > 0, "Should have at least one workflow"
        
        # Test specific workflows exist
        expected_workflows = ['full_pipeline', 'document_processing_only', 'rag_only', 'query_only']
        for workflow in expected_workflows:
            assert workflow in workflows, f"Missing expected workflow: {workflow}"
        
        print("✅ Workflow management working correctly")
        return True
        
    except Exception as e:
        print(f"❌ Workflow test failed: {e}")
        return False

def test_orchestration_components():
    """Test that orchestration can initialize components."""
    print("Testing Orchestration Components...")
    
    try:
        from orchestration_engine import OrchestrationEngine
        
        engine = OrchestrationEngine()
        
        # Test component initialization
        assert hasattr(engine, 'components'), "Missing components attribute"
        assert isinstance(engine.components, dict), "Components should be a dictionary"
        
        # Test that expected components are available
        expected_components = ['process_books', 'rag_pipeline', 'inference_engine']
        for component in expected_components:
            if component in engine.components:
                print(f"✅ Component {component} initialized")
            else:
                print(f"⚠️  Component {component} not available (may be disabled)")
        
        print("✅ Component initialization working correctly")
        return True
        
    except Exception as e:
        print(f"❌ Component test failed: {e}")
        return False

def test_orchestration_system_status():
    """Test that orchestration can provide system status."""
    print("Testing Orchestration System Status...")
    
    try:
        from orchestration_engine import OrchestrationEngine
        
        engine = OrchestrationEngine()
        
        # Test system status
        status = engine.get_system_status()
        assert isinstance(status, dict), "Status should be a dictionary"
        
        # Test status structure
        assert 'orchestration_engine' in status, "Missing orchestration_engine status"
        assert 'components' in status, "Missing components status"
        
        engine_status = status['orchestration_engine']
        assert 'status' in engine_status, "Missing engine status"
        assert 'active_workflows' in engine_status, "Missing active_workflows"
        assert 'completed_workflows' in engine_status, "Missing completed_workflows"
        
        print("✅ System status working correctly")
        return True
        
    except Exception as e:
        print(f"❌ System status test failed: {e}")
        return False

def test_orchestration_data_classes():
    """Test that orchestration has proper data classes."""
    print("Testing Orchestration Data Classes...")
    
    try:
        from orchestration_engine import (
            OrchestrationRequest, OrchestrationResponse,
            WorkflowStatus, StepStatus, WorkflowStep, WorkflowExecution
        )
        
        # Test OrchestrationRequest
        request = OrchestrationRequest(
            workflow_name="test_workflow",
            input_data={"test": "data"},
            parameters={"param": "value"}
        )
        assert request.workflow_name == "test_workflow", "OrchestrationRequest not working correctly"
        assert request.input_data["test"] == "data", "OrchestrationRequest input_data not working"
        
        # Test OrchestrationResponse
        response = OrchestrationResponse(
            success=True,
            workflow_id="test_id",
            workflow_name="test_workflow",
            execution_time=1.5,
            results={},
            errors=[],
            warnings=[],
            metadata={}
        )
        assert response.success == True, "OrchestrationResponse not working correctly"
        assert response.workflow_id == "test_id", "OrchestrationResponse workflow_id not working"
        
        # Test enums
        assert WorkflowStatus.COMPLETED.value == "completed", "WorkflowStatus enum not working"
        assert StepStatus.RUNNING.value == "running", "StepStatus enum not working"
        
        print("✅ Data classes working correctly")
        return True
        
    except Exception as e:
        print(f"❌ Data classes test failed: {e}")
        return False

def test_orchestration_config_migration():
    """Test that orchestration configuration was properly migrated."""
    print("Testing Orchestration Configuration Migration...")
    
    try:
        # Check that orchestration config was moved to core
        core_config_path = Path("core/config/orchestration_config.json")
        assert core_config_path.exists(), f"Orchestration config not found at: {core_config_path}"
        
        # Check that it has the key sections
        with open(core_config_path, 'r') as f:
            config = json.load(f)
        
        # Verify it has the key sections
        assert 'orchestration' in config, "Missing orchestration section in migrated config"
        assert 'components' in config, "Missing components section in migrated config"
        assert 'workflows' in config, "Missing workflows section in migrated config"
        assert 'monitoring' in config, "Missing monitoring section in migrated config"
        
        print("✅ Orchestration configuration properly migrated to core")
        return True
        
    except Exception as e:
        print(f"❌ Orchestration configuration migration test failed: {e}")
        return False

def test_cli_import():
    """Test that the CLI can be imported."""
    print("Testing CLI Import...")
    
    try:
        from cli import PrepperAICLI
        print("✅ Successfully imported CLI")
        return True
    except Exception as e:
        print(f"❌ Failed to import CLI: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all orchestration tests."""
    print("🧪 Testing Orchestration Layer")
    print("=" * 70)
    
    tests = [
        test_orchestration_import,
        test_orchestration_initialization,
        test_orchestration_inheritance,
        test_orchestration_configuration,
        test_orchestration_workflows,
        test_orchestration_components,
        test_orchestration_system_status,
        test_orchestration_data_classes,
        test_orchestration_config_migration,
        test_cli_import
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
    print("📊 Orchestration Test Results:")
    
    test_names = [
        "Import", "Initialization", "Inheritance", "Configuration",
        "Workflows", "Components", "System Status", "Data Classes",
        "Configuration Migration", "CLI Import"
    ]
    
    for i, (name, result) in enumerate(zip(test_names, results)):
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"   {name}: {status}")
    
    all_passed = all(results)
    
    print("\n" + "=" * 70)
    if all_passed:
        print("🎉 All orchestration tests passed!")
        print("\nBenefits achieved:")
        print("✅ Orchestration layer uses core infrastructure")
        print("✅ Unified workflow management")
        print("✅ Component coordination")
        print("✅ CLI interface for easy access")
        print("✅ System monitoring and status")
        print("✅ Proper error handling and logging")
        print("✅ Clean inheritance from BasePipeline")
        print("✅ Structured data classes for requests/responses")
        print("✅ Configuration properly migrated to core")
    else:
        print("❌ Some orchestration tests failed!")
        print("Please fix the issues above before proceeding.")
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
