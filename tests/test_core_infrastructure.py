#!/usr/bin/env python3
"""Test core infrastructure components."""

import sys
from pathlib import Path

# Add core to path
sys.path.append(str(Path(__file__).parent.parent / "core"))

from utils.config_manager import ConfigManager
from utils.path_manager import PathManager

def test_config_manager():
    """Test configuration manager."""
    print("Testing ConfigManager...")
    config_manager = ConfigManager()
    
    # Test loading app config
    try:
        config = config_manager.load_config("app_config")
        print("✅ ConfigManager: Successfully loaded app_config")
        print(f"   Environment: {config.get('environment', 'N/A')}")
        print(f"   Debug mode: {config.get('debug', 'N/A')}")
        return True
    except Exception as e:
        print(f"❌ ConfigManager: Failed to load config - {e}")
        return False

def test_path_manager():
    """Test path manager."""
    print("Testing PathManager...")
    path_manager = PathManager()
    
    # Test getting directories
    try:
        vectorstore_dir = path_manager.get_vectorstore_dir()
        cache_dir = path_manager.get_cache_dir()
        models_dir = path_manager.get_models_dir()
        config_dir = path_manager.get_config_dir()
        logs_dir = path_manager.get_logs_dir()
        
        print(f"✅ PathManager: Vectorstore dir - {vectorstore_dir}")
        print(f"✅ PathManager: Cache dir - {cache_dir}")
        print(f"✅ PathManager: Models dir - {models_dir}")
        print(f"✅ PathManager: Config dir - {config_dir}")
        print(f"✅ PathManager: Logs dir - {logs_dir}")
        
        # Verify directories exist
        for dir_path in [vectorstore_dir, cache_dir, models_dir, config_dir, logs_dir]:
            if not dir_path.exists():
                print(f"❌ PathManager: Directory does not exist - {dir_path}")
                return False
        
        return True
    except Exception as e:
        print(f"❌ PathManager: Failed - {e}")
        return False

def test_directory_structure():
    """Test that core directory structure is correct."""
    print("Testing Directory Structure...")
    
    required_dirs = [
        "core",
        "core/config",
        "core/data",
        "core/data/vectorstore",
        "core/data/cache",
        "core/data/models",
        "core/data/knowledge_graph",
        "core/utils",
        "core/interfaces",
        "core/tests"
    ]
    
    required_files = [
        "core/__init__.py",
        "core/utils/__init__.py",
        "core/interfaces/__init__.py",
        "core/tests/__init__.py",
        "core/utils/config_manager.py",
        "core/utils/path_manager.py",
        "core/interfaces/base_pipeline.py",
        "core/config/app_config.json"
    ]
    
    # Check directories
    for dir_path in required_dirs:
        if not Path(dir_path).exists():
            print(f"❌ Directory missing: {dir_path}")
            return False
        print(f"✅ Directory exists: {dir_path}")
    
    # Check files
    for file_path in required_files:
        if not Path(file_path).exists():
            print(f"❌ File missing: {file_path}")
            return False
        print(f"✅ File exists: {file_path}")
    
    return True

def test_query_optimization_move():
    """Test that query optimization was moved correctly."""
    print("Testing Query Optimization Move...")
    
    # Check that file was moved from Inference-Engine to RAG-Pipeline
    old_path = Path("Inference-Engine/query_optimization.py")
    new_path = Path("RAG-Pipeline/src/query_optimization.py")
    
    if old_path.exists():
        print(f"❌ Query optimization still exists in old location: {old_path}")
        return False
    
    if not new_path.exists():
        print(f"❌ Query optimization not found in new location: {new_path}")
        return False
    
    print(f"✅ Query optimization moved successfully to: {new_path}")
    return True

def main():
    """Run all tests."""
    print("🧪 Testing Core Infrastructure")
    print("=" * 60)
    
    structure_success = test_directory_structure()
    config_success = test_config_manager()
    path_success = test_path_manager()
    move_success = test_query_optimization_move()
    
    print("\n" + "=" * 60)
    print("📊 Test Results:")
    print(f"   Directory Structure: {'✅ PASS' if structure_success else '❌ FAIL'}")
    print(f"   Config Manager: {'✅ PASS' if config_success else '❌ FAIL'}")
    print(f"   Path Manager: {'✅ PASS' if path_success else '❌ FAIL'}")
    print(f"   Query Optimization Move: {'✅ PASS' if move_success else '❌ FAIL'}")
    
    all_passed = all([structure_success, config_success, path_success, move_success])
    
    print("\n" + "=" * 60)
    if all_passed:
        print("🎉 All tests passed! Core infrastructure is ready.")
        print("\nNext steps:")
        print("1. Update existing components to use core infrastructure")
        print("2. Remove circular dependencies")
        print("3. Consolidate duplicate code")
        print("4. Update documentation")
    else:
        print("❌ Some tests failed! Please fix the issues above.")
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
