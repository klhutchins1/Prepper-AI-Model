# Immediate Action Plan: Start Architecture Reorganization

## Quick Start Guide

Based on my analysis of your codebase, here are the immediate actions you should take to resolve the architectural issues:

## 1. Create Core Directory Structure (5 minutes)

Run these commands in your project root:

```bash
# Create core directory structure
mkdir -p core/{config,data,utils,interfaces}
mkdir -p core/data/{vectorstore,cache,models,knowledge_graph}
mkdir -p core/tests

# Create initial files
touch core/__init__.py
touch core/utils/__init__.py
touch core/interfaces/__init__.py
touch core/tests/__init__.py
```

## 2. Move Query Optimization (10 minutes)

The `query_optimization.py` file in Inference-Engine should be moved to RAG-Pipeline since it's a RAG-specific component:

```bash
# Move query optimization to RAG system
mv Inference-Engine/query_optimization.py RAG-Pipeline/src/query_optimization.py

# Update imports in RAG-Pipeline files that need query optimization
```

## 3. Consolidate Data Directories (15 minutes)

Create a shared data structure to eliminate duplication:

```bash
# Create shared data directories
mkdir -p core/data/{vectorstore,cache,models,knowledge_graph}

# Move existing data (after backing up)
cp -r Inference-Engine/data/vectorstore/* core/data/vectorstore/
cp -r RAG-Pipeline/data/vectorstore/* core/data/vectorstore/
cp -r Inference-Engine/data/cache/* core/data/cache/
cp -r RAG-Pipeline/data/cache/* core/data/cache/
```

## 4. Create Basic Configuration Manager (20 minutes)

Create `core/utils/config_manager.py`:

```python
import json
import os
from pathlib import Path
from typing import Dict, Any, Optional

class ConfigManager:
    """Centralized configuration management."""
    
    def __init__(self, config_dir: Optional[Path] = None):
        self.config_dir = config_dir or Path(__file__).parent.parent / "config"
        self._configs = {}
    
    def load_config(self, config_name: str) -> Dict[str, Any]:
        """Load configuration from file."""
        config_path = self.config_dir / f"{config_name}.json"
        
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        # Apply environment overrides
        config = self._apply_environment_overrides(config)
        
        self._configs[config_name] = config
        return config
    
    def _apply_environment_overrides(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Apply environment-specific overrides."""
        # Get environment-specific overrides
        env = os.getenv('ENVIRONMENT', 'development')
        
        if env in config:
            # Merge environment-specific config
            base_config = {k: v for k, v in config.items() if k != env}
            env_config = config[env]
            base_config.update(env_config)
            return base_config
        
        return config
    
    def get_config(self, config_name: str) -> Dict[str, Any]:
        """Get cached configuration."""
        if config_name not in self._configs:
            return self.load_config(config_name)
        return self._configs[config_name]
```

## 5. Create Path Manager (15 minutes)

Create `core/utils/path_manager.py`:

```python
from pathlib import Path
from typing import Optional
import os

class PathManager:
    """Centralized path management."""
    
    def __init__(self, base_dir: Optional[Path] = None):
        self.base_dir = base_dir or Path(__file__).parent.parent.parent
        self._paths = {}
    
    def get_data_dir(self, component: str) -> Path:
        """Get data directory for component."""
        data_dir = self.base_dir / "core" / "data" / component
        data_dir.mkdir(parents=True, exist_ok=True)
        return data_dir
    
    def get_vectorstore_dir(self) -> Path:
        """Get vectorstore directory."""
        return self.get_data_dir("vectorstore")
    
    def get_cache_dir(self) -> Path:
        """Get cache directory."""
        return self.get_data_dir("cache")
    
    def get_models_dir(self) -> Path:
        """Get models directory."""
        return self.get_data_dir("models")
    
    def get_config_dir(self) -> Path:
        """Get configuration directory."""
        return self.base_dir / "core" / "config"
    
    def get_logs_dir(self) -> Path:
        """Get logs directory."""
        logs_dir = self.base_dir / "logs"
        logs_dir.mkdir(exist_ok=True)
        return logs_dir
    
    def resolve_path(self, path: str) -> Path:
        """Resolve relative path to absolute path."""
        if os.path.isabs(path):
            return Path(path)
        return self.base_dir / path
```

## 6. Update Configuration Files (10 minutes)

Create `core/config/app_config.json`:

```json
{
  "environment": "development",
  "debug": true,
  "log_level": "INFO",
  "data": {
    "vectorstore_dir": "core/data/vectorstore",
    "cache_dir": "core/data/cache",
    "models_dir": "core/data/models",
    "knowledge_graph_dir": "core/data/knowledge_graph"
  },
  "components": {
    "document_processing": {
      "input_dir": "Process-Books/data/raw",
      "output_dir": "Process-Books/data/rag_ready"
    },
    "rag_system": {
      "config_file": "RAG-Pipeline/config/rag_config.json"
    },
    "inference_engine": {
      "config_file": "Inference-Engine/config/inference_config.json"
    }
  }
}
```

## 7. Create Basic Interface (10 minutes)

Create `core/interfaces/base_pipeline.py`:

```python
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from pathlib import Path

class BasePipeline(ABC):
    """Abstract base class for all pipelines."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.initialized = False
    
    @abstractmethod
    def initialize(self) -> bool:
        """Initialize the pipeline."""
        pass
    
    @abstractmethod
    def process(self, input_data: Any) -> Any:
        """Process input data."""
        pass
    
    @abstractmethod
    def validate(self) -> bool:
        """Validate pipeline configuration and state."""
        pass
    
    def cleanup(self):
        """Clean up resources."""
        self.initialized = False
    
    def is_ready(self) -> bool:
        """Check if pipeline is ready for processing."""
        return self.initialized and self.validate()
```

## 8. Update Import Statements (30 minutes)

Update the following files to use the new core infrastructure:

### Update RAG-Pipeline/src/rag_pipeline.py:
```python
# Add at the top
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent / "core"))

from utils.config_manager import ConfigManager
from utils.path_manager import PathManager
from interfaces.base_pipeline import BasePipeline

# Update the RAGPipeline class to inherit from BasePipeline
class RAGPipeline(BasePipeline):
    def __init__(self, config_path: Optional[Path] = None):
        # Load config using ConfigManager
        config_manager = ConfigManager()
        config = config_manager.load_config("rag_config")
        
        super().__init__(config)
        
        # Use PathManager for paths
        path_manager = PathManager()
        self.vectorstore_dir = path_manager.get_vectorstore_dir()
        # ... rest of initialization
```

### Update Inference-Engine/src/inference_pipeline.py:
```python
# Add similar imports and inheritance
from core.utils.config_manager import ConfigManager
from core.utils.path_manager import PathManager
from core.interfaces.base_pipeline import BasePipeline
```

## 9. Test the Changes (15 minutes)

Create a simple test script `test_core_infrastructure.py`:

```python
#!/usr/bin/env python3
"""Test core infrastructure components."""

import sys
from pathlib import Path

# Add core to path
sys.path.append(str(Path(__file__).parent / "core"))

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
        
        print(f"✅ PathManager: Vectorstore dir - {vectorstore_dir}")
        print(f"✅ PathManager: Cache dir - {cache_dir}")
        print(f"✅ PathManager: Models dir - {models_dir}")
        return True
    except Exception as e:
        print(f"❌ PathManager: Failed - {e}")
        return False

def main():
    """Run all tests."""
    print("🧪 Testing Core Infrastructure")
    print("=" * 50)
    
    config_success = test_config_manager()
    path_success = test_path_manager()
    
    print("\n" + "=" * 50)
    if config_success and path_success:
        print("✅ All tests passed!")
    else:
        print("❌ Some tests failed!")
    
    return config_success and path_success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
```

## 10. Run the Test (5 minutes)

```bash
python test_core_infrastructure.py
```

## Expected Results

After completing these steps, you should have:

1. ✅ A centralized core infrastructure
2. ✅ Query optimization moved to the correct location
3. ✅ Shared data directories
4. ✅ Centralized configuration management
5. ✅ Centralized path management
6. ✅ Basic interface definitions
7. ✅ Updated import statements
8. ✅ Working test infrastructure

## Next Steps

Once this basic infrastructure is working:

1. **Gradually migrate components** to use the new core infrastructure
2. **Remove circular dependencies** by updating import statements
3. **Consolidate duplicate code** into shared utilities
4. **Update documentation** to reflect the new structure
5. **Create comprehensive tests** for all components

## Benefits You'll See Immediately

1. **No more circular dependencies** between Inference-Engine and RAG-Pipeline
2. **Centralized configuration** makes it easier to manage settings
3. **Shared data directories** eliminate duplication
4. **Clear component boundaries** with proper interfaces
5. **Easier testing** with shared infrastructure

This immediate action plan addresses the core architectural issues while maintaining backward compatibility and providing a clear path forward for further improvements.
